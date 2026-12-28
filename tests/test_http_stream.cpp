// Streaming HTTP regression tests for Server::handle_chat (sliding tc_marker scan, UTF-8 splits,
// thinking-mode reasoning isolation, stop strings, and malformed DSML fallback).
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "server/http.hpp"
#include "tok/chat.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                                       \
  do {                                                                                 \
    if (c) g_pass++;                                                                   \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); }    \
  } while (0)
#define CHECK_EQ(a, b)                                                                            \
  do {                                                                                            \
    auto _a = (a); auto _b = (b);                                                                 \
    if (_a == _b) g_pass++;                                                                       \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b); }     \
  } while (0)

namespace {

// Minimal in-memory GPT-2 byte-level tokenizer with DeepSeek special/user-defined tokens
// and optional multi-byte normal tokens so tests run without external GGUF weights.
struct TestVocab {
  tok::Tokenizer tk;
  int32_t byte_tok[256]{};
  int32_t bos_id = -1;
  int32_t eos_id = -1;
  int32_t think_end_id = -1;
  int32_t dsml_id = -1;
  int32_t multi_utf8_prefix_id = -1;  // multi-byte token: "中\n\n<｜"
  int32_t multi_utf8_mid_id = -1;     // multi-byte token: "DSML｜ "

  static std::string utf8_cp(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
      s += (char)cp;
    } else if (cp < 0x800) {
      s += (char)(0xC0 | (cp >> 6));
      s += (char)(0x80 | (cp & 63));
    } else if (cp < 0x10000) {
      s += (char)(0xE0 | (cp >> 12));
      s += (char)(0x80 | ((cp >> 6) & 63));
      s += (char)(0x80 | (cp & 63));
    } else {
      s += (char)(0xF0 | (cp >> 18));
      s += (char)(0x80 | ((cp >> 12) & 63));
      s += (char)(0x80 | ((cp >> 6) & 63));
      s += (char)(0x80 | (cp & 63));
    }
    return s;
  }

  static std::string bytes_to_gpt2(std::string_view raw, const uint32_t b2u[256]) {
    std::string out;
    for (unsigned char c : raw) out += utf8_cp(b2u[c]);
    return out;
  }

  bool init(std::string* err = nullptr) {
    tok::VocabData vd;
    vd.model = "gpt2";
    vd.pre = "joyai-llm";

    uint32_t b2u[256];
    for (int b = 0, n = 0; b < 256; b++) {
      bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      b2u[b] = direct ? (uint32_t)b : (uint32_t)(256 + n++);
      byte_tok[b] = (int32_t)vd.tokens.size();
      vd.tokens.push_back(utf8_cp(b2u[b]));
      vd.types.push_back(tok::kTokNormal);
    }

    auto add_tok = [&](std::string text, tok::TokenType ty) -> int32_t {
      int32_t id = (int32_t)vd.tokens.size();
      vd.tokens.push_back(std::move(text));
      vd.types.push_back(ty);
      return id;
    };

    bos_id = add_tok(chat::kBos, tok::kTokControl);
    eos_id = add_tok(chat::kEos, tok::kTokControl);
    add_tok("<｜System｜>", tok::kTokControl);
    add_tok("<｜User｜>", tok::kTokControl);
    add_tok("<｜Assistant｜>", tok::kTokControl);
    add_tok(chat::kThinkStart, tok::kTokUserDefined);
    think_end_id = add_tok(chat::kThinkEnd, tok::kTokUserDefined);
    dsml_id = add_tok(chat::kDsml, tok::kTokUserDefined);

    // Multi-byte normal tokens that split the 20-byte tc_marker across multi-byte UTF-8 boundaries.
    multi_utf8_prefix_id = add_tok(bytes_to_gpt2("中\n\n<｜", b2u), tok::kTokNormal);
    multi_utf8_mid_id = add_tok(bytes_to_gpt2("DSML｜ ", b2u), tok::kTokNormal);

    vd.bos = bos_id;
    vd.eos = eos_id;
    return tk.init(std::move(vd), err);
  }

  std::vector<int32_t> bytes_as_tokens(std::string_view s) const {
    std::vector<int32_t> ids;
    ids.reserve(s.size());
    for (unsigned char c : s) ids.push_back(byte_tok[c]);
    return ids;
  }
};

// Scripted Backend that emits a caller-specified token sequence.
class ScriptedBackend : public server::Backend {
 public:
  explicit ScriptedBackend(const tok::Tokenizer& tk) : tk_(tk) {}
  std::string model_id() const override { return "macseek-stream-test"; }

  void set_tokens(std::vector<int32_t> seq) { seq_ = std::move(seq); }

  server::Finish generate(const std::vector<int32_t>& /*prompt*/, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    int n = 0;
    for (int32_t id : seq_) {
      if (p.max_tokens >= 0 && n >= p.max_tokens) return server::Finish::Length;
      if (!emit(id)) return server::Finish::Cancelled;
      n++;
      if (tk_.is_eog(id)) return server::Finish::Stop;
    }
    if (!emit(tk_.eos())) return server::Finish::Cancelled;
    return server::Finish::Stop;
  }

 private:
  const tok::Tokenizer& tk_;
  std::vector<int32_t> seq_;
};

// Minimal HTTP/1.1 + SSE client helpers.
struct Resp {
  int status = 0;
  std::string headers, body;
};

int connect_to(int port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (connect(fd, (sockaddr*)&a, sizeof a) != 0) { close(fd); return -1; }
  return fd;
}

bool read_resp(int fd, std::string& buf, Resp& r) {
  auto fill = [&]() {
    char tmp[8192];
    ssize_t k = recv(fd, tmp, sizeof tmp, 0);
    if (k <= 0) return false;
    buf.append(tmp, (size_t)k);
    return true;
  };
  size_t he;
  while ((he = buf.find("\r\n\r\n")) == std::string::npos)
    if (!fill()) return false;
  r.headers = buf.substr(0, he);
  r.status = atoi(r.headers.c_str() + 9);
  buf.erase(0, he + 4);
  std::string lh = r.headers;
  for (char& c : lh) c = (char)tolower((unsigned char)c);
  if (lh.find("transfer-encoding: chunked") != std::string::npos) {
    r.body.clear();
    while (true) {
      size_t le;
      while ((le = buf.find("\r\n")) == std::string::npos)
        if (!fill()) return false;
      size_t n = strtoul(buf.c_str(), nullptr, 16);
      while (buf.size() < le + 2 + n + 2)
        if (!fill()) return false;
      r.body += buf.substr(le + 2, n);
      buf.erase(0, le + 2 + n + 2);
      if (n == 0) return true;
    }
  }
  size_t cl = 0;
  size_t p = lh.find("content-length:");
  if (p != std::string::npos) cl = strtoul(lh.c_str() + p + 15, nullptr, 10);
  while (buf.size() < cl)
    if (!fill()) return false;
  r.body = buf.substr(0, cl);
  buf.erase(0, cl);
  return true;
}

Resp post_chat(int port, const json::Value& rq) {
  Resp r;
  int fd = connect_to(port);
  if (fd < 0) return r;
  std::string body = rq.dump();
  std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
                    "Content-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body;
  server::send_all(fd, req.data(), req.size());
  std::string buf;
  read_resp(fd, buf, r);
  close(fd);
  return r;
}

struct StreamResult {
  bool done = false;
  std::string content;
  std::string reasoning;
  std::string finish_reason;
  int content_chunks = 0;
  int reasoning_chunks = 0;
  std::vector<json::Value> tool_calls;
};

StreamResult parse_sse(const std::string& body) {
  StreamResult sr;
  size_t p = 0;
  while ((p = body.find("data: ", p)) != std::string::npos) {
    size_t e = body.find("\n\n", p);
    if (e == std::string::npos) break;
    std::string d = body.substr(p + 6, e - p - 6);
    p = e + 2;
    if (d == "[DONE]") { sr.done = true; continue; }
    json::Value ev = json::parse_or_null(d);
    if (!ev.is_object() || !ev["choices"].is_array() || ev["choices"].size() == 0) continue;
    const json::Value& ch = ev["choices"][0];
    const json::Value& delta = ch["delta"];
    if (delta["content"].is_string() && !delta["content"].str().empty()) {
      sr.content += delta["content"].str();
      sr.content_chunks++;
    }
    if (delta["reasoning_content"].is_string() && !delta["reasoning_content"].str().empty()) {
      sr.reasoning += delta["reasoning_content"].str();
      sr.reasoning_chunks++;
    }
    if (delta["tool_calls"].is_array()) {
      for (const json::Value& tc : delta["tool_calls"].arr()) sr.tool_calls.push_back(tc);
    }
    if (ch["finish_reason"].is_string()) sr.finish_reason = ch["finish_reason"].str();
  }
  return sr;
}

json::Value make_stream_req(const std::string& thinking_mode, const std::string& stop = "") {
  json::Value rq = json::Value::object();
  json::Value msgs = json::Value::array();
  json::Value um = json::Value::object();
  um.set("role", json::Value("user"));
  um.set("content", json::Value("test"));
  msgs.push_back(std::move(um));
  rq.set("messages", std::move(msgs));
  rq.set("thinking_mode", json::Value(thinking_mode));
  rq.set("stream", json::Value(true));
  if (!stop.empty()) rq.set("stop", json::Value(stop));
  return rq;
}

void append_vec(std::vector<int32_t>& dst, const std::vector<int32_t>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

}  // namespace

int main() {
  TestVocab tv;
  std::string err;
  CHECK(tv.init(&err));
  if (!err.empty()) fprintf(stderr, "vocab init error: %s\n", err.c_str());

  ScriptedBackend be(tv.tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(tv.tk, be, cfg);
  CHECK(srv.start(&err));
  const int port = srv.port();
  CHECK(port > 0);

  const std::string tc_marker = std::string("\n\n<") + chat::kDsml + " calls>";
  CHECK_EQ(tc_marker.size(), (size_t)20);
  const std::string valid_dsml_body =
      std::string("\n<") + chat::kDsml + " invoke name=\"get_weather\">\n<" + chat::kDsml +
      " parameter name=\"city\" string=\"true\">Tokyo</" + chat::kDsml + " parameter>\n</" +
      chat::kDsml + " invoke>\n</" + chat::kDsml + " calls>";

  // 1. Plain streaming prose (chat mode, longer than overlap with multi-byte UTF-8)
  {
    const std::string prose =
        "The quick brown fox jumps over the lazy dog. Héllo 世界 😀 — streaming prose longer than 20 bytes.";
    be.set_tokens(tv.bytes_as_tokens(prose));
    Resp r = post_chat(port, make_stream_req("chat"));
    CHECK_EQ(r.status, 200);
    StreamResult sr = parse_sse(r.body);
    CHECK(sr.done);
    CHECK_EQ(sr.content, prose);
    CHECK(sr.content_chunks >= 10);
    CHECK(sr.reasoning.empty());
    CHECK(sr.tool_calls.empty());
    CHECK_EQ(sr.finish_reason, std::string("stop"));
  }

  // 2a. 20-byte tc_marker split across single-byte tokens (including splitting 3-byte UTF-8 '｜')
  {
    const std::string prefix = "Checking the forecast for you across a long prefix > 20 bytes.";
    const std::string full = prefix + tc_marker + valid_dsml_body;
    be.set_tokens(tv.bytes_as_tokens(full));
    Resp r = post_chat(port, make_stream_req("chat"));
    CHECK_EQ(r.status, 200);
    StreamResult sr = parse_sse(r.body);
    CHECK(sr.done);
    CHECK_EQ(sr.content, prefix);
    CHECK(sr.content.find(chat::kDsml) == std::string::npos);
    CHECK_EQ(sr.tool_calls.size(), (size_t)1);
    if (sr.tool_calls.size() == 1) {
      CHECK_EQ(sr.tool_calls[0]["function"]["name"].str(), std::string("get_weather"));
      CHECK_EQ(sr.tool_calls[0]["function"]["arguments"].str(), std::string("{\"city\": \"Tokyo\"}"));
    }
    CHECK_EQ(sr.finish_reason, std::string("tool_calls"));
  }

  // 2b. 20-byte tc_marker split across multi-byte UTF-8 tokens ("中\n\n<｜" + "DSML｜ " + "calls>")
  {
    std::vector<int32_t> seq = tv.bytes_as_tokens("Prefix before multi-byte boundary ");
    seq.push_back(tv.multi_utf8_prefix_id);  // "中\n\n<｜"
    seq.push_back(tv.multi_utf8_mid_id);     // "DSML｜ "
    append_vec(seq, tv.bytes_as_tokens("calls>" + valid_dsml_body));
    be.set_tokens(std::move(seq));
    Resp r = post_chat(port, make_stream_req("chat"));
    CHECK_EQ(r.status, 200);
    StreamResult sr = parse_sse(r.body);
    CHECK(sr.done);
    CHECK_EQ(sr.content, std::string("Prefix before multi-byte boundary 中"));
    CHECK_EQ(sr.tool_calls.size(), (size_t)1);
    if (sr.tool_calls.size() == 1) {
      CHECK_EQ(sr.tool_calls[0]["function"]["name"].str(), std::string("get_weather"));
    }
    CHECK_EQ(sr.finish_reason, std::string("tool_calls"));
  }

  // 3a. tc_marker inside <think>...</think> reasoning text must NOT trigger tool-call phase 2
  {
    const std::string reasoning = "Consider marker " + tc_marker + " inside reasoning before end.";
    const std::string content = "Final answer without tool calls.";
    std::vector<int32_t> seq = tv.bytes_as_tokens(reasoning);
    seq.push_back(tv.think_end_id);
    append_vec(seq, tv.bytes_as_tokens(content));
    be.set_tokens(std::move(seq));
    Resp r = post_chat(port, make_stream_req("thinking"));
    CHECK_EQ(r.status, 200);
    StreamResult sr = parse_sse(r.body);
    CHECK(sr.done);
    CHECK_EQ(sr.reasoning, reasoning);
    CHECK_EQ(sr.content, content);
    CHECK(sr.tool_calls.empty());
    CHECK_EQ(sr.finish_reason, std::string("stop"));
  }

  // 3b. tc_marker inside reasoning AND a real tool call immediately after </think> (short content < overlap)
  {
    const std::string reasoning = "Note: " + tc_marker + " in thought.";
    const std::string content = "OK";
    std::vector<int32_t> seq = tv.bytes_as_tokens(reasoning);
    seq.push_back(tv.think_end_id);
    append_vec(seq, tv.bytes_as_tokens(content + tc_marker + valid_dsml_body));
    be.set_tokens(std::move(seq));
    Resp r = post_chat(port, make_stream_req("thinking"));
    CHECK_EQ(r.status, 200);
    StreamResult sr = parse_sse(r.body);
    CHECK(sr.done);
    CHECK_EQ(sr.reasoning, reasoning);
    CHECK_EQ(sr.content, content);
    CHECK_EQ(sr.tool_calls.size(), (size_t)1);
    CHECK_EQ(sr.finish_reason, std::string("tool_calls"));
  }

  // 4. Stop-string truncation: stop string never leaks into streamed SSE deltas
  {
    const std::string full = "Alpha beta gamma STOP_HERE trailing text that must not appear";
    be.set_tokens(tv.bytes_as_tokens(full));
    Resp r = post_chat(port, make_stream_req("chat", "STOP_HERE"));
    CHECK_EQ(r.status, 200);
    StreamResult sr = parse_sse(r.body);
    CHECK(sr.done);
    CHECK_EQ(sr.content, std::string("Alpha beta gamma "));
    CHECK(sr.tool_calls.empty());
    CHECK_EQ(sr.finish_reason, std::string("stop"));
  }

  // 5. Malformed DSML fallback: marker triggers phase 2, then flushes as plain content at end
  {
    const std::string prefix = "Leading text before malformed block.";
    const std::string bad_dsml = tc_marker + "\n<broken_tag>not valid dsml";
    be.set_tokens(tv.bytes_as_tokens(prefix + bad_dsml));
    Resp r = post_chat(port, make_stream_req("chat"));
    CHECK_EQ(r.status, 200);
    StreamResult sr = parse_sse(r.body);
    CHECK(sr.done);
    CHECK_EQ(sr.content, prefix + bad_dsml);
    CHECK(sr.tool_calls.empty());
    CHECK_EQ(sr.finish_reason, std::string("stop"));
  }

  // 6. Partial tc_marker prefix at EOF: held back during streaming, flushed by pump(true)
  {
    const std::string partial = std::string("Answer ending with partial marker.\n\n<") + chat::kDsml;
    be.set_tokens(tv.bytes_as_tokens(partial));
    Resp r = post_chat(port, make_stream_req("chat"));
    CHECK_EQ(r.status, 200);
    StreamResult sr = parse_sse(r.body);
    CHECK(sr.done);
    CHECK_EQ(sr.content, partial);
    CHECK(sr.tool_calls.empty());
    CHECK_EQ(sr.finish_reason, std::string("stop"));
  }

  srv.stop();
  fprintf(stderr, "test_http_stream: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
