// Standalone hermetic HTTP server unit tests (pure CPU, no GGUF weights, mmproj, or Metal GPU required).
// Covers read_request(), HTTP/1.0 & HTTP/1.1 keep-alive, routes/CORS/405/UI/stats/props, parse_params()/parse_stop(),
// SSE & non-streaming chat completions (reasoning, DSML tool calls, malformed DSML fallback, include_usage,
// Finish::Error, client disconnect cancellation, UTF-8 hold-back, timings_json), /v1/completions prompt validation,
// EchoBackend parity, non-GPU multimodal guard paths, and concurrent stats/timings/tool-call ID isolation.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "model/ds41.hpp"
#include "model/vision.hpp"
#include "server/http.hpp"
#include "tok/chat.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                                       \
  do {                                                                                 \
    if (c) g_pass++;                                                                   \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); }   \
  } while (0)
#define CHECK_EQ(a, b)                                                                            \
  do {                                                                                            \
    auto _a = (a); auto _b = (b);                                                                 \
    if (_a == _b) g_pass++;                                                                       \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b); }    \
  } while (0)
#define CHECK_NEAR(a, b, eps)                                                                        \
  do {                                                                                               \
    double _a = (double)(a); double _b = (double)(b);                                                \
    if (std::fabs(_a - _b) <= (eps)) g_pass++;                                                       \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: |%.6f - %.6f| <= %.6f\n", __FILE__, __LINE__, _a, _b, (double)(eps)); } \
  } while (0)

namespace {

// ---------------------------------------------------------------------------------------------------------------
// Synthetic tokenizer (matches tests/test_vision.mm pattern; 256 byte tokens + DeepSeek control/special tokens)
// ---------------------------------------------------------------------------------------------------------------
std::unique_ptr<tok::Tokenizer> make_synth_tokenizer() {
  tok::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "deepseek-v3";
  vd.bos = 0;
  vd.eos = 1;
  vd.tokens.assign((size_t)ds41::kImageTokenId + 1, "");
  vd.types.assign((size_t)ds41::kImageTokenId + 1, tok::kTokUnused);
  auto set_tok = [&](int32_t id, const std::string& text, tok::TokenType ty) {
    vd.tokens[(size_t)id] = text;
    vd.types[(size_t)id] = ty;
  };
  set_tok(0, "<｜begin▁of▁sentence｜>", tok::kTokControl);
  set_tok(1, "<｜end▁of▁sentence｜>", tok::kTokControl);
  int extra = 0;
  for (int b = 0; b < 256; b++) {
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + extra++);
    std::string s;
    if (cp < 0x80) s += (char)cp;
    else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
    set_tok(2 + b, s, tok::kTokNormal);
  }
  set_tok(258, "<｜System｜>", tok::kTokControl);
  set_tok(259, "<｜User｜>", tok::kTokControl);
  set_tok(260, "<｜Assistant｜>", tok::kTokControl);
  set_tok(261, "<think>", tok::kTokUserDefined);
  set_tok(262, "</think>", tok::kTokUserDefined);
  set_tok(ds41::kImageTokenId, "<｜deepseek_image｜>", tok::kTokUserDefined);
  auto tk = std::make_unique<tok::Tokenizer>();
  std::string err;
  CHECK(tk->init(std::move(vd), &err) && err.empty());
  return tk;
}

// ---------------------------------------------------------------------------------------------------------------
// Programmable MockBackend (inherits default Backend::prepare_images() -> 400 on non-empty image_blocks)
// ---------------------------------------------------------------------------------------------------------------
class MockBackend : public server::Backend {
 public:
  using CustomGenFn = std::function<server::Finish(
      const std::vector<int32_t>&, const server::GenParams&, const std::function<bool(int32_t)>&)>;

  explicit MockBackend(const tok::Tokenizer& tk, std::string id = "mock-ds41")
      : tk_(tk), id_(std::move(id)) {}

  std::string model_id() const override { return id_; }
  server::GenStats last_stats() const override { return stats; }
  std::string status_json() const override { return status; }
  int max_context() const override { return ctx; }

  void set_reply_text(const std::string& text, server::Finish fin = server::Finish::Stop, bool append_eos = true) {
    custom_gen = nullptr;
    next_tokens = tk_.encode(text, true, false);
    if (append_eos) next_tokens.push_back(tk_.eos());
    finish_code = fin;
  }

  void set_reply_tokens(std::vector<int32_t> toks, server::Finish fin = server::Finish::Stop) {
    custom_gen = nullptr;
    next_tokens = std::move(toks);
    finish_code = fin;
  }

  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    last_prompt = prompt;
    last_params = p;
    call_count++;
    if (custom_gen) {
      last_return = custom_gen(prompt, p, emit);
      return last_return;
    }
    int emitted = 0;
    for (int32_t tok : next_tokens) {
      if (p.max_tokens >= 0 && emitted >= p.max_tokens) {
        last_return = server::Finish::Length;
        return last_return;
      }
      if (!emit(tok)) {
        last_return = server::Finish::Cancelled;
        return last_return;
      }
      emitted++;
      if (tk_.is_eog(tok)) {
        last_return = finish_code;
        return last_return;
      }
    }
    last_return = finish_code;
    return last_return;
  }

  // Configurable behavior
  server::GenStats stats{};
  std::string status = R"({"state":"idle","kv_used":42})";
  int ctx = 131072;
  std::vector<int32_t> next_tokens;
  server::Finish finish_code = server::Finish::Stop;
  CustomGenFn custom_gen;

  // Captured state
  std::vector<int32_t> last_prompt;
  server::GenParams last_params;
  int call_count = 0;
  server::Finish last_return = server::Finish::Stop;

 private:
  const tok::Tokenizer& tk_;
  std::string id_;
};

// ---------------------------------------------------------------------------------------------------------------
// Minimal HTTP/1.x client helpers
// ---------------------------------------------------------------------------------------------------------------
struct Resp {
  int status = 0;
  std::string headers;
  std::string body;
};

int connect_to(int port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (::connect(fd, (sockaddr*)&a, sizeof a) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

std::string lower_copy(std::string s) {
  for (char& c : s) c = (char)tolower((unsigned char)c);
  return s;
}

bool read_resp(int fd, std::string& buf, Resp& r) {
  auto fill = [&]() {
    char tmp[8192];
    ssize_t k;
    do { k = ::recv(fd, tmp, sizeof tmp, 0); } while (k < 0 && errno == EINTR);
    if (k <= 0) return false;
    buf.append(tmp, (size_t)k);
    return true;
  };
  size_t he;
  while ((he = buf.find("\r\n\r\n")) == std::string::npos)
    if (!fill()) return false;
  r.headers = buf.substr(0, he);
  r.status = r.headers.size() >= 12 ? atoi(r.headers.c_str() + 9) : 0;
  buf.erase(0, he + 4);
  std::string lh = lower_copy(r.headers);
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

Resp http_req(int port, const std::string& method, const std::string& path, const std::string& body = "") {
  Resp r;
  int fd = connect_to(port);
  if (fd < 0) return r;
  std::string req = method + " " + path +
                    " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\n"
                    "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  server::send_all(fd, req.data(), req.size());
  std::string buf;
  read_resp(fd, buf, r);
  ::close(fd);
  return r;
}

std::vector<json::Value> parse_sse(const std::string& body, bool* done) {
  std::vector<json::Value> ev;
  *done = false;
  size_t p = 0;
  while ((p = body.find("data: ", p)) != std::string::npos) {
    size_t e = body.find("\n\n", p);
    if (e == std::string::npos) break;
    std::string d = body.substr(p + 6, e - p - 6);
    if (d == "[DONE]") *done = true;
    else ev.push_back(json::parse_or_null(d));
    p = e + 2;
  }
  return ev;
}

bool valid_utf8(const std::string& s) { return tok::utf8_sanitize(s) == s; }

json::Value make_chat_req(const std::string& user_text, const std::string& thinking_mode = "chat", bool stream = false) {
  json::Value rq = json::Value::object();
  json::Value msgs = json::Value::array();
  json::Value um = json::Value::object();
  um.set("role", json::Value("user"));
  um.set("content", json::Value(user_text));
  msgs.push_back(std::move(um));
  rq.set("messages", std::move(msgs));
  rq.set("thinking_mode", json::Value(thinking_mode));
  if (stream) rq.set("stream", json::Value(true));
  return rq;
}

// Helper to run read_request() over a socketpair with a background writer thread (safe for oversized header payloads).
bool run_read_request(const std::string& wire, size_t max_body, server::HttpRequest& rq, std::string& err,
                      std::string* leftover = nullptr, int* http_status = nullptr) {
  int fds[2] = {-1, -1};
  CHECK_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  std::thread writer([&]() {
    if (!wire.empty()) server::send_all(fds[0], wire.data(), wire.size());
    ::shutdown(fds[0], SHUT_WR);
  });
  std::string buf;
  err.clear();
  bool ok = server::read_request(fds[1], buf, rq, max_body, &err, http_status);
  ::close(fds[1]);
  writer.join();
  ::close(fds[0]);
  if (leftover) *leftover = buf;
  return ok;
}

// ---------------------------------------------------------------------------------------------------------------
// Area 1: read_request() over socketpair + HTTP/1.0 keep-alive negotiation + 413 on live Server
// ---------------------------------------------------------------------------------------------------------------
void test_read_request_and_keepalive(const tok::Tokenizer& tk) {
  // 1. Valid request: query extraction, mixed-case header normalization, body parsing, leftover preservation
  {
    server::HttpRequest rq;
    std::string err, leftover;
    std::string wire =
        "POST /v1/chat/completions?foo=bar&x=1 HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "CoNtEnT-TyPe:   application/json  \r\n"
        "X-Custom-Key:  hello world \r\n"
        "Content-Length: 11\r\n"
        "\r\n"
        "{\"ok\":true}EXTRA";
    bool ok = run_read_request(wire, 1024, rq, err, &leftover);
    CHECK(ok);
    CHECK(err.empty());
    CHECK_EQ(rq.method, std::string("POST"));
    CHECK_EQ(rq.path, std::string("/v1/chat/completions"));
    CHECK_EQ(rq.query, std::string("foo=bar&x=1"));
    CHECK_EQ(rq.version, std::string("HTTP/1.1"));
    CHECK_EQ(rq.header("content-type"), std::string("application/json"));
    CHECK_EQ(rq.header("x-custom-key"), std::string("hello world"));
    CHECK_EQ(rq.header("missing-header"), std::string(""));
    CHECK_EQ(rq.body, std::string("{\"ok\":true}"));
    CHECK_EQ(leftover, std::string("EXTRA"));
  }

  // 2. Clean EOF (empty buffer) -> returns false, err == ""
  {
    server::HttpRequest rq;
    std::string err = "sentinel";
    CHECK(!run_read_request("", 1024, rq, err));
    CHECK(err.empty());
  }

  // 3. Mid-header EOF
  {
    server::HttpRequest rq;
    std::string err;
    CHECK(!run_read_request("GET /health HTTP/1.1\r\nHost: x\r\n", 1024, rq, err));
    CHECK_EQ(err, std::string("connection closed in headers"));
  }

  // 4. Mid-body EOF
  {
    server::HttpRequest rq;
    std::string err;
    CHECK(!run_read_request("POST /x HTTP/1.1\r\nContent-Length: 20\r\n\r\n12345", 1024, rq, err));
    CHECK_EQ(err, std::string("connection closed in body"));
  }

  // 5. Oversized headers (> default 64 KiB without \r\n\r\n) -> 431
  {
    server::HttpRequest rq;
    std::string err;
    int status = 0;
    std::string big = "GET /health HTTP/1.1\r\nX-Big: ";
    big.append((64u << 10) + 4096, 'A');
    CHECK(!run_read_request(big, 1024, rq, err, nullptr, &status));
    CHECK_EQ(status, 431);
    CHECK_EQ(err, std::string("request header fields too large"));
  }

  // 6. Malformed request lines
  {
    server::HttpRequest rq;
    std::string err;
    int status = 0;
    CHECK(!run_read_request("GARBAGE\r\n\r\n", 1024, rq, err, nullptr, &status));
    CHECK_EQ(status, 400);
    CHECK_EQ(err, std::string("bad request line"));
    CHECK(!run_read_request("ONLY TWO\r\n\r\n", 1024, rq, err, nullptr, &status));
    CHECK_EQ(status, 400);
    CHECK_EQ(err, std::string("bad request line"));
  }

  // 7. Transfer-Encoding: chunked rejection (case-insensitive) -> 501
  {
    server::HttpRequest rq;
    std::string err;
    int status = 0;
    CHECK(!run_read_request("POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\n0\r\n\r\n",
                            1024, rq, err, nullptr, &status));
    CHECK_EQ(status, 501);
    CHECK_EQ(err, std::string("Transfer-Encoding not supported"));
  }

  // 8. Content-Length > max_body -> 413
  {
    server::HttpRequest rq;
    std::string err;
    int status = 0;
    CHECK(!run_read_request("POST /v1/completions HTTP/1.1\r\nContent-Length: 200\r\n\r\n",
                            100, rq, err, nullptr, &status));
    CHECK_EQ(status, 413);
    CHECK_EQ(err, std::string("body too large"));
  }

  // 9. Live Server: 413 Payload Too Large, 501 on chunked, and HTTP/1.0 keep-alive negotiation
  MockBackend be(tk);
  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.max_body_bytes = 64;
  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  int port = srv.port();
  CHECK(port > 0);

  // 413 when body exceeds max_body_bytes
  {
    std::string big_body(128, 'x');
    Resp r = http_req(port, "POST", "/v1/completions", big_body);
    CHECK_EQ(r.status, 413);
    CHECK(r.body.find("body too large") != std::string::npos);
  }

  // 501 when Transfer-Encoding: chunked sent to live server
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string raw = "POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n";
    server::send_all(fd, raw.data(), raw.size());
    std::string buf;
    Resp r;
    CHECK(read_resp(fd, buf, r));
    CHECK_EQ(r.status, 501);
    CHECK(r.body.find("Transfer-Encoding") != std::string::npos);
    ::close(fd);
  }

  // HTTP/1.0 default (no Connection header) -> Connection: close and peer closes socket
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string raw = "GET /health HTTP/1.0\r\nHost: x\r\n\r\n";
    server::send_all(fd, raw.data(), raw.size());
    std::string buf;
    Resp r;
    CHECK(read_resp(fd, buf, r));
    CHECK_EQ(r.status, 200);
    CHECK(lower_copy(r.headers).find("connection: close") != std::string::npos);
    char ch = 0;
    ssize_t k = ::recv(fd, &ch, 1, 0);
    CHECK_EQ(k, 0);
    ::close(fd);
  }

  // HTTP/1.0 with Connection: keep-alive -> stays open for second request, then closes on HTTP/1.0 default
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string raw =
        "GET /health HTTP/1.0\r\nHost: x\r\nConnection: keep-alive\r\n\r\n"
        "GET /v1/health HTTP/1.0\r\nHost: x\r\n\r\n";
    server::send_all(fd, raw.data(), raw.size());
    std::string buf;
    Resp r1, r2;
    CHECK(read_resp(fd, buf, r1));
    CHECK_EQ(r1.status, 200);
    CHECK(lower_copy(r1.headers).find("connection: keep-alive") != std::string::npos);
    CHECK(read_resp(fd, buf, r2));
    CHECK_EQ(r2.status, 200);
    CHECK(lower_copy(r2.headers).find("connection: close") != std::string::npos);
    char ch = 0;
    ssize_t k = ::recv(fd, &ch, 1, 0);
    CHECK_EQ(k, 0);
    ::close(fd);
  }

  // HTTP/1.1 keep-alive pipelined two requests on one connection
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string raw =
        "GET /health HTTP/1.1\r\nHost: x\r\n\r\n"
        "GET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n";
    server::send_all(fd, raw.data(), raw.size());
    std::string buf;
    Resp r1, r2;
    CHECK(read_resp(fd, buf, r1) && r1.status == 200);
    CHECK(lower_copy(r1.headers).find("connection: keep-alive") != std::string::npos);
    CHECK(read_resp(fd, buf, r2) && r2.status == 200);
    CHECK(lower_copy(r2.headers).find("connection: close") != std::string::npos);
    ::close(fd);
  }

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Area 2: HTTP routes, CORS preflight, UI serving, stats, props, aliases, and 405 Method Not Allowed
// ---------------------------------------------------------------------------------------------------------------
void test_routes_and_verbs(const tok::Tokenizer& tk) {
  MockBackend be(tk, "route-model");
  be.status = R"({"active_slots":1,"kv_cache_pct":12.5})";
  be.ctx = 65536;
  be.set_reply_text("ok");

  // 1. Server with missing/empty ui_path -> GET / and GET /index.html return 404
  {
    server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.default_max_tokens = 256;
    cfg.ui_path = "";
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int port = srv.port();

    // OPTIONS CORS preflight -> 204
    Resp opt = http_req(port, "OPTIONS", "/v1/chat/completions");
    CHECK_EQ(opt.status, 204);
    std::string lh = lower_copy(opt.headers);
    CHECK(lh.find("access-control-allow-origin: *") != std::string::npos);
    CHECK(lh.find("access-control-allow-methods: get, post, options") != std::string::npos);
    CHECK(lh.find("access-control-allow-headers: *") != std::string::npos);
    CHECK(opt.body.empty());

    // Missing UI -> 404 on / and /index.html
    CHECK_EQ(http_req(port, "GET", "/").status, 404);
    CHECK_EQ(http_req(port, "GET", "/index.html").status, 404);

    // /health and /v1/health
    Resp h1 = http_req(port, "GET", "/health");
    Resp h2 = http_req(port, "GET", "/v1/health");
    CHECK_EQ(h1.status, 200);
    CHECK_EQ(h2.status, 200);
    CHECK_EQ(json::parse_or_null(h1.body)["status"].str(), std::string("ok"));
    CHECK_EQ(json::parse_or_null(h2.body)["status"].str(), std::string("ok"));

    // /v1/stats and /stats
    Resp s1 = http_req(port, "GET", "/v1/stats");
    Resp s2 = http_req(port, "GET", "/stats");
    CHECK_EQ(s1.status, 200);
    CHECK_EQ(s2.status, 200);
    CHECK_EQ(s1.body, be.status);
    CHECK_EQ(s2.body, be.status);

    // /props and /v1/props
    for (const char* path : {"/props", "/v1/props"}) {
      Resp pr = http_req(port, "GET", path);
      CHECK_EQ(pr.status, 200);
      json::Value pj = json::parse_or_null(pr.body);
      CHECK_EQ(pj["model"].str(), std::string("route-model"));
      CHECK_EQ(pj["n_ctx"].as_int(), 65536);
      CHECK_EQ(pj["default_max_tokens"].as_int(), 256);
      CHECK(pj["supported_params"].is_array());
      CHECK(pj["supported_params"].size() >= 15);
    }

    // /v1/models and /models
    for (const char* path : {"/v1/models", "/models"}) {
      Resp mr = http_req(port, "GET", path);
      CHECK_EQ(mr.status, 200);
      json::Value mj = json::parse_or_null(mr.body);
      CHECK_EQ(mj["object"].str(), std::string("list"));
      CHECK_EQ(mj["data"][0]["id"].str(), std::string("route-model"));
      CHECK_EQ(mj["data"][0]["owned_by"].str(), std::string("macseek"));
    }

    // Route aliases: /chat/completions and /completions
    {
      Resp ca = http_req(port, "POST", "/chat/completions", make_chat_req("hi").dump());
      CHECK_EQ(ca.status, 200);
      CHECK_EQ(json::parse_or_null(ca.body)["choices"][0]["message"]["content"].str(), std::string("ok"));

      json::Value cr = json::Value::object();
      cr.set("prompt", json::Value("hello"));
      Resp pa = http_req(port, "POST", "/completions", cr.dump());
      CHECK_EQ(pa.status, 200);
      CHECK_EQ(json::parse_or_null(pa.body)["choices"][0]["text"].str(), std::string("ok"));
    }

    // 405 Method Not Allowed on wrong verbs
    CHECK_EQ(http_req(port, "POST", "/v1/models").status, 405);
    CHECK_EQ(http_req(port, "POST", "/models").status, 405);
    CHECK_EQ(http_req(port, "GET", "/v1/chat/completions").status, 405);
    CHECK_EQ(http_req(port, "GET", "/chat/completions").status, 405);
    CHECK_EQ(http_req(port, "GET", "/v1/completions").status, 405);
    CHECK_EQ(http_req(port, "GET", "/completions").status, 405);

    // 404 Not Found on unknown route
    CHECK_EQ(http_req(port, "GET", "/nonexistent").status, 404);

    srv.stop();
  }

  // 2. Server with valid temp ui_path -> GET / and GET /index.html return 200 with HTML content
  {
    std::string ui_file = "/tmp/macseek_test_ui_" + std::to_string((long)getpid()) + ".html";
    const std::string html = "<!doctype html><html><body>MacSeek Test UI</body></html>";
    {
      std::ofstream out(ui_file, std::ios::binary);
      out << html;
    }
    struct FileGuard {
      std::string p;
      ~FileGuard() { std::remove(p.c_str()); }
    } guard{ui_file};

    server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.ui_path = ui_file;
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int port = srv.port();

    for (const char* path : {"/", "/index.html"}) {
      Resp r = http_req(port, "GET", path);
      CHECK_EQ(r.status, 200);
      std::string lh = lower_copy(r.headers);
      CHECK(lh.find("content-type: text/html; charset=utf-8") != std::string::npos);
      CHECK(lh.find("cache-control: no-store") != std::string::npos);
      CHECK_EQ(r.body, html);
    }

    // Non-GET to / falls through to 404
    CHECK_EQ(http_req(port, "POST", "/").status, 404);

    srv.stop();
  }

  // 3. Server with nonexistent ui_path -> 404
  {
    server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.ui_path = "/tmp/macseek_definitely_missing_ui_file.html";
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    CHECK_EQ(http_req(srv.port(), "GET", "/").status, 404);
    CHECK_EQ(http_req(srv.port(), "GET", "/index.html").status, 404);
    srv.stop();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Area 3: parse_params() and parse_stop() verified via MockBackend::last_params
// ---------------------------------------------------------------------------------------------------------------
void test_parse_params_and_stop(const tok::Tokenizer& tk) {
  MockBackend be(tk);
  be.set_reply_text("alpha beta STOP1 gamma STOP2 delta");

  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.default_max_tokens = 321;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  // 1. Defaults when optional params omitted
  {
    Resp r = http_req(port, "POST", "/v1/chat/completions", make_chat_req("hi").dump());
    CHECK_EQ(r.status, 200);
    CHECK_EQ(be.last_params.max_tokens, 321);
    CHECK_NEAR(be.last_params.temperature, 1.0, 1e-9);
    CHECK_NEAR(be.last_params.top_p, 1.0, 1e-9);
    CHECK_EQ(be.last_params.top_k, 0);
    CHECK_NEAR(be.last_params.min_p, 0.0, 1e-9);
    CHECK_NEAR(be.last_params.presence_penalty, 0.0, 1e-9);
    CHECK_NEAR(be.last_params.frequency_penalty, 0.0, 1e-9);
    CHECK_NEAR(be.last_params.repetition_penalty, 1.0, 1e-9);
    CHECK_EQ(be.last_params.repeat_last_n, 64);
    CHECK(!be.last_params.has_seed);
    CHECK(!be.last_params.ignore_eos);
    CHECK(be.last_params.logit_bias.empty());
  }

  // 2. All fields populated + max_completion_tokens takes precedence over max_tokens + repetition_penalty over repeat_penalty
  {
    json::Value rq = make_chat_req("hi");
    rq.set("max_tokens", json::Value(99));
    rq.set("max_completion_tokens", json::Value(42));
    rq.set("temperature", json::Value(0.65));
    rq.set("top_p", json::Value(0.85));
    rq.set("top_k", json::Value(50));
    rq.set("min_p", json::Value(0.05));
    rq.set("presence_penalty", json::Value(0.3));
    rq.set("frequency_penalty", json::Value(0.4));
    rq.set("repetition_penalty", json::Value(1.15));
    rq.set("repeat_penalty", json::Value(1.9));
    rq.set("repeat_last_n", json::Value(128));
    rq.set("seed", json::Value(123456));
    rq.set("ignore_eos", json::Value(true));
    json::Value lb = json::Value::object();
    lb.set("10", json::Value(1.5));
    lb.set("25", json::Value(-2.25));
    lb.set("30", json::Value("not-a-number"));
    rq.set("logit_bias", std::move(lb));

    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    const auto& p = be.last_params;
    CHECK_EQ(p.max_tokens, 42);
    CHECK_NEAR(p.temperature, 0.65, 1e-9);
    CHECK_NEAR(p.top_p, 0.85, 1e-9);
    CHECK_EQ(p.top_k, 50);
    CHECK_NEAR(p.min_p, 0.05, 1e-9);
    CHECK_NEAR(p.presence_penalty, 0.3, 1e-9);
    CHECK_NEAR(p.frequency_penalty, 0.4, 1e-9);
    CHECK_NEAR(p.repetition_penalty, 1.15, 1e-9);
    CHECK_EQ(p.repeat_last_n, 128);
    CHECK(p.has_seed);
    CHECK_EQ(p.seed, (uint64_t)123456);
    CHECK(p.ignore_eos);
    CHECK_EQ(p.logit_bias.size(), (size_t)2);
    auto has_bias = [&](int32_t tid, float val) {
      for (auto& kv : p.logit_bias)
        if (kv.first == tid && std::fabs(kv.second - val) < 1e-5f) return true;
      return false;
    };
    CHECK(has_bias(10, 1.5f));
    CHECK(has_bias(25, -2.25f));
  }

  // 3. max_completion_tokens null -> falls back to max_tokens; repeat_penalty fallback when repetition_penalty absent
  {
    json::Value rq = make_chat_req("hi");
    rq.set("max_completion_tokens", json::Value());  // null
    rq.set("max_tokens", json::Value(77));
    rq.set("repeat_penalty", json::Value(1.25));
    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    CHECK_EQ(be.last_params.max_tokens, 77);
    CHECK_NEAR(be.last_params.repetition_penalty, 1.25, 1e-9);
  }

  // 4. Array stop with empty-string filtering ("" must be ignored, earliest matching non-empty stop wins)
  {
    json::Value rq = make_chat_req("hi");
    json::Value stops = json::Value::array();
    stops.push_back(json::Value(""));
    stops.push_back(json::Value("STOP2"));
    stops.push_back(json::Value("STOP1"));
    stops.push_back(json::Value(""));
    rq.set("stop", std::move(stops));
    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK_EQ(j["choices"][0]["message"]["content"].str(), std::string("alpha beta "));
    CHECK_EQ(j["choices"][0]["finish_reason"].str(), std::string("stop"));
  }

  // 5. Empty string stop is ignored (full reply returned)
  {
    json::Value rq = make_chat_req("hi");
    rq.set("stop", json::Value(""));
    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK_EQ(j["choices"][0]["message"]["content"].str(), std::string("alpha beta STOP1 gamma STOP2 delta"));
  }

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Area 4: SSE streaming, reasoning_content, DSML tool calls, malformed DSML, include_usage,
//         Finish::Error, client disconnect cancellation, UTF-8 hold-back, timings_json, EchoBackend parity
// ---------------------------------------------------------------------------------------------------------------
void test_chat_streaming_and_protocol(const tok::Tokenizer& tk) {
  MockBackend be(tk, "stream-model");
  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  // 1. timings_json rate math (non-zero ms & zero ms)
  {
    be.stats = server::GenStats{120, 20, 500.0, 50, 250.0};
    be.set_reply_text("timed reply");
    Resp r = http_req(port, "POST", "/v1/chat/completions", make_chat_req("hi").dump());
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    const json::Value& t = j["timings"];
    CHECK_EQ(t["prompt_n"].as_int(), 120);
    CHECK_EQ(t["cache_n"].as_int(), 20);
    CHECK_NEAR(t["prompt_ms"].as_double(), 500.0, 1e-9);
    CHECK_NEAR(t["prompt_per_second"].as_double(), 200.0, 1e-6);  // (120 - 20) / 0.5
    CHECK_EQ(t["predicted_n"].as_int(), 50);
    CHECK_NEAR(t["predicted_ms"].as_double(), 250.0, 1e-9);
    CHECK_NEAR(t["predicted_per_second"].as_double(), 200.0, 1e-6);  // 50 / 0.25

    // Zero ms -> 0.0 rates (no NaN/Inf)
    be.stats = server::GenStats{10, 0, 0.0, 5, 0.0};
    Resp r0 = http_req(port, "POST", "/v1/chat/completions", make_chat_req("hi").dump());
    CHECK_EQ(r0.status, 200);
    json::Value j0 = json::parse_or_null(r0.body);
    const json::Value& t0 = j0["timings"];
    CHECK_NEAR(t0["prompt_per_second"].as_double(), 0.0, 1e-9);
    CHECK_NEAR(t0["predicted_per_second"].as_double(), 0.0, 1e-9);
  }

  // 2. stream_options.include_usage (enabled vs omitted)
  {
    be.stats = server::GenStats{10, 0, 100.0, 5, 50.0};
    be.set_reply_text("hello");
    json::Value rq = make_chat_req("hi", "chat", true);
    json::Value so = json::Value::object();
    so.set("include_usage", json::Value(true));
    rq.set("stream_options", std::move(so));
    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    CHECK(lower_copy(r.headers).find("text/event-stream") != std::string::npos);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    CHECK(ev.size() >= 3);
    const json::Value& usage_ev = ev.back();
    CHECK(usage_ev["choices"].is_array() && usage_ev["choices"].size() == 0);
    CHECK(usage_ev["usage"].is_object());
    int64_t pt = usage_ev["usage"]["prompt_tokens"].as_int();
    int64_t ct = usage_ev["usage"]["completion_tokens"].as_int();
    int64_t tt = usage_ev["usage"]["total_tokens"].as_int();
    CHECK(pt > 0);
    CHECK_EQ(ct, 5);
    CHECK_EQ(tt, pt + ct);

    // Without include_usage -> no usage chunk
    json::Value rq2 = make_chat_req("hi", "chat", true);
    Resp r2 = http_req(port, "POST", "/v1/chat/completions", rq2.dump());
    CHECK_EQ(r2.status, 200);
    auto ev2 = parse_sse(r2.body, &done);
    CHECK(done);
    bool any_usage = false;
    for (const auto& e : ev2)
      if (!e["usage"].is_null()) any_usage = true;
    CHECK(!any_usage);
  }

  // 3. Non-empty streaming reasoning_content deltas before </think> + content deltas after </think>
  {
    std::vector<int32_t> toks = tk.encode("step one. step two.", true, false);
    int32_t think_end = tk.find_token(chat::kThinkEnd);
    CHECK(think_end >= 0);
    toks.push_back(think_end);
    auto ans = tk.encode("final answer", true, false);
    toks.insert(toks.end(), ans.begin(), ans.end());
    toks.push_back(tk.eos());
    be.set_reply_tokens(toks);

    Resp r = http_req(port, "POST", "/v1/chat/completions", make_chat_req("solve", "thinking", true).dump());
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string reasoning, content, fin;
    int n_reason_deltas = 0, n_content_deltas = 0;
    bool saw_content = false, reasoning_after_content = false;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      const json::Value& d = e["choices"][0]["delta"];
      std::string rc = d["reasoning_content"].as_string();
      std::string c = d["content"].as_string();
      if (!rc.empty()) {
        if (saw_content) reasoning_after_content = true;
        reasoning += rc;
        n_reason_deltas++;
      }
      if (!c.empty()) {
        saw_content = true;
        content += c;
        n_content_deltas++;
      }
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(reasoning, std::string("step one. step two."));
    CHECK_EQ(content, std::string("final answer"));
    CHECK(n_reason_deltas >= 2);
    CHECK(n_content_deltas >= 2);
    CHECK(!reasoning_after_content);
    CHECK_EQ(fin, std::string("stop"));
  }

  // 4. DSML tool-call hold-back & tool_calls delta emission (streaming + non-streaming)
  {
    const std::string dsml_reply =
        "Checking...\n\n<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"get_weather\">\n"
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    be.set_reply_text(dsml_reply);

    // Streaming
    Resp rs = http_req(port, "POST", "/v1/chat/completions", make_chat_req("weather?", "chat", true).dump());
    CHECK_EQ(rs.status, 200);
    bool done = false;
    auto ev = parse_sse(rs.body, &done);
    CHECK(done);
    std::string content, fin;
    json::Value tc_delta;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      const json::Value& d = e["choices"][0]["delta"];
      content += d["content"].as_string();
      if (d["tool_calls"].is_array()) tc_delta = d["tool_calls"];
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(content, std::string("Checking..."));
    CHECK(content.find("DSML") == std::string::npos);
    CHECK(tc_delta.is_array() && tc_delta.size() == 1);
    CHECK_EQ(tc_delta[0]["index"].as_int(), 0);
    CHECK(tc_delta[0]["id"].str().rfind("call_", 0) == 0);
    CHECK_EQ(tc_delta[0]["type"].str(), std::string("function"));
    CHECK_EQ(tc_delta[0]["function"]["name"].str(), std::string("get_weather"));
    CHECK_EQ(tc_delta[0]["function"]["arguments"].str(), std::string("{\"city\": \"Paris\", \"days\": 3}"));
    CHECK_EQ(fin, std::string("tool_calls"));

    // Non-streaming
    Resp rn = http_req(port, "POST", "/v1/chat/completions", make_chat_req("weather?", "chat", false).dump());
    CHECK_EQ(rn.status, 200);
    json::Value jn = json::parse_or_null(rn.body);
    CHECK_EQ(jn["choices"][0]["finish_reason"].str(), std::string("tool_calls"));
    CHECK_EQ(jn["choices"][0]["message"]["content"].str(), std::string("Checking..."));
    CHECK_EQ(jn["choices"][0]["message"]["tool_calls"].size(), (size_t)1);
    CHECK_EQ(jn["choices"][0]["message"]["tool_calls"][0]["function"]["name"].str(), std::string("get_weather"));
  }

  // 5. Malformed DSML fallback to plain content
  {
    const std::string bad_dsml = "Prefix\n\n<｜DSML｜ calls>\nbroken not valid dsml";
    be.set_reply_text(bad_dsml);
    Resp r = http_req(port, "POST", "/v1/chat/completions", make_chat_req("bad dsml", "chat", true).dump());
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string content, fin;
    bool has_tc_delta = false;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      const json::Value& d = e["choices"][0]["delta"];
      content += d["content"].as_string();
      if (d["tool_calls"].is_array()) has_tc_delta = true;
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(content, bad_dsml);
    CHECK(!has_tc_delta);
    CHECK_EQ(fin, std::string("stop"));
  }

  // 6. Finish::Error (streaming and non-streaming)
  {
    be.set_reply_text("partial", server::Finish::Error, /*append_eos=*/false);
    Resp rn = http_req(port, "POST", "/v1/chat/completions", make_chat_req("err", "chat", false).dump());
    CHECK_EQ(rn.status, 200);
    CHECK_EQ(json::parse_or_null(rn.body)["choices"][0]["finish_reason"].str(), std::string("error"));

    Resp rs = http_req(port, "POST", "/v1/chat/completions", make_chat_req("err", "chat", true).dump());
    CHECK_EQ(rs.status, 200);
    bool done = false;
    auto ev = parse_sse(rs.body, &done);
    CHECK(done);
    std::string fin;
    for (const auto& e : ev)
      if (e["choices"].size() > 0 && e["choices"][0]["finish_reason"].is_string())
        fin = e["choices"][0]["finish_reason"].str();
    CHECK_EQ(fin, std::string("error"));
  }

  // 7. UTF-8 boundary hold-back in streaming (byte-by-byte multi-byte UTF-8 + multi-byte stop prefix hold-back)
  {
    const std::string utf8_text = "Héllo 世! 😀 done";
    be.set_reply_text(utf8_text);
    json::Value rq = make_chat_req("utf8", "chat", true);
    rq.set("stop", json::Value("世界"));
    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string content;
    bool all_valid_utf8 = true;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      std::string d = e["choices"][0]["delta"]["content"].as_string();
      if (!valid_utf8(d)) all_valid_utf8 = false;
      content += d;
    }
    CHECK(all_valid_utf8);
    CHECK_EQ(content, utf8_text);
  }

  // 8. Mid-stream client disconnect cancellation
  {
    std::mutex mu;
    std::condition_variable cv;
    bool started = false;
    bool client_closed = false;
    bool gen_done = false;
    const int32_t tok_a = tk.encode("A", true, false)[0];

    be.custom_gen = [&](const std::vector<int32_t>&, const server::GenParams&,
                        const std::function<bool(int32_t)>& emit) -> server::Finish {
      if (!emit(tok_a)) {
        std::lock_guard<std::mutex> lk(mu);
        gen_done = true;
        cv.notify_all();
        return server::Finish::Cancelled;
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        started = true;
      }
      cv.notify_all();
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_for(lk, std::chrono::seconds(5), [&] { return client_closed; });
      }
      // Emit tokens until the closed socket triggers EPIPE / ECONNRESET and emit() returns false
      server::Finish ret = server::Finish::Stop;
      for (int i = 0; i < 50000; i++) {
        if (!emit(tok_a)) {
          ret = server::Finish::Cancelled;
          break;
        }
        if ((i & 63) == 63) std::this_thread::yield();
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        gen_done = true;
      }
      cv.notify_all();
      return ret;
    };

    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string body = make_chat_req("disconnect me", "chat", true).dump();
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    CHECK(server::send_all(fd, req.data(), req.size()));

    // Wait until backend has emitted the first token, then read a few bytes and close the client socket
    {
      std::unique_lock<std::mutex> lk(mu);
      CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] { return started; }));
    }
    char tmp[256];
    ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
    CHECK(k > 0);
    ::close(fd);
    {
      std::lock_guard<std::mutex> lk(mu);
      client_closed = true;
    }
    cv.notify_all();

    {
      std::unique_lock<std::mutex> lk(mu);
      CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] { return gen_done; }));
    }
    CHECK(be.last_return == server::Finish::Cancelled);
    be.custom_gen = nullptr;
  }

  srv.stop();

  // 9. EchoBackend parity check (runs hermetically with synthetic tokenizer)
  {
    server::EchoBackend echo(tk);
    server::ServerConfig ecfg;
    ecfg.host = "127.0.0.1";
    ecfg.port = 0;
    server::Server esrv(tk, echo, ecfg);
    CHECK(esrv.start());
    int eport = esrv.port();

    const std::string text = "Héllo 世界 😀 echo";
    Resp r = http_req(eport, "POST", "/v1/chat/completions", make_chat_req(text, "thinking", false).dump());
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK_EQ(j["choices"][0]["message"]["content"].str(), text);
    CHECK_EQ(j["choices"][0]["message"]["reasoning_content"].str(), std::string(""));
    CHECK_EQ(j["choices"][0]["finish_reason"].str(), std::string("stop"));

    // Invalid JSON and invalid role -> 400
    CHECK_EQ(http_req(eport, "POST", "/v1/chat/completions", "{bad").status, 400);
    CHECK_EQ(http_req(eport, "POST", "/v1/chat/completions",
                      R"({"messages":[{"role":"wizard","content":"x"}]})").status, 400);

    esrv.stop();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Area 5: /v1/completions validation and prompt formats
// ---------------------------------------------------------------------------------------------------------------
void test_completions_validation(const tok::Tokenizer& tk) {
  MockBackend be(tk);
  be.set_reply_text("completed text");

  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  // Invalid JSON and non-object JSON -> 400
  CHECK_EQ(http_req(port, "POST", "/v1/completions", "{bad json").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", "[1,2,3]").status, 400);

  // Invalid prompt shapes -> 400
  CHECK_EQ(http_req(port, "POST", "/v1/completions", "{}").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":[]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":{"a":1}})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":["a","b"]})").status, 400);

  // Token-ID array prompt -> 200 and exact token IDs forwarded to backend
  {
    Resp r = http_req(port, "POST", "/v1/completions", R"({"prompt":[0,67,68,69]})");
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK_EQ(j["object"].str(), std::string("text_completion"));
    CHECK_EQ(j["choices"][0]["text"].str(), std::string("completed text"));
    CHECK_EQ(j["usage"]["prompt_tokens"].as_int(), 4);
    std::vector<int32_t> expected = {0, 67, 68, 69};
    CHECK(be.last_prompt == expected);
  }

  // Single-string array prompt -> 200 and tokenized string forwarded to backend
  {
    Resp r = http_req(port, "POST", "/v1/completions", R"({"prompt":["hello"]})");
    CHECK_EQ(r.status, 200);
    std::vector<int32_t> expected = tk.encode("hello", true, false);
    CHECK(be.last_prompt == expected);
  }

  // Streaming /v1/completions with max_tokens -> finish_reason: "length"
  {
    Resp r = http_req(port, "POST", "/v1/completions", R"({"prompt":"hi","stream":true,"max_tokens":4})");
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string text, fin;
    for (const auto& e : ev) {
      text += e["choices"][0]["text"].as_string();
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(text, std::string("comp"));
    CHECK_EQ(fin, std::string("length"));
  }

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Area 6: Non-GPU multimodal guard paths
// ---------------------------------------------------------------------------------------------------------------
void test_multimodal_guards(const tok::Tokenizer& tk) {
  // 1. Default Backend::prepare_images() over HTTP (non-empty image_blocks -> 400)
  {
    MockBackend be(tk);
    be.set_reply_text("should not run");
    server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());

    std::string img_req =
        R"({"messages":[{"role":"user","content":[)"
        R"({"type":"text","text":"describe"},)"
        R"({"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}})"
        R"(]}]})";
    Resp r = http_req(srv.port(), "POST", "/v1/chat/completions", img_req);
    CHECK_EQ(r.status, 400);
    CHECK(r.body.find("mmproj") != std::string::npos);
    CHECK_EQ(be.call_count, 0);

    // Direct call to default Backend::prepare_images with empty image_blocks succeeds
    std::vector<int32_t> raw = {0, 10, 11}, expanded;
    std::vector<server::ImageAttachment> atts;
    std::string err;
    int status = 0;
    CHECK(be.prepare_images({}, raw, expanded, atts, &err, &status));
    CHECK(expanded == raw);
    CHECK(atts.empty());

    srv.stop();
  }

  // 2. prepare_multimodal_images() with ve == nullptr
  {
    std::vector<int32_t> raw = {0, ds41::kImageTokenId, 5}, expanded;
    std::vector<server::ImageAttachment> atts;
    std::string err;
    int status = 0;

    // Empty image_blocks -> succeeds even when ve == nullptr
    CHECK(server::prepare_multimodal_images(nullptr, 5120, {}, raw, expanded, atts, &err, &status));
    CHECK(expanded == raw);
    CHECK(atts.empty());

    // Non-empty image_blocks with ve == nullptr -> false + HTTP 400
    json::Value img_block = json::Value::object();
    img_block.set("type", json::Value("image_url"));
    status = 0;
    err.clear();
    CHECK(!server::prepare_multimodal_images(nullptr, 5120, {img_block}, raw, expanded, atts, &err, &status));
    CHECK_EQ(status, 400);
    CHECK(err.find("mmproj") != std::string::npos);
  }

  // 3. slice_image_attachments() bounds checks & valid partial slicing
  {
    std::vector<ds41::VlSpan> spans;
    std::string err;
    std::vector<float> buf1(16, 1.0f);  // 4 tokens * dim 4
    std::vector<float> buf2(12, 2.0f);  // 3 tokens * dim 4

    // Empty images
    CHECK(server::slice_image_attachments({}, 0, 10, 4, spans, &err));
    CHECK(spans.empty());
    CHECK(server::slice_image_attachments({}, 0, 0, 4, spans, &err));
    CHECK(!server::slice_image_attachments({}, 0, -1, 4, spans, &err));
    CHECK(!server::slice_image_attachments({}, 0, 0, 0, spans, &err));
    CHECK(!server::slice_image_attachments({}, 0, 10, 0, spans, &err));

    server::ImageAttachment valid1;
    valid1.start = 2;
    valid1.n_tokens = 4;
    valid1.embeds = buf1.data();
    valid1.embeds_len = buf1.size();

    // Non-positive model_dim / seg_len / negative seg_off with non-empty images
    CHECK(!server::slice_image_attachments({valid1}, 0, 10, 0, spans, &err));
    CHECK(!server::slice_image_attachments({valid1}, 0, 10, -4, spans, &err));
    CHECK(!server::slice_image_attachments({valid1}, 0, -1, 4, spans, &err));
    CHECK(server::slice_image_attachments({valid1}, 0, 0, 4, spans, &err));
    CHECK(spans.empty());
    err.clear();
    CHECK(!server::slice_image_attachments({valid1}, -1, 10, 4, spans, &err));
    CHECK(!err.empty());

    // Negative cur.start
    {
      auto bad = valid1;
      bad.start = -1;
      err.clear();
      CHECK(!server::slice_image_attachments({bad}, 0, 10, 4, spans, &err));
      CHECK(!err.empty());
    }

    // Non-positive cur.n_tokens
    {
      auto bad = valid1;
      bad.n_tokens = 0;
      err.clear();
      CHECK(!server::slice_image_attachments({bad}, 0, 10, 4, spans, &err));
      CHECK(!err.empty());
      bad.n_tokens = -2;
      CHECK(!server::slice_image_attachments({bad}, 0, 10, 4, spans, &err));
    }

    // Null embeds pointer
    {
      auto bad = valid1;
      bad.embeds = nullptr;
      err.clear();
      CHECK(!server::slice_image_attachments({bad}, 0, 10, 4, spans, &err));
      CHECK(!err.empty());
    }

    // Short embeds_len (< n_tokens * model_dim)
    {
      auto bad = valid1;
      bad.embeds_len = 15;  // needs 4 * 4 = 16
      err.clear();
      CHECK(!server::slice_image_attachments({bad}, 0, 10, 4, spans, &err));
      CHECK(!err.empty());
    }

    // Overlapping spans: [2, 6) and [5, 8)
    {
      server::ImageAttachment overlap;
      overlap.start = 5;
      overlap.n_tokens = 3;
      overlap.embeds = buf2.data();
      overlap.embeds_len = buf2.size();
      err.clear();
      CHECK(!server::slice_image_attachments({valid1, overlap}, 0, 10, 4, spans, &err));
      CHECK(!err.empty());
    }

    // Unsorted spans: [8, 11) followed by [2, 6)
    {
      server::ImageAttachment second;
      second.start = 8;
      second.n_tokens = 3;
      second.embeds = buf2.data();
      second.embeds_len = buf2.size();
      err.clear();
      CHECK(!server::slice_image_attachments({second, valid1}, 0, 12, 4, spans, &err));
      CHECK(!err.empty());
    }

    // Valid partial multi-span slice: [2, 6) and [8, 11) sliced by seg [4, 10)
    {
      server::ImageAttachment valid2;
      valid2.start = 8;
      valid2.n_tokens = 3;
      valid2.embeds = buf2.data();
      valid2.embeds_len = buf2.size();
      err.clear();
      CHECK(server::slice_image_attachments({valid1, valid2}, 4, 6, 4, spans, &err));
      CHECK(err.empty());
      CHECK_EQ(spans.size(), (size_t)2);
      CHECK_EQ(spans[0].start, 0);
      CHECK_EQ(spans[0].len, 2);
      CHECK_EQ(spans[0].embeds, buf1.data() + 2 * 4);
      CHECK_EQ(spans[0].embeds_len, (size_t)8);
      CHECK_EQ(spans[1].start, 4);
      CHECK_EQ(spans[1].len, 2);
      CHECK_EQ(spans[1].embeds, buf2.data());
      CHECK_EQ(spans[1].embeds_len, (size_t)12);
    }
  }
}


// ---------------------------------------------------------------------------------------------------------------
// Area 7: Concurrency & synchronization isolation (stats polling, timings, tool-call IDs)
// ---------------------------------------------------------------------------------------------------------------
// Build a minimal in-memory GPT-2 byte-level BPE tokenizer with DeepSeek special tokens (no GGUF needed).
static bool make_in_memory_tokenizer(tok::Tokenizer& tk, std::string* err) {
  tok::VocabData v;
  v.model = "gpt2";
  v.pre = "joyai-llm";

  int extra = 0;
  for (int b = 0; b < 256; b++) {
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + extra++);
    std::string s;
    if (cp < 0x80) {
      s.push_back((char)cp);
    } else {
      s.push_back((char)(0xC0 | (cp >> 6)));
      s.push_back((char)(0x80 | (cp & 0x3F)));
    }
    v.tokens.push_back(std::move(s));
    v.types.push_back(tok::kTokNormal);
  }

  auto add_special = [&](const char* text, tok::TokenType ty) -> int32_t {
    int32_t id = (int32_t)v.tokens.size();
    v.tokens.emplace_back(text);
    v.types.push_back(ty);
    return id;
  };

  v.bos = add_special(chat::kBos, tok::kTokControl);
  v.eos = add_special(chat::kEos, tok::kTokControl);
  add_special("<｜System｜>", tok::kTokControl);
  add_special("<｜User｜>", tok::kTokControl);
  add_special("<｜Assistant｜>", tok::kTokControl);
  add_special(chat::kThinkStart, tok::kTokUserDefined);
  add_special(chat::kThinkEnd, tok::kTokUserDefined);
  add_special(chat::kDsml, tok::kTokUserDefined);

  return tk.init(std::move(v), err);
}


bool recv_more(int fd, std::string& buf) {
  char tmp[8192];
  ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
  if (k <= 0) return false;
  buf.append(tmp, (size_t)k);
  return true;
}

bool send_http_request(int fd, const std::string& method, const std::string& path,
                       const std::string& body = "") {
  std::string req = method + " " + path +
                    " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\n"
                    "Content-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body;
  return server::send_all(fd, req.data(), req.size());
}

// ---------------------------------------------------------------------------------------------------------------
// Controlled concurrency backend mirroring ModelBackend's synchronization model
// ---------------------------------------------------------------------------------------------------------------

struct ControlledBackend : public server::Backend {
  explicit ControlledBackend(const tok::Tokenizer& tk) : tok_(tk) {}

  std::string model_id() const override { return "test-sync-model"; }
  int max_context() const override { return 4096; }

  void configure_next(std::string reply_text, server::GenStats target_stats, bool pause_in_generate,
                      int extra_hist_steps = 0) {
    std::lock_guard<std::mutex> lk(cfg_mu_);
    plans_.push_back(Plan{std::move(reply_text), target_stats, pause_in_generate, extra_hist_steps});
  }

  void wait_until_in_generate(int expected_calls) {
    std::unique_lock<std::mutex> lk(gate_mu_);
    gate_cv_.wait(lk, [&] { return started_calls_ >= expected_calls; });
  }

  void release_generate() {
    {
      std::lock_guard<std::mutex> lk(gate_mu_);
      release_gen_ = true;
    }
    gate_cv_.notify_all();
  }

  void reset_gate() {
    std::lock_guard<std::mutex> lk(gate_mu_);
    release_gen_ = false;
  }

  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    Plan plan;
    {
      std::lock_guard<std::mutex> lk(cfg_mu_);
      if (!plans_.empty()) {
        plan = std::move(plans_.front());
        plans_.erase(plans_.begin());
      }
    }

    // Mirror ModelBackend::generate(): immediately reset last_ and set prompt_n under smu_.
    {
      std::lock_guard<std::mutex> lk(smu_);
      requests_++;
      phase_ = "prefill";
      last_ = server::GenStats{};
      last_.prompt_n = (int)prompt.size();
    }

    hist_.clear();
    context_used_.store(0, std::memory_order_relaxed);
    hist_ = prompt;
    context_used_.store(hist_.size(), std::memory_order_relaxed);

    {
      std::lock_guard<std::mutex> lk(smu_);
      phase_ = "decode";
    }

    {
      std::lock_guard<std::mutex> lk(gate_mu_);
      started_calls_++;
    }
    gate_cv_.notify_all();

    if (plan.pause_in_generate) {
      std::unique_lock<std::mutex> lk(gate_mu_);
      gate_cv_.wait(lk, [&] { return release_gen_; });
    }

    // Exercise hist_ reallocations while concurrent /v1/stats polls read context_used_.
    for (int i = 0; i < plan.extra_hist_steps; i++) {
      hist_.push_back((int32_t)(i % 128));
      context_used_.store(hist_.size(), std::memory_order_relaxed);
    }

    std::vector<int32_t> out = tok_.encode(plan.reply_text, true, false);
    out.push_back(tok_.eos());

    int emitted = 0;
    server::Finish fin = server::Finish::Stop;
    for (int32_t id : out) {
      if (p.max_tokens >= 0 && emitted >= p.max_tokens) {
        fin = server::Finish::Length;
        break;
      }
      if (!emit(id)) {
        fin = server::Finish::Cancelled;
        break;
      }
      emitted++;
      hist_.push_back(id);
      context_used_.store(hist_.size(), std::memory_order_relaxed);
      if (tok_.is_eog(id)) {
        fin = server::Finish::Stop;
        break;
      }
    }

    {
      std::lock_guard<std::mutex> lk(smu_);
      last_ = plan.stats;
      phase_ = "idle";
    }
    return fin;
  }

  server::GenStats last_stats() const override {
    std::lock_guard<std::mutex> lk(smu_);
    return last_;
  }

  std::string status_json() const override {
    std::lock_guard<std::mutex> lk(smu_);
    json::Value r = json::Value::object();
    r.set("model", json::Value(model_id()));
    r.set("phase", json::Value(phase_));
    r.set("context_used", json::Value((long long)context_used_.load(std::memory_order_relaxed)));
    r.set("context_max", json::Value((long long)max_context()));
    r.set("requests", json::Value(requests_));
    json::Value l = json::Value::object();
    l.set("prompt_n", json::Value((long long)last_.prompt_n));
    l.set("cache_n", json::Value((long long)last_.cached_n));
    l.set("prompt_ms", json::Value(last_.prompt_ms));
    l.set("predicted_n", json::Value((long long)last_.predicted_n));
    l.set("predicted_ms", json::Value(last_.predicted_ms));
    r.set("last", std::move(l));
    return r.dump();
  }

 private:
  struct Plan {
    std::string reply_text;
    server::GenStats stats;
    bool pause_in_generate = false;
    int extra_hist_steps = 0;
  };

  const tok::Tokenizer& tok_;
  std::vector<int32_t> hist_;
  std::atomic<size_t> context_used_{0};

  mutable std::mutex smu_;
  server::GenStats last_;
  std::string phase_ = "idle";
  long long requests_ = 0;

  std::mutex cfg_mu_;
  std::vector<Plan> plans_;

  std::mutex gate_mu_;
  std::condition_variable gate_cv_;
  int started_calls_ = 0;
  bool release_gen_ = false;
};

static std::string make_chat_body(const std::string& user_text, bool stream) {
  json::Value rq = json::Value::object();
  json::Value msgs = json::Value::array();
  json::Value um = json::Value::object();
  um.set("role", json::Value("user"));
  um.set("content", json::Value(user_text));
  msgs.push_back(std::move(um));
  rq.set("messages", std::move(msgs));
  rq.set("thinking_mode", json::Value("chat"));
  rq.set("stream", json::Value(stream));
  return rq.dump();
}

static std::string make_tool_reply() {
  return "Checking.\n\n<｜DSML｜ calls>\n"
         "<｜DSML｜ invoke name=\"get_weather\">\n"
         "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n"
         "</｜DSML｜ invoke>\n"
         "<｜DSML｜ invoke name=\"get_time\">\n"
         "<｜DSML｜ parameter name=\"tz\" string=\"true\">UTC</｜DSML｜ parameter>\n"
         "</｜DSML｜ invoke>\n"
         "</｜DSML｜ calls>";
}

static std::string extract_seq_num(const std::string& id, const std::string& prefix) {
  if (id.rfind(prefix, 0) != 0) return "";
  return id.substr(prefix.size());
}

// Launch a streaming chat request and wait until its initial SSE chunk arrives.
// Because handle_chat() sends SSE headers + the initial role chunk AFTER ++req_counter_ and BEFORE locking gen_mu_,
// receiving the first SSE event deterministically proves req_counter_ has advanced and the request is queued on gen_mu_.
static void start_overlapping_stream_chat(int port, const std::string& user_text, std::thread& out_thr,
                                          Resp& out_resp, std::mutex& ready_mu, std::condition_variable& ready_cv,
                                          bool& ready_flag) {
  out_thr = std::thread([port, user_text, &out_resp, &ready_mu, &ready_cv, &ready_flag] {
    int fd = connect_to(port);
    if (fd < 0) {
      {
        std::lock_guard<std::mutex> lk(ready_mu);
        ready_flag = true;
      }
      ready_cv.notify_all();
      return;
    }
    send_http_request(fd, "POST", "/v1/chat/completions", make_chat_body(user_text, true));
    std::string buf;
    // Wait until the initial SSE role event has been received (proves ++req_counter_ already ran).
    while (buf.find("data: ") == std::string::npos || buf.find("\n\n") == std::string::npos) {
      if (!recv_more(fd, buf)) break;
    }
    {
      std::lock_guard<std::mutex> lk(ready_mu);
      ready_flag = true;
    }
    ready_cv.notify_all();
    read_resp(fd, buf, out_resp);
    ::close(fd);
  });
  std::unique_lock<std::mutex> lk(ready_mu);
  ready_cv.wait(lk, [&] { return ready_flag; });
}

// ---------------------------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------------------------

static void test_concurrent_stats_polling(int port, ControlledBackend& be) {
  server::GenStats s{12, 0, 15.0, 200, 40.0};
  be.reset_gate();
  be.configure_next("stats polling ok", s, /*pause_in_generate=*/false, /*extra_hist_steps=*/500);

  std::atomic<bool> stop_poll{false};
  std::atomic<int> poll_ok{0};
  std::atomic<int> poll_bad{0};

  std::vector<std::thread> pollers;
  for (int i = 0; i < 4; i++) {
    pollers.emplace_back([&] {
      while (!stop_poll.load(std::memory_order_relaxed)) {
        Resp r = http_req(port, "GET", "/v1/stats");
        json::Value j;
        if (r.status == 200 && json::parse(r.body, j) && j.is_object() && j["context_used"].is_number() &&
            j["context_used"].as_int() >= 0) {
          poll_ok.fetch_add(1, std::memory_order_relaxed);
        } else {
          poll_bad.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  // Run several generations while pollers hammer /v1/stats.
  for (int iter = 0; iter < 5; iter++) {
    if (iter > 0) be.configure_next("stats polling ok", s, false, 500);
    Resp r = http_req(port, "POST", "/v1/chat/completions", make_chat_body("poll test " + std::to_string(iter), false));
    CHECK_EQ(r.status, 200);
  }

  stop_poll.store(true, std::memory_order_relaxed);
  for (auto& t : pollers) t.join();

  CHECK(poll_ok.load() > 0);
  CHECK_EQ(poll_bad.load(), 0);
}

static void test_non_streaming_chat_isolation(int port, ControlledBackend& be, int& call_count) {
  server::GenStats stats_a{111, 11, 12.5, 42, 84.0};
  server::GenStats stats_b{222, 22, 25.0, 7, 14.0};
  be.reset_gate();
  be.configure_next(make_tool_reply(), stats_a, /*pause_in_generate=*/true);
  be.configure_next(make_tool_reply(), stats_b, /*pause_in_generate=*/false);

  Resp resp_a;
  std::thread thr_a([&] {
    resp_a = http_req(port, "POST", "/v1/chat/completions", make_chat_body("request A", false));
  });

  call_count++;
  be.wait_until_in_generate(call_count);

  std::mutex rmu;
  std::condition_variable rcv;
  bool rready = false;
  Resp resp_b;
  std::thread thr_b;
  start_overlapping_stream_chat(port, "request B", thr_b, resp_b, rmu, rcv, rready);

  // Release A while B is guaranteed to have incremented req_counter_ and be waiting on gen_mu_.
  be.release_generate();
  call_count++;

  thr_a.join();
  thr_b.join();

  CHECK_EQ(resp_a.status, 200);
  json::Value ja = json::parse_or_null(resp_a.body);
  std::string seq_a = extract_seq_num(ja["id"].as_string(), "chatcmpl-");
  CHECK(!seq_a.empty());

  // Tool-call IDs must match Request A's own sequence number, not Request B's.
  const json::Value& tcs_a = ja["choices"][0]["message"]["tool_calls"];
  CHECK_EQ(tcs_a.size(), (size_t)2);
  CHECK_EQ(tcs_a[0]["id"].as_string(), "call_" + seq_a + "_0");
  CHECK_EQ(tcs_a[1]["id"].as_string(), "call_" + seq_a + "_1");

  // Timings must match Request A's GenStats, not Request B's reset/overwritten GenStats.
  const json::Value& ta = ja["timings"];
  CHECK_EQ(ta["prompt_n"].as_int(), (long long)stats_a.prompt_n);
  CHECK_EQ(ta["cache_n"].as_int(), (long long)stats_a.cached_n);
  CHECK_EQ(ta["predicted_n"].as_int(), (long long)stats_a.predicted_n);
  CHECK(ta["prompt_ms"].as_double() == stats_a.prompt_ms);
  CHECK(ta["predicted_ms"].as_double() == stats_a.predicted_ms);

  // Verify Request B also got its own distinct sequence number, tool-call IDs, and timings.
  CHECK_EQ(resp_b.status, 200);
  bool done_b = false;
  auto ev_b = parse_sse(resp_b.body, &done_b);
  CHECK(done_b);
  std::string seq_b;
  std::vector<std::string> tc_ids_b;
  json::Value timings_b;
  for (const auto& e : ev_b) {
    if (seq_b.empty()) seq_b = extract_seq_num(e["id"].as_string(), "chatcmpl-");
    const json::Value& dtc = e["choices"][0]["delta"]["tool_calls"];
    if (dtc.is_array()) {
      for (const auto& tc : dtc.arr()) tc_ids_b.push_back(tc["id"].as_string());
    }
    if (e.has("timings")) timings_b = e["timings"];
  }
  CHECK(!seq_b.empty());
  CHECK(seq_a != seq_b);
  CHECK_EQ(tc_ids_b.size(), (size_t)2);
  CHECK_EQ(tc_ids_b[0], "call_" + seq_b + "_0");
  CHECK_EQ(tc_ids_b[1], "call_" + seq_b + "_1");
  CHECK_EQ(timings_b["prompt_n"].as_int(), (long long)stats_b.prompt_n);
  CHECK_EQ(timings_b["predicted_n"].as_int(), (long long)stats_b.predicted_n);
}

static void test_streaming_chat_isolation(int port, ControlledBackend& be, int& call_count) {
  server::GenStats stats_a{333, 33, 18.0, 55, 110.0};
  server::GenStats stats_b{444, 44, 30.0, 9, 18.0};
  be.reset_gate();
  be.configure_next(make_tool_reply(), stats_a, /*pause_in_generate=*/true);
  be.configure_next("plain reply B", stats_b, /*pause_in_generate=*/false);

  Resp resp_a;
  std::thread thr_a([&] {
    resp_a = http_req(port, "POST", "/v1/chat/completions", make_chat_body("stream A", true));
  });

  call_count++;
  be.wait_until_in_generate(call_count);

  std::mutex rmu;
  std::condition_variable rcv;
  bool rready = false;
  Resp resp_b;
  std::thread thr_b;
  start_overlapping_stream_chat(port, "stream B", thr_b, resp_b, rmu, rcv, rready);

  be.release_generate();
  call_count++;

  thr_a.join();
  thr_b.join();

  CHECK_EQ(resp_a.status, 200);
  bool done_a = false;
  auto ev_a = parse_sse(resp_a.body, &done_a);
  CHECK(done_a);
  std::string seq_a;
  std::vector<std::string> tc_ids_a;
  json::Value timings_a;
  for (const auto& e : ev_a) {
    if (seq_a.empty()) seq_a = extract_seq_num(e["id"].as_string(), "chatcmpl-");
    const json::Value& dtc = e["choices"][0]["delta"]["tool_calls"];
    if (dtc.is_array()) {
      for (const auto& tc : dtc.arr()) tc_ids_a.push_back(tc["id"].as_string());
    }
    if (e.has("timings")) timings_a = e["timings"];
  }
  CHECK(!seq_a.empty());
  CHECK_EQ(tc_ids_a.size(), (size_t)2);
  CHECK_EQ(tc_ids_a[0], "call_" + seq_a + "_0");
  CHECK_EQ(tc_ids_a[1], "call_" + seq_a + "_1");
  CHECK_EQ(timings_a["prompt_n"].as_int(), (long long)stats_a.prompt_n);
  CHECK_EQ(timings_a["cache_n"].as_int(), (long long)stats_a.cached_n);
  CHECK_EQ(timings_a["predicted_n"].as_int(), (long long)stats_a.predicted_n);
  CHECK(timings_a["prompt_ms"].as_double() == stats_a.prompt_ms);
  CHECK(timings_a["predicted_ms"].as_double() == stats_a.predicted_ms);
}

static void test_completion_timings_isolation(int port, ControlledBackend& be, int& call_count) {
  server::GenStats stats_a{555, 55, 22.0, 66, 132.0};
  server::GenStats stats_b{666, 66, 40.0, 5, 10.0};
  be.reset_gate();
  be.configure_next("completion output A", stats_a, /*pause_in_generate=*/true);
  be.configure_next("chat output B", stats_b, /*pause_in_generate=*/false);

  json::Value cr = json::Value::object();
  cr.set("prompt", json::Value("raw prompt A"));
  cr.set("stream", json::Value(false));
  const std::string cr_body = cr.dump();

  Resp resp_a;
  std::thread thr_a([&] {
    resp_a = http_req(port, "POST", "/v1/completions", cr_body);
  });

  call_count++;
  be.wait_until_in_generate(call_count);

  std::mutex rmu;
  std::condition_variable rcv;
  bool rready = false;
  Resp resp_b;
  std::thread thr_b;
  start_overlapping_stream_chat(port, "overlapping chat", thr_b, resp_b, rmu, rcv, rready);

  be.release_generate();
  call_count++;

  thr_a.join();
  thr_b.join();

  CHECK_EQ(resp_a.status, 200);
  json::Value ja = json::parse_or_null(resp_a.body);
  CHECK_EQ(ja["object"].as_string(), std::string("text_completion"));
  const json::Value& ta = ja["timings"];
  CHECK_EQ(ta["prompt_n"].as_int(), (long long)stats_a.prompt_n);
  CHECK_EQ(ta["cache_n"].as_int(), (long long)stats_a.cached_n);
  CHECK_EQ(ta["predicted_n"].as_int(), (long long)stats_a.predicted_n);
  CHECK(ta["prompt_ms"].as_double() == stats_a.prompt_ms);
  CHECK(ta["predicted_ms"].as_double() == stats_a.predicted_ms);
}


void test_concurrency_and_isolation() {
  tok::Tokenizer tk;
  std::string err;
  CHECK(make_in_memory_tokenizer(tk, &err));
  if (!err.empty()) {
    fprintf(stderr, "tokenizer init error: %s\n", err.c_str());
    return;
  }

  ControlledBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start(&err));
  const int port = srv.port();
  CHECK(port > 0);

  test_concurrent_stats_polling(port, be);
  int call_count = 5;  // 5 generations ran inside test_concurrent_stats_polling
  test_non_streaming_chat_isolation(port, be, call_count);
  test_streaming_chat_isolation(port, be, call_count);
  test_completion_timings_isolation(port, be, call_count);

  srv.stop();
}

}  // namespace

int main() {
  std::signal(SIGPIPE, SIG_IGN);
  auto tk = make_synth_tokenizer();
  test_read_request_and_keepalive(*tk);
  test_routes_and_verbs(*tk);
  test_parse_params_and_stop(*tk);
  test_chat_streaming_and_protocol(*tk);
  test_completions_validation(*tk);
  test_multimodal_guards(*tk);
  test_concurrency_and_isolation();
  fprintf(stderr, "test_server: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
