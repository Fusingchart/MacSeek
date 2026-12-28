// tests for module tok: tokenizer (vs llama-tokenize oracle ids), detokenizer + streaming UTF-8, JSON,
// chat formatting (DeepSeek encoding.py test vectors), reply parsing, HTTP server with the echo backend.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/timer.hpp"
#include "server/http.hpp"
#include "tok/chat.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                          \
  do {                                                                    \
    if (c) g_pass++;                                                      \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } \
  } while (0)
#define CHECK_EQ(a, b)                                                                              \
  do {                                                                                              \
    auto _a = (a); auto _b = (b);                                                                   \
    if (_a == _b) g_pass++;                                                                         \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b); }      \
  } while (0)

static std::string data_dir() {
  std::string f = __FILE__;
  return f.substr(0, f.rfind('/')) + "/data";
}
static bool slurp(const std::string& p, std::string& out) {
  std::ifstream in(p, std::ios::binary);
  if (!in) return false;
  std::stringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  return true;
}
static bool valid_utf8(const std::string& s) { return tok::utf8_sanitize(s) == s; }

// ---------------------------------------------------------------------------------------------------------------
static void test_json() {
  CHECK_EQ(json::py_float_repr(1.0), std::string("1.0"));
  CHECK_EQ(json::py_float_repr(0.1), std::string("0.1"));
  CHECK_EQ(json::py_float_repr(1e-05), std::string("1e-05"));
  CHECK_EQ(json::py_float_repr(0.0001), std::string("0.0001"));
  CHECK_EQ(json::py_float_repr(1e16), std::string("1e+16"));
  CHECK_EQ(json::py_float_repr(1e15), std::string("1000000000000000.0"));
  CHECK_EQ(json::py_float_repr(123456.789), std::string("123456.789"));
  CHECK_EQ(json::py_float_repr(-0.0), std::string("-0.0"));
  CHECK_EQ(json::py_float_repr(1.5e-07), std::string("1.5e-07"));
  CHECK_EQ(json::py_float_repr(1e22), std::string("1e+22"));
  CHECK_EQ(json::py_float_repr(0.0), std::string("0.0"));
  CHECK_EQ(json::py_float_repr(std::numeric_limits<double>::quiet_NaN()), std::string("NaN"));
  CHECK_EQ(json::py_float_repr(std::numeric_limits<double>::infinity()), std::string("Infinity"));
  CHECK_EQ(json::py_float_repr(-std::numeric_limits<double>::infinity()), std::string("-Infinity"));

  json::Value v;
  std::string err;
  CHECK(json::parse(R"({"b": 1, "a": [true, null, 2.50, "x\u00e9\ud83d\ude00\n\u0001"], "c": {"z": -0, "y": 1E2}})", v, &err));
  CHECK_EQ(v.dump(), std::string("{\"b\": 1, \"a\": [true, null, 2.5, \"xé😀\\n\\u0001\"], \"c\": {\"z\": 0, \"y\": 100.0}}"));
  CHECK(!json::parse("{\"a\": }", v, &err));
  CHECK(!json::parse("[1, 2", v, &err));

  // NaN / Infinity / -Infinity parsing and round-trip dump
  CHECK(json::parse("[NaN, Infinity, -Infinity]", v, &err));
  CHECK(v.is_array() && v.size() == 3);
  CHECK(std::isnan(v[0].as_double()));
  CHECK(std::isinf(v[1].as_double()) && v[1].as_double() > 0);
  CHECK(std::isinf(v[2].as_double()) && v[2].as_double() < 0);
  CHECK_EQ(v.dump(), std::string("[NaN, Infinity, -Infinity]"));

  // Lone high surrogate backtracking (\ud800 followed by non-low-surrogate \uXXXX or plain char)
  CHECK(json::parse(R"("\ud800\u0041")", v, &err));
  CHECK_EQ(v.str(), std::string("\xED\xA0\x80" "A", 4));
  CHECK(json::parse(R"("\ud800x")", v, &err));
  CHECK_EQ(v.str(), std::string("\xED\xA0\x80" "x", 4));
  CHECK(json::parse(R"("\ud800\ud801")", v, &err));
  CHECK_EQ(v.str(), std::string("\xED\xA0\x80\xED\xA0\x81", 6));

  // Nesting depth limit: 512 succeeds, 513 fails
  CHECK(json::parse(std::string(512, '[') + std::string(512, ']'), v, &err));
  err.clear();
  CHECK(!json::parse(std::string(513, '[') + std::string(513, ']'), v, &err));
  CHECK(err.find("nesting too deep") != std::string::npos);

  // Duplicate object keys: last wins (Python semantics)
  CHECK(json::parse(R"({"k": 1, "m": 2, "k": 3})", v, &err));
  CHECK_EQ(v.size(), (size_t)2);
  CHECK_EQ(v["k"].as_int(), 3LL);
  CHECK_EQ(v.dump(), std::string("{\"k\": 3, \"m\": 2}"));

  // Escape, number, literal, and EOF error paths
  for (const char* bad : {
           "", "   ", R"("unterminated)", "\"trail\\", R"("\x")", R"("\u12")", R"("\u123g")",
           "-", "-x", "Inf", "123 456", "{1: 2}", R"({"a" 1})", R"({"a": 1 "b": 2})", "[1 2]", "tru",
       }) {
    err.clear();
    CHECK(!json::parse(bad, v, &err) && !err.empty());
  }

  // Value API: truthy(), Null->Array and Null->Object promotion, erase(), find(), defaults, parse_or_null()
  CHECK(!json::Value().truthy());
  CHECK(!json::Value(false).truthy() && json::Value(true).truthy());
  CHECK(!json::Value(0).truthy() && json::Value(1).truthy());
  CHECK(!json::Value("").truthy() && json::Value("x").truthy());
  CHECK(!json::Value::array().truthy() && !json::Value::object().truthy());
  json::Value pa;
  pa.push_back(json::Value(42));
  CHECK(pa.is_array() && pa.truthy() && pa.size() == 1 && pa[0].as_int() == 42);
  json::Value po;
  po.set("x", json::Value(1));
  CHECK(po.is_object() && po.truthy() && po.has("x") && po.find("missing") == nullptr);
  po.set("x", json::Value("two"));
  CHECK_EQ(po["x"].as_string(), std::string("two"));
  po.erase("x");
  CHECK(!po.has("x") && po["x"].is_null());
  CHECK_EQ(json::Value("s").as_bool(true), true);
  CHECK_EQ(json::Value("s").as_int(9), 9LL);
  CHECK_EQ(json::Value("s").as_double(3.5), 3.5);
  CHECK_EQ(json::Value(5).as_string("fb"), std::string("fb"));
  CHECK(json::parse_or_null("{bad").is_null());
  CHECK_EQ(json::parse_or_null("123").as_int(), 123LL);
}

// ---------------------------------------------------------------------------------------------------------------
static void test_tokenizer_oracle(const tok::Tokenizer& tk) {
  // tests/data/tok/<name> + <name>.ids were produced by Homebrew llama-tokenize (tools/tok_oracle_check.py)
  std::string dir = data_dir() + "/tok";
  DIR* d = opendir(dir.c_str());
  CHECK(d != nullptr);
  if (!d) return;
  int files = 0;
  while (dirent* e = readdir(d)) {
    std::string n = e->d_name;
    if (n.size() < 5 || n.substr(n.size() - 4) != ".ids") continue;
    std::string text, ids_s;
    std::string base = n.substr(0, n.size() - 4);
    CHECK(slurp(dir + "/" + base, text) && slurp(dir + "/" + n, ids_s));
    std::vector<int32_t> want;
    std::istringstream is(ids_s);
    for (int32_t x; is >> x;) want.push_back(x);
    std::vector<int32_t> got = tk.encode(text);
    bool ok = got == want;
    if (!ok) {
      size_t i = 0;
      while (i < got.size() && i < want.size() && got[i] == want[i]) i++;
      fprintf(stderr, "  %s: mismatch at token %zu (got %zu want %zu tokens)\n", base.c_str(), i, got.size(),
              want.size());
    }
    CHECK(ok);
    // round trip (exact for valid UTF-8 input)
    if (valid_utf8(text)) CHECK(tk.decode(got) == text);
    files++;
  }
  closedir(d);
  CHECK(files >= 10);
  fprintf(stderr, "  oracle files checked: %d\n", files);
}

static void test_tokenizer_basics(const tok::Tokenizer& tk) {
  CHECK_EQ(tk.n_vocab(), 129280);
  CHECK_EQ(tk.bos(), 0);
  CHECK_EQ(tk.eos(), 1);
  CHECK_EQ(tk.find_token("<｜User｜>"), 128803);
  CHECK_EQ(tk.find_token("<think>"), 128821);
  CHECK_EQ(tk.find_token("｜DSML｜"), 128825);
  CHECK(tk.encode("").empty());
  CHECK_EQ(tk.encode("x", true, true).front(), 0);
  // control tokens need parse_special; user-defined (<think>) are always matched (llama.cpp semantics)
  auto a = tk.encode("<｜User｜><think>", false);
  CHECK(a.size() > 2 && a.back() == 128821);
  auto b = tk.encode("<｜User｜><think>", true);
  CHECK(b.size() == 2 && b[0] == 128803 && b[1] == 128821);
  // pre-tokenizer pieces
  auto p = tk.pretokenize("Hello world!! 12345 你好abc\n\n  x");
  std::vector<std::string> want = {"Hello", " world", "!!", " ", "123", "45", " ", "你好", "abc", "\n\n", " ", " x"};
  CHECK(p == want);
  // control tokens render only with special=true
  CHECK(tk.piece(1, true) == "<｜end▁of▁sentence｜>");
  CHECK(tk.piece(1, false).empty());
  CHECK(tk.piece(128821, false) == "<think>");  // user-defined: always rendered
  // invalid UTF-8 -> U+FFFD tokens, never crashes
  auto inv = tk.encode(std::string("a\xff\xc3", 3));
  CHECK(tk.decode(inv) == "a\xEF\xBF\xBD\xEF\xBF\xBD");
}

static void test_stream_decoder(const tok::Tokenizer& tk) {
  std::string text = "naïve 😀👨‍👩‍👧 中文テキスト ≠ €100 \xF0\x9F\x87\xBA\xF0\x9F\x87\xB8 done";
  auto ids = tk.encode(text);
  tok::StreamDecoder dec(tk);
  std::string acc;
  for (int32_t id : ids) {
    std::string s = dec.push(id);
    CHECK(valid_utf8(s));
    acc += s;
  }
  acc += dec.flush();
  CHECK(acc == text);
  // byte tokens of "€" (E2 82 AC) one at a time: nothing is released until the sequence is complete
  uint32_t b2u[256];
  for (int x = 0, n = 0; x < 256; x++) {
    bool direct = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
    b2u[x] = direct ? (uint32_t)x : (uint32_t)(256 + n++);
  }
  std::vector<int32_t> bytes;
  for (unsigned char c : std::string("\xE2\x82\xAC")) {
    uint32_t cp = b2u[c];
    std::string s;
    if (cp < 0x80) s += (char)cp;
    else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
    bytes.push_back(tk.find_token(s));
  }
  CHECK(bytes[0] >= 0 && bytes[1] >= 0 && bytes[2] >= 0);
  tok::StreamDecoder d2(tk);
  CHECK(d2.push(bytes[0]).empty());
  CHECK(d2.push(bytes[1]).empty());
  CHECK_EQ(d2.pending(), (size_t)2);
  CHECK(d2.push(bytes[2]) == "€");
  // truncated tail flushes as U+FFFD
  d2.push(bytes[0]);
  CHECK(d2.flush() == "\xEF\xBF\xBD");
  // invalid continuation -> replacement immediately, the following ASCII passes through
  CHECK(d2.push_bytes("\xE2" "A") == "\xEF\xBF\xBD" "A");
}

static void test_speed(const tok::Tokenizer& tk) {
  std::string text;
  if (!slurp(data_dir() + "/tok/code_python.txt", text)) return;
  std::string big;
  while (big.size() < (4u << 20)) big += text;
  Timer t;
  auto ids = tk.encode(big);
  double ms = t.ms();
  double mbps = big.size() / ms / 1e3;
  fprintf(stderr, "  speed: %.1f MB in %.1f ms = %.1f MB/s (%zu tokens)\n", big.size() / 1e6, ms, mbps, ids.size());
  CHECK(mbps >= 5.0);
}

// ---------------------------------------------------------------------------------------------------------------
static void test_chat_vectors() {
  // DeepSeek reference vectors (encoding/tests on the HF repo); encode_case(case, "chat") semantics
  for (int n = 1; n <= 5; n++) {
    std::string in, want;
    std::string base = data_dir() + "/chat/test_";
    CHECK(slurp(base + "input_" + std::to_string(n) + ".json", in));
    CHECK(slurp(base + "output_" + std::to_string(n) + ".txt", want));
    json::Value body;
    CHECK(json::parse(in, body));
    if (body.is_array()) {
      json::Value b = json::Value::object();
      b.set("messages", body);
      body = b;
    }
    if (!body.has("thinking_mode")) body.set("thinking_mode", json::Value("chat"));
    std::string out, err;
    bool ok = chat::format_request(body, out, &err);
    CHECK(ok);
    if (out != want) fprintf(stderr, "  chat vector %d differs: %s\n", n, err.c_str());
    CHECK(out == want);
  }
}

static void test_chat_misc() {
  json::Value msgs;
  json::parse(R"([{"role":"user","content":"hi"},{"role":"assistant","content":"yo","reasoning_content":"r1"},
                  {"role":"user","content":"again"}])",
              msgs);
  chat::Options o;
  std::string out;
  CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
  CHECK(out ==
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough "
        "the reasoning)\n\n<｜User｜>hi<｜Assistant｜></think>yo<｜end▁of▁sentence｜><｜User｜>again<｜Assistant｜><think>");
  o.drop_thinking = false;
  o.reasoning_effort = json::Value("medium");
  CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
  CHECK(out.find("Reasoning Effort: 75") != std::string::npos);
  CHECK(out.find("<｜Assistant｜><think>r1</think>yo") != std::string::npos);
  // 1214 effort aliases: minimal=50, xhigh=75, none turns thinking off when thinking_mode is omitted
  o.reasoning_effort = json::Value("minimal");
  CHECK(chat::format(msgs, json::Value(), json::Value(), o, out) && out.find("Reasoning Effort: 50") != std::string::npos);
  o.reasoning_effort = json::Value("xhigh");
  CHECK(chat::format(msgs, json::Value(), json::Value(), o, out) && out.find("Reasoning Effort: 75") != std::string::npos);
  {
    json::Value rq = json::Value::object();
    rq.set("messages", msgs);
    rq.set("reasoning_effort", json::Value("none"));
    chat::Options res;
    std::string rout;
    CHECK(chat::format_request(rq, rout, nullptr, &res) && res.thinking_mode == "chat");
    CHECK(rout.find("Reasoning Effort:") == std::string::npos);
  }
  o = chat::Options();
  o.thinking_mode = "chat";
  o.add_generation_prompt = false;
  CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
  CHECK(out == "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>yo<｜end▁of▁sentence｜><｜User｜>again");
  o.reasoning_effort = json::Value(0);
  std::string err;
  CHECK(!chat::format(msgs, json::Value(), json::Value(), o, out, &err) && !err.empty());

  // reply parsing: round trip of a rendered tool call
  std::string reply =
      "plan it</think>Let me check.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter "
      "name=\"location\" string=\"true\">Beijing</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" "
      "string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
  chat::Reply r = chat::parse_reply(reply, true);
  CHECK(r.reasoning == "plan it");
  CHECK(r.content == "Let me check.");
  CHECK(r.tool_calls.size() == 1);
  CHECK(r.tool_calls[0]["function"]["name"].str() == "get_weather");
  CHECK(r.tool_calls[0]["function"]["arguments"].str() == "{\"location\": \"Beijing\", \"days\": 3}");
  chat::Reply r2 = chat::parse_reply("half a thought", true);
  CHECK(r2.reasoning == "half a thought" && r2.content.empty());
  chat::Reply r3 = chat::parse_reply("plain answer<｜end▁of▁sentence｜>", false);
  CHECK(r3.content == "plain answer" && r3.tool_calls.size() == 0);

  // effort_budget() boundaries
  CHECK_EQ(chat::effort_budget(json::Value()), 75);
  CHECK_EQ(chat::effort_budget(json::Value("none")), 75);
  CHECK_EQ(chat::effort_budget(json::Value("minimal")), 50);
  CHECK_EQ(chat::effort_budget(json::Value("low")), 50);
  CHECK_EQ(chat::effort_budget(json::Value("medium")), 75);
  CHECK_EQ(chat::effort_budget(json::Value("high")), 75);
  CHECK_EQ(chat::effort_budget(json::Value("xhigh")), 75);
  CHECK_EQ(chat::effort_budget(json::Value("max")), 100);
  CHECK_EQ(chat::effort_budget(json::Value("ultra")), -1);
  CHECK_EQ(chat::effort_budget(json::Value(1)), 1);
  CHECK_EQ(chat::effort_budget(json::Value(100)), 100);
  CHECK_EQ(chat::effort_budget(json::Value(0)), -1);
  CHECK_EQ(chat::effort_budget(json::Value(101)), -1);
  CHECK_EQ(chat::effort_budget(json::Value(-5)), -1);
  CHECK_EQ(chat::effort_budget(json::Value(50.0)), -1);
  CHECK_EQ(chat::effort_budget(json::Value(true)), -1);

  // format_request() precedence: chat_template_kwargs > top-level; thinking_mode > enable_thinking > thinking > effort=="none"
  {
    json::Value rq;
    CHECK(json::parse(R"({
      "messages": [{"role":"user","content":"hi"}],
      "thinking_mode": "chat",
      "enable_thinking": false,
      "thinking": false,
      "reasoning_effort": "low",
      "drop_thinking": true,
      "add_generation_prompt": true,
      "chat_template_kwargs": {
        "thinking_mode": "thinking",
        "reasoning_effort": 42,
        "drop_thinking": false,
        "add_generation_prompt": false
      }
    })", rq));
    chat::Options res;
    std::string rout;
    CHECK(chat::format_request(rq, rout, &err, &res));
    CHECK_EQ(res.thinking_mode, std::string("thinking"));
    CHECK_EQ(res.reasoning_effort.as_int(), 42LL);
    CHECK(!res.drop_thinking);
    CHECK(!res.add_generation_prompt);
    CHECK(rout.find("Reasoning Effort: 42") != std::string::npos);
    CHECK(rout.find("<｜Assistant｜>") == std::string::npos);
  }
  {
    json::Value rq;
    CHECK(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"enable_thinking":false,"thinking":true})", rq));
    chat::Options res;
    std::string rout;
    CHECK(chat::format_request(rq, rout, &err, &res) && res.thinking_mode == "chat");
  }
  {
    json::Value rq;
    CHECK(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"thinking":false})", rq));
    chat::Options res;
    std::string rout;
    CHECK(chat::format_request(rq, rout, &err, &res) && res.thinking_mode == "chat");
  }

  // Tool namespaces (ns::name, object namespace description, bare tool def) and conflict errors
  {
    json::Value tools;
    CHECK(json::parse(R"([
      {"type":"function","namespace":{"name":"fs","description":"FS tools"},"function":{"name":"read","description":"Read file"}},
      {"name":"net::fetch","description":"Fetch URL"}
    ])", tools));
    json::Value um;
    CHECK(json::parse(R"([{"role":"user","content":"go"}])", um));
    chat::Options co;
    co.thinking_mode = "chat";
    std::string tout;
    CHECK(chat::format(um, tools, json::Value(), co, tout, &err));
    CHECK(tout.find("\"name\": \"fs::read\"") != std::string::npos);
    CHECK(tout.find("FS tools\\nRead file") != std::string::npos);
    CHECK(tout.find("\"name\": \"net::fetch\"") != std::string::npos);
  }
  for (const char* bad_tools : {
           R"([{"namespace":"a","function":{"name":"b::c"}}])",
           R"([{"function":{"name":"a::b::c"}}])",
           R"([{"namespace":"a::b","function":{"name":"c"}}])",
       }) {
    json::Value tools, um;
    CHECK(json::parse(bad_tools, tools));
    CHECK(json::parse(R"([{"role":"user","content":"go"}])", um));
    chat::Options co;
    co.thinking_mode = "chat";
    err.clear();
    CHECK(!chat::format(um, tools, json::Value(), co, out, &err) && !err.empty());
  }

  // DSML argument fallbacks (object, JSON string, double-encoded JSON string, non-object wrap) + sort_tool_results()
  {
    json::Value tmsgs;
    CHECK(json::parse(R"([
      {"role":"user","content":"run"},
      {"role":"assistant","content":"","tool_calls":[
        {"id":"call_1","function":{"name":"t1","arguments":{"k":"v"}}},
        {"id":"call_2","function":{"name":"t2","arguments":"\"{\\\"x\\\": 2}\""}},
        {"function":{"id":"call_3","name":"t3","arguments":"not-json"}}
      ]},
      {"role":"tool","tool_call_id":"call_3","content":"res3"},
      {"role":"tool","tool_call_id":"call_1","content":"res1"},
      {"role":"tool","tool_call_id":"call_2","content":"res2"},
      {"role":"user","content":"after"}
    ])", tmsgs));
    chat::Options co;
    co.thinking_mode = "chat";
    std::string tout;
    CHECK(chat::format(tmsgs, json::Value(), json::Value(), co, tout, &err));
    CHECK(tout.find("name=\"k\" string=\"true\">v<") != std::string::npos);
    CHECK(tout.find("name=\"x\" string=\"false\">2<") != std::string::npos);
    CHECK(tout.find("name=\"arguments\" string=\"true\">not-json<") != std::string::npos);
    size_t p1 = tout.find("<tool_result>res1</tool_result>");
    size_t p2 = tout.find("<tool_result>res2</tool_result>");
    size_t p3 = tout.find("<tool_result>res3</tool_result>");
    size_t pa = tout.find("after");
    CHECK(p1 != std::string::npos && p2 != std::string::npos && p3 != std::string::npos && pa != std::string::npos);
    CHECK(p1 < p2 && p2 < p3 && p3 < pa);
  }

  // validate_no_image_tokens() on content, reasoning_content, thinking, and content text block
  for (const char* bad_msg : {
           R"([{"role":"user","content":"hi <｜deepseek_image｜>"}])",
           R"([{"role":"assistant","content":"ok","reasoning_content":"see <｜deepseek_image｜>"}])",
           R"([{"role":"assistant","content":"ok","thinking":"see <｜deepseek_image｜>"}])",
           R"([{"role":"user","content":[{"type":"text","text":"bad <｜deepseek_image｜>"}]}])",
       }) {
    json::Value bm;
    CHECK(json::parse(bad_msg, bm));
    err.clear();
    CHECK(!chat::format(bm, json::Value(), json::Value(), chat::Options(), out, &err) && !err.empty());
  }

  // images_out extraction across user image_url and tool_result image blocks
  {
    json::Value imsgs;
    CHECK(json::parse(R"([
      {"role":"user","content":[
        {"type":"text","text":"look"},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}
      ]},
      {"role":"tool","tool_call_id":"c1","content":[
        {"type":"image","id":"img2"},
        {"type":"text","text":"done"}
      ]}
    ])", imsgs));
    std::vector<json::Value> imgs;
    chat::Options co;
    co.thinking_mode = "chat";
    std::string iout;
    CHECK(chat::format(imsgs, json::Value(), json::Value(), co, iout, &err, &imgs));
    CHECK_EQ(imgs.size(), (size_t)2);
    CHECK_EQ(imgs[0]["type"].str(), std::string("image_url"));
    CHECK_EQ(imgs[1]["type"].str(), std::string("image"));
    size_t first_ph = iout.find("<｜deepseek_image｜>");
    size_t second_ph = iout.find("<｜deepseek_image｜>", first_ph == std::string::npos ? 0 : first_ph + 1);
    CHECK(first_ph != std::string::npos && second_ph != std::string::npos);
  }

  // parse_reply(): repeated <think> prefix and malformed DSML fallbacks to plain content
  {
    chat::Reply rp = chat::parse_reply("<think>step 1</think>answer", true);
    CHECK_EQ(rp.reasoning, std::string("step 1"));
    CHECK_EQ(rp.content, std::string("answer"));
    for (const char* bad_dsml : {
             "pre\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>",
             "pre\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke bad=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
             "pre\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"p\" string=\"maybe\">1</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
             "pre\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"p\" string=\"true\">1\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
             "pre\n\n<｜DSML｜ calls>\n<bogus>\n</｜DSML｜ calls>",
         }) {
      chat::Reply mf = chat::parse_reply(bad_dsml, false);
      CHECK_EQ(mf.content, std::string(bad_dsml));
      CHECK_EQ(mf.tool_calls.size(), (size_t)0);
    }
  }

  // format() error paths: non-array messages, bad thinking_mode, unknown role, invalid task
  {
    err.clear();
    CHECK(!chat::format(json::Value::object(), json::Value(), json::Value(), chat::Options(), out, &err) && !err.empty());
    chat::Options bad_tm;
    bad_tm.thinking_mode = "bogus";
    CHECK(!chat::format(msgs, json::Value(), json::Value(), bad_tm, out, &err));
    json::Value bad_role;
    CHECK(json::parse(R"([{"role":"wizard","content":"hi"}])", bad_role));
    CHECK(!chat::format(bad_role, json::Value(), json::Value(), chat::Options(), out, &err));
    json::Value bad_task;
    CHECK(json::parse(R"([{"role":"user","content":"hi","task":"unknown_task"}])", bad_task));
    CHECK(!chat::format(bad_task, json::Value(), json::Value(), chat::Options(), out, &err));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Synthetic tokenizer & GGUF vocab helpers (hermetic: no 200 GB model required)
namespace {

struct TokTempFiles {
  std::vector<std::string> paths;
  ~TokTempFiles() {
    for (const auto& p : paths) unlink(p.c_str());
  }
  std::string make_temp(const std::vector<uint8_t>& bytes) {
    char tmpl[] = "/tmp/macseek_test_tok_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd >= 0) close(fd);
    unlink(tmpl);
    std::string p = std::string(tmpl) + ".gguf";
    paths.push_back(p);
    std::ofstream out(p, std::ios::binary);
    CHECK(out.good());
    out.write((const char*)bytes.data(), (std::streamsize)bytes.size());
    out.flush();
    CHECK(out.good());
    return p;
  }
};

template <class T>
void gg_pod(std::vector<uint8_t>& b, T v) {
  const uint8_t* p = (const uint8_t*)&v;
  b.insert(b.end(), p, p + sizeof(T));
}
void gg_u32(std::vector<uint8_t>& b, uint32_t v) { gg_pod(b, v); }
void gg_i32(std::vector<uint8_t>& b, int32_t v) { gg_pod(b, v); }
void gg_u64(std::vector<uint8_t>& b, uint64_t v) { gg_pod(b, v); }
void gg_str(std::vector<uint8_t>& b, const std::string& s) {
  gg_u64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}

std::string byte_to_gpt2_utf8(int b) {
  static uint32_t map[256];
  static bool init = false;
  if (!init) {
    int extra = 0;
    for (int x = 0; x < 256; x++) {
      bool direct = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
      map[x] = direct ? (uint32_t)x : (uint32_t)(256 + extra++);
    }
    init = true;
  }
  uint32_t cp = map[b & 255];
  std::string s;
  if (cp < 0x80) s += (char)cp;
  else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
  return s;
}

tok::VocabData make_synth_vocab() {
  tok::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "joyai-llm";
  vd.bos = 0;
  vd.eos = 1;
  vd.pad = 1;
  vd.add_bos = true;
  vd.add_eos = false;
  vd.chat_template = "{{ synth_template }}";

  auto add_tok = [&](const std::string& text, tok::TokenType ty) -> int32_t {
    int32_t id = (int32_t)vd.tokens.size();
    vd.tokens.push_back(text);
    vd.types.push_back(ty);
    return id;
  };
  add_tok("<｜begin▁of▁sentence｜>", tok::kTokControl);  // 0
  add_tok("<｜end▁of▁sentence｜>", tok::kTokControl);    // 1
  for (int b = 0; b < 256; b++) add_tok(byte_to_gpt2_utf8(b), tok::kTokNormal);  // 2..257
  add_tok("<｜System｜>", tok::kTokControl);             // 258
  add_tok("<｜User｜>", tok::kTokControl);               // 259
  add_tok("<｜Assistant｜>", tok::kTokControl);          // 260
  add_tok("<think>", tok::kTokUserDefined);             // 261
  add_tok("</think>", tok::kTokUserDefined);            // 262
  add_tok("｜DSML｜", tok::kTokUserDefined);             // 263
  add_tok("<｜deepseek_image｜>", tok::kTokUserDefined); // 264
  add_tok("<unused_tok>", tok::kTokUnused);             // 265
  add_tok("<unk_tok>", tok::kTokUnknown);               // 266

  // Multi-level BPE merges (ASCII + GPT-2 space 'Ġ' = U+0120 = C4 A0)
  const std::string sp = byte_to_gpt2_utf8(' ');
  const std::vector<std::pair<std::string, std::string>> merges = {
      {"a", "b"},       {"b", "a"},       {"ab", "a"},      {"ab", "ab"},
      {"c", "d"},       {"ab", "cd"},     {"abcd", "abcd"}, {"H", "e"},
      {"l", "l"},       {"He", "ll"},     {"Hell", "o"},    {sp, "w"},
      {"o", "r"},       {"l", "d"},       {sp + "w", "or"}, {sp + "wor", "ld"},
  };
  for (const auto& [l, r] : merges) {
    add_tok(l + r, tok::kTokNormal);
    vd.merges.push_back(l + " " + r);
  }
  return vd;
}

std::vector<uint8_t> serialize_vocab_gguf(const tok::VocabData& vd, uint32_t ver = 3, bool include_tokens = true,
                                          bool include_extras = true) {
  uint64_t nkv = 0;
  std::vector<uint8_t> kv;
  auto add_str = [&](const std::string& k, const std::string& v) {
    nkv++; gg_str(kv, k); gg_u32(kv, 8); gg_str(kv, v);
  };
  auto add_u32 = [&](const std::string& k, uint32_t v) {
    nkv++; gg_str(kv, k); gg_u32(kv, 4); gg_u32(kv, v);
  };
  auto add_bool = [&](const std::string& k, bool v) {
    nkv++; gg_str(kv, k); gg_u32(kv, 7); kv.push_back(v ? 1 : 0);
  };
  auto add_arr_str = [&](const std::string& k, const std::vector<std::string>& vs) {
    nkv++; gg_str(kv, k); gg_u32(kv, 9); gg_u32(kv, 8); gg_u64(kv, vs.size());
    for (const auto& s : vs) gg_str(kv, s);
  };
  auto add_arr_i32 = [&](const std::string& k, const std::vector<int32_t>& vs) {
    nkv++; gg_str(kv, k); gg_u32(kv, 9); gg_u32(kv, 5); gg_u64(kv, vs.size());
    for (int32_t x : vs) gg_i32(kv, x);
  };

  add_str("tokenizer.ggml.model", vd.model);
  add_str("tokenizer.ggml.pre", vd.pre);
  add_str("tokenizer.chat_template", vd.chat_template);
  if (include_tokens) add_arr_str("tokenizer.ggml.tokens", vd.tokens);
  add_arr_i32("tokenizer.ggml.token_type", vd.types);
  add_arr_str("tokenizer.ggml.merges", vd.merges);
  add_u32("tokenizer.ggml.bos_token_id", (uint32_t)vd.bos);
  add_u32("tokenizer.ggml.eos_token_id", (uint32_t)vd.eos);
  add_u32("tokenizer.ggml.padding_token_id", (uint32_t)vd.pad);
  add_bool("tokenizer.ggml.add_bos_token", vd.add_bos);
  add_bool("tokenizer.ggml.add_eos_token", vd.add_eos);
  if (include_extras) {
    // Non-tokenizer KVs (floats, small ints, skipped arrays) to exercise read_gguf_vocab skip paths
    nkv++; gg_str(kv, "extra.u8"); gg_u32(kv, 0); kv.push_back(7);
    nkv++; gg_str(kv, "extra.i8"); gg_u32(kv, 1); kv.push_back((uint8_t)(int8_t)-3);
    nkv++; gg_str(kv, "extra.u16"); gg_u32(kv, 2); gg_pod<uint16_t>(kv, 1000);
    nkv++; gg_str(kv, "extra.i16"); gg_u32(kv, 3); gg_pod<int16_t>(kv, -1000);
    nkv++; gg_str(kv, "extra.f32"); gg_u32(kv, 6); gg_pod<float>(kv, 1.25f);
    nkv++; gg_str(kv, "extra.f64"); gg_u32(kv, 12); gg_pod<double>(kv, 2.5);
    add_arr_i32("extra.skip_i32", {1, 2, 3});
    add_arr_str("extra.skip_str", {"a", "b"});
  }

  std::vector<uint8_t> out = {'G', 'G', 'U', 'F'};
  gg_u32(out, ver);
  gg_u64(out, 0);  // tensor count
  gg_u64(out, nkv);
  out.insert(out.end(), kv.begin(), kv.end());
  return out;
}

// Independent reference greedy BPE (lowest rank, leftmost tie) for verifying bpe_large() parity.
std::vector<int32_t> ref_bpe_piece(const tok::VocabData& vd, std::string_view piece) {
  std::unordered_map<std::string, int32_t> t2i;
  for (size_t i = 0; i < vd.tokens.size(); i++) t2i.emplace(vd.tokens[i], (int32_t)i);
  std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges;
  for (size_t r = 0; r < vd.merges.size(); r++) {
    size_t sp = vd.merges[r].find(' ', 1);
    std::string a = vd.merges[r].substr(0, sp), b = vd.merges[r].substr(sp + 1);
    uint64_t k = ((uint64_t)(uint32_t)t2i[a] << 32) | (uint32_t)t2i[b];
    merges.emplace(k, std::make_pair((int32_t)r, t2i[a + b]));
  }
  std::vector<int32_t> ids;
  for (unsigned char c : piece) ids.push_back(t2i[byte_to_gpt2_utf8(c)]);
  while (ids.size() > 1) {
    int32_t best_r = INT32_MAX, best_id = -1;
    size_t best_i = 0;
    for (size_t i = 0; i + 1 < ids.size(); i++) {
      uint64_t k = ((uint64_t)(uint32_t)ids[i] << 32) | (uint32_t)ids[i + 1];
      auto it = merges.find(k);
      if (it != merges.end() && it->second.first < best_r) {
        best_r = it->second.first;
        best_id = it->second.second;
        best_i = i;
      }
    }
    if (best_r == INT32_MAX) break;
    ids[best_i] = best_id;
    ids.erase(ids.begin() + (long)(best_i + 1));
  }
  return ids;
}

void test_read_gguf_vocab_and_init() {
  TokTempFiles tmp;
  const tok::VocabData base = make_synth_vocab();

  // Valid GGUF vocab file -> read_gguf_vocab() + Tokenizer::load_from_gguf()
  std::string valid_path = tmp.make_temp(serialize_vocab_gguf(base));
  tok::VocabData loaded;
  std::string err;
  CHECK(tok::read_gguf_vocab(valid_path, loaded, &err) && err.empty());
  CHECK_EQ(loaded.model, base.model);
  CHECK_EQ(loaded.pre, base.pre);
  CHECK_EQ(loaded.chat_template, base.chat_template);
  CHECK_EQ(loaded.tokens.size(), base.tokens.size());
  CHECK_EQ(loaded.types.size(), base.types.size());
  CHECK_EQ(loaded.merges.size(), base.merges.size());
  CHECK_EQ(loaded.bos, base.bos);
  CHECK_EQ(loaded.eos, base.eos);
  CHECK_EQ(loaded.pad, base.pad);
  CHECK(loaded.add_bos && !loaded.add_eos);

  auto loaded_tk = tok::Tokenizer::load_from_gguf(valid_path, &err);
  CHECK(loaded_tk != nullptr && err.empty());
  if (loaded_tk) {
    CHECK_EQ(loaded_tk->n_vocab(), (int32_t)base.tokens.size());
    CHECK_EQ(loaded_tk->chat_template(), base.chat_template);
    CHECK_EQ(loaded_tk->pre(), base.pre);
    CHECK(loaded_tk->add_bos());
    CHECK_EQ(loaded_tk->decode(loaded_tk->encode("Hello world")), std::string("Hello world"));
  }

  // read_gguf_vocab() error paths
  CHECK(!tok::read_gguf_vocab("/tmp/macseek_definitely_missing_vocab.gguf", loaded, &err) &&
        err.find("cannot open") != std::string::npos);

  // bad magic
  std::string p_magic = tmp.make_temp({'B', 'A', 'D', '!', 3, 0, 0, 0});
  CHECK(!tok::read_gguf_vocab(p_magic, loaded, &err) && err.find("not a GGUF") != std::string::npos);

  // version < 2
  std::string p_ver = tmp.make_temp(serialize_vocab_gguf(base, /*ver=*/1));
  CHECK(!tok::read_gguf_vocab(p_ver, loaded, &err) && err.find("unsupported GGUF version") != std::string::npos);

  // truncated metadata
  auto trunc = serialize_vocab_gguf(base);
  trunc.resize(trunc.size() / 2);
  std::string p_trunc = tmp.make_temp(trunc);
  CHECK(!tok::read_gguf_vocab(p_trunc, loaded, &err) && err.find("truncated") != std::string::npos);

  // nested array (rejected by read_gguf_vocab)
  {
    std::vector<uint8_t> nested = {'G', 'G', 'U', 'F'};
    gg_u32(nested, 3); gg_u64(nested, 0); gg_u64(nested, 1);
    gg_str(nested, "nested.key"); gg_u32(nested, 9); gg_u32(nested, 9); gg_u64(nested, 0);
    std::string p_nested = tmp.make_temp(nested);
    CHECK(!tok::read_gguf_vocab(p_nested, loaded, &err) && err.find("malformed") != std::string::npos);
  }

  // unknown KV type
  {
    std::vector<uint8_t> unk = {'G', 'G', 'U', 'F'};
    gg_u32(unk, 3); gg_u64(unk, 0); gg_u64(unk, 1);
    gg_str(unk, "bad.type"); gg_u32(unk, 99);
    std::string p_unk = tmp.make_temp(unk);
    CHECK(!tok::read_gguf_vocab(p_unk, loaded, &err) && err.find("malformed") != std::string::npos);
  }

  // missing / empty tokenizer.ggml.tokens
  std::string p_notok = tmp.make_temp(serialize_vocab_gguf(base, 3, /*include_tokens=*/false));
  CHECK(!tok::read_gguf_vocab(p_notok, loaded, &err) && err.find("no tokenizer.ggml.tokens") != std::string::npos);

  // Tokenizer::init() validation errors & accepted variants
  {
    tok::Tokenizer t;
    auto vd = base;
    vd.model = "llama";
    CHECK(!t.init(vd, &err) && err.find("unsupported tokenizer model") != std::string::npos);
  }
  {
    tok::Tokenizer t;
    auto vd = base;
    vd.pre = "unknown-pre";
    CHECK(!t.init(vd, &err) && err.find("unsupported pre-tokenizer") != std::string::npos);
  }
  for (const char* valid_pre : {"joyai-llm", "deepseek-v3", "hunyuan-dense"}) {
    tok::Tokenizer t;
    auto vd = base;
    vd.pre = valid_pre;
    CHECK(t.init(vd, &err));
  }
  {
    tok::Tokenizer t;
    auto vd = base;
    vd.tokens[2] = "<replaced_byte_0>";
    CHECK(!t.init(vd, &err) && err.find("lacks byte token") != std::string::npos);
  }
  {
    tok::Tokenizer t;
    auto vd = base;
    vd.merges.push_back("nospace");
    CHECK(!t.init(vd, &err) && err.find("merges reference tokens missing") != std::string::npos);
  }
  {
    tok::Tokenizer t;
    auto vd = base;
    vd.merges.push_back("a missing_tok");
    CHECK(!t.init(vd, &err) && err.find("merges reference tokens missing") != std::string::npos);
  }
  {
    // Mismatched types vector length -> defaults all tokens to kTokNormal
    tok::Tokenizer t;
    auto vd = base;
    vd.types.clear();
    CHECK(t.init(vd, &err));
    CHECK(t.type(0) == tok::kTokNormal);
  }
}

void test_synth_tokenizer_and_bpe_large(const tok::Tokenizer& tk, const tok::VocabData& vd) {
  CHECK_EQ(tk.bos(), 0);
  CHECK_EQ(tk.eos(), 1);
  CHECK(tk.is_eog(1) && !tk.is_eog(0));
  CHECK(tk.encode("").empty());
  CHECK_EQ(tk.encode("x", true, true).front(), 0);

  const int32_t id_user = tk.find_token("<｜User｜>");
  const int32_t id_think = tk.find_token("<think>");
  const int32_t id_unused = tk.find_token("<unused_tok>");
  CHECK(id_user >= 0 && id_think >= 0 && id_unused >= 0);

  // parse_special=false still matches user-defined (<think>), but not control (<｜User｜>)
  auto a = tk.encode("<｜User｜><think>", false);
  CHECK(a.size() > 2 && a.back() == id_think);
  auto b = tk.encode("<｜User｜><think>", true);
  CHECK(b.size() == 2 && b[0] == id_user && b[1] == id_think);

  // pretokenize + piece/type/token_text + invalid UTF-8
  auto p = tk.pretokenize("Hello world!! 12345 你好abc\n\n  x");
  std::vector<std::string> want = {"Hello", " world", "!!", " ", "123", "45", " ", "你好", "abc", "\n\n", " ", " x"};
  CHECK(p == want);
  CHECK(tk.piece(1, true) == "<｜end▁of▁sentence｜>");
  CHECK(tk.piece(1, false).empty());
  CHECK(tk.piece(id_think, false) == "<think>");
  CHECK(tk.piece(id_unused, true).empty());
  CHECK(tk.piece(-1, true).empty() && tk.piece(999999, true).empty());
  CHECK(tk.token_text(-1).empty() && tk.type(-1) == tok::kTokUndefined);
  auto inv = tk.encode(std::string("a\xff\xc3", 3));
  CHECK_EQ(tk.decode(inv), std::string("a\xEF\xBF\xBD\xEF\xBF\xBD"));

  // BPE merge verification + bpe_large() parity for pieces > 96 bytes (and boundary 96 vs 97)
  CHECK_EQ(tk.encode("Hello world").size(), (size_t)2);  // "Hello" + " world" each merged to 1 token
  std::string pat;
  for (int i = 0; i < 20; i++) pat += (i % 3 == 0) ? "abcdabcd" : (i % 3 == 1) ? "ababab" : "cdabac";
  for (size_t len : {(size_t)96, (size_t)97, pat.size()}) {
    std::string piece = pat.substr(0, len);
    CHECK_EQ(tk.pretokenize(piece).size(), (size_t)1);  // stays a single piece so len > 96 hits bpe_large()
    std::vector<int32_t> got = tk.encode(piece, false);
    std::vector<int32_t> ref = ref_bpe_piece(vd, piece);
    CHECK(got == ref);
    CHECK_EQ(tk.decode(got), piece);
  }
}

void test_utf8_and_stream_decoder_edges(const tok::Tokenizer& tk) {
  // Strict UTF-8 checks: overlongs, surrogates, > U+10FFFF, bare continuations, truncated tails
  CHECK_EQ(tok::utf8_complete_prefix("abc"), (size_t)3);
  CHECK_EQ(tok::utf8_complete_prefix("a\xE2\x82"), (size_t)1);       // truncated 3-byte
  CHECK_EQ(tok::utf8_complete_prefix("a\xF0\x9F\x98"), (size_t)1);   // truncated 4-byte
  CHECK_EQ(tok::utf8_sanitize("\xC0\xAF"), std::string("\xEF\xBF\xBD\xEF\xBF\xBD"));             // overlong 2-byte
  CHECK_EQ(tok::utf8_sanitize("\xE0\x80\xAF"), std::string("\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD")); // overlong 3-byte
  CHECK_EQ(tok::utf8_sanitize("\xED\xA0\x80"), std::string("\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD")); // surrogate
  CHECK_EQ(tok::utf8_sanitize("\xF4\x90\x80\x80"), std::string("\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD")); // >U+10FFFF
  CHECK_EQ(tok::utf8_sanitize("\x80" "z"), std::string("\xEF\xBF\xBD" "z"));                     // bare continuation

  // StreamDecoder reset() and special=false
  tok::StreamDecoder sd(tk, /*special=*/false);
  CHECK(sd.push(tk.eos()).empty());
  CHECK(sd.push_bytes("\xF0\x9F").empty() && sd.pending() == 2);
  sd.reset();
  CHECK_EQ(sd.pending(), (size_t)0);
  CHECK(sd.push_bytes("\xF0\x9F\x98\x80") == "😀");
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// tiny HTTP client
struct Resp {
  int status = 0;
  std::string headers, body;
};
static int connect_to(int port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (connect(fd, (sockaddr*)&a, sizeof a) != 0) { close(fd); return -1; }
  return fd;
}
static bool read_resp(int fd, std::string& buf, Resp& r) {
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
static Resp http(int port, const std::string& method, const std::string& path, const std::string& body = "") {
  Resp r;
  int fd = connect_to(port);
  if (fd < 0) return r;
  std::string req = method + " " + path + " HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\n"
                    "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  server::send_all(fd, req.data(), req.size());
  std::string buf;
  read_resp(fd, buf, r);
  close(fd);
  return r;
}
// parse SSE body into json events
static std::vector<json::Value> sse_events(const std::string& body, bool* done) {
  std::vector<json::Value> ev;
  *done = false;
  size_t p = 0;
  while ((p = body.find("data: ", p)) != std::string::npos) {
    size_t e = body.find("\n\n", p);
    std::string d = body.substr(p + 6, e - p - 6);
    if (d == "[DONE]") *done = true;
    else ev.push_back(json::parse_or_null(d));
    p = e;
  }
  return ev;
}

static void test_server(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  int port = srv.port();
  CHECK(port > 0);

  Resp m = http(port, "GET", "/v1/models");
  CHECK_EQ(m.status, 200);
  CHECK(json::parse_or_null(m.body)["data"][0]["id"].str() == "macseek-echo");
  CHECK_EQ(http(port, "GET", "/nope").status, 404);
  CHECK_EQ(http(port, "POST", "/v1/chat/completions", "{bad json").status, 400);
  CHECK_EQ(http(port, "POST", "/v1/chat/completions", R"({"messages":[{"role":"wizard","content":"x"}]})").status, 400);

  const std::string text = "Héllo 世界 😀 echo test";
  json::Value rq = json::Value::object();
  json::Value msgs = json::Value::array();
  json::Value um = json::Value::object();
  um.set("role", json::Value("user"));
  um.set("content", json::Value(text));
  msgs.push_back(um);
  rq.set("messages", msgs);
  rq.set("thinking_mode", json::Value("chat"));

  // non-stream chat
  Resp c = http(port, "POST", "/v1/chat/completions", rq.dump());
  CHECK_EQ(c.status, 200);
  json::Value cj = json::parse_or_null(c.body);
  CHECK(cj["object"].str() == "chat.completion");
  CHECK(cj["choices"][0]["message"]["content"].str() == text);
  CHECK(cj["choices"][0]["finish_reason"].str() == "stop");
  CHECK(cj["usage"]["completion_tokens"].as_int() > 0);

  // thinking mode: echo emits </think> first -> empty reasoning, content = text
  rq.set("thinking_mode", json::Value("thinking"));
  json::Value tj = json::parse_or_null(http(port, "POST", "/v1/chat/completions", rq.dump()).body);
  CHECK(tj["choices"][0]["message"]["content"].str() == text);
  CHECK(tj["choices"][0]["message"]["reasoning_content"].is_string());

  // stream chat
  rq.set("stream", json::Value(true));
  Resp s = http(port, "POST", "/v1/chat/completions", rq.dump());
  CHECK_EQ(s.status, 200);
  CHECK(s.headers.find("text/event-stream") != std::string::npos);
  bool done;
  auto ev = sse_events(s.body, &done);
  CHECK(done);
  std::string content, reasoning, fin;
  int n_content_deltas = 0;
  for (auto& e : ev) {
    const json::Value& d = e["choices"][0]["delta"];
    content += d["content"].as_string();
    n_content_deltas += !d["content"].as_string().empty();
    reasoning += d["reasoning_content"].as_string();
    if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
  }
  CHECK(content == text);
  CHECK(n_content_deltas >= 4);  // streamed incrementally, not in one final chunk
  CHECK(reasoning.empty());
  CHECK(fin == "stop");

  // stop string + max_tokens
  rq.set("stream", json::Value(false));
  rq.set("thinking_mode", json::Value("chat"));
  rq.set("stop", json::Value("世"));
  json::Value st = json::parse_or_null(http(port, "POST", "/v1/chat/completions", rq.dump()).body);
  CHECK(st["choices"][0]["message"]["content"].str() == "Héllo ");
  CHECK(st["choices"][0]["finish_reason"].str() == "stop");
  rq.erase("stop");
  rq.set("max_tokens", json::Value(2));
  json::Value ml = json::parse_or_null(http(port, "POST", "/v1/chat/completions", rq.dump()).body);
  CHECK(ml["choices"][0]["finish_reason"].str() == "length");
  CHECK(ml["usage"]["completion_tokens"].as_int() == 2);
  // stream with stop string: hold-back must never leak a prefix of the stop string
  rq.erase("max_tokens");
  rq.set("stream", json::Value(true));
  rq.set("stop", json::Value("echo"));
  ev = sse_events(http(port, "POST", "/v1/chat/completions", rq.dump()).body, &done);
  content.clear();
  for (auto& e : ev) content += e["choices"][0]["delta"]["content"].as_string();
  CHECK(content == "Héllo 世界 😀 ");

  // /v1/completions (echo backend has no <｜User｜> in a raw prompt -> echoes from the start)
  json::Value cr = json::Value::object();
  cr.set("prompt", json::Value("raw prompt text"));
  json::Value cc = json::parse_or_null(http(port, "POST", "/v1/completions", cr.dump()).body);
  CHECK(cc["object"].str() == "text_completion");
  CHECK(cc["choices"][0]["text"].str() == "raw prompt text");
  cr.set("stream", json::Value(true));
  ev = sse_events(http(port, "POST", "/v1/completions", cr.dump()).body, &done);
  std::string ctext;
  for (auto& e : ev) ctext += e["choices"][0]["text"].as_string();
  CHECK(done && ctext == "raw prompt text");

  // keep-alive: two requests on one connection
  int fd = connect_to(port);
  std::string req = "GET /health HTTP/1.1\r\nHost: x\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n";
  server::send_all(fd, req.data(), req.size());
  std::string buf;
  Resp k1, k2;
  CHECK(read_resp(fd, buf, k1) && k1.status == 200 && k1.body.find("ok") != std::string::npos);
  CHECK(read_resp(fd, buf, k2) && k2.status == 200 && k2.body.find("macseek-echo") != std::string::npos);
  close(fd);

  srv.stop();
}

int main() {
  test_json();
  test_chat_vectors();
  test_chat_misc();

  // Hermetic synthetic tokenizer, GGUF vocab, bpe_large, StreamDecoder, and HTTP echo server tests
  test_read_gguf_vocab_and_init();
  {
    tok::VocabData synth_vd = make_synth_vocab();
    tok::Tokenizer synth_tk;
    std::string serr;
    CHECK(synth_tk.init(synth_vd, &serr) && serr.empty());
    test_synth_tokenizer_and_bpe_large(synth_tk, synth_vd);
    test_stream_decoder(synth_tk);
    test_utf8_and_stream_decoder_edges(synth_tk);
    test_server(synth_tk);
  }

  std::string path = tok::default_gguf_path(), err;
  Timer t;
  auto tk = tok::Tokenizer::load_from_gguf(path, &err);
  if (!tk) {
    fprintf(stderr, "SKIP optional real-model tokenizer oracle/speed tests: %s\n", err.c_str());
  } else {
    fprintf(stderr, "  tokenizer load: %.1f ms\n", t.ms());
    test_tokenizer_basics(*tk);
    test_tokenizer_oracle(*tk);
    test_stream_decoder(*tk);
    test_speed(*tk);
    test_server(*tk);
  }
  fprintf(stderr, "test_tok: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
