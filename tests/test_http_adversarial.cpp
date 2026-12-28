// Adversarial HTTP server tests (model-free, using synthetic tokenizer + EchoBackend + loopback TCP).
// Covers malformed framing, oversized/invalid Content-Length, truncated bodies, Bearer auth rejection,
// scoped CORS, socket timeouts, concurrency limits, and sampling parameter bounds.
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "ref/synth_fixtures.hpp"
#include "server/http.hpp"
#include "tok/json.hpp"

using namespace ms;

static int g_pass = 0, g_fail = 0;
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

static std::string valid_chat_body(const std::string& extra_fields = "") {
  std::string s = R"({"messages":[{"role":"user","content":"hello"}],"thinking_mode":"chat")";
  if (!extra_fields.empty()) s += "," + extra_fields;
  s += "}";
  return s;
}

static void test_framing_and_body_limits(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_body_bytes = 256;
  cfg.read_timeout_ms = 300;
  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  const int port = srv.port();

  // 1. Split headers across small TCP writes succeed for valid request
  {
    int fd = synth::connect_loopback(port, 1000);
    CHECK(fd >= 0);
    std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    CHECK(synth::send_raw_split(fd, req, 5, 2));
    synth::RawHttpResp r;
    CHECK(synth::read_raw_http_response(fd, r, 1000));
    CHECK_EQ(r.status, 200);
    ::close(fd);
  }

  // 2. Malformed request line -> 400
  {
    int fd = synth::connect_loopback(port, 1000);
    CHECK(fd >= 0);
    std::string req = "GARBAGE_NO_SPACES\r\nHost: 127.0.0.1\r\n\r\n";
    CHECK(synth::send_raw_all(fd, req.data(), req.size()));
    synth::RawHttpResp r;
    CHECK(synth::read_raw_http_response(fd, r, 1000));
    CHECK_EQ(r.status, 400);
    ::close(fd);
  }

  // 3. Unsupported HTTP version -> 400
  {
    int fd = synth::connect_loopback(port, 1000);
    CHECK(fd >= 0);
    std::string req = "GET /health HTTP/2.0\r\nHost: 127.0.0.1\r\n\r\n";
    CHECK(synth::send_raw_all(fd, req.data(), req.size()));
    synth::RawHttpResp r;
    CHECK(synth::read_raw_http_response(fd, r, 1000));
    CHECK_EQ(r.status, 400);
    ::close(fd);
  }

  // 4. Malformed header (missing colon) -> 400
  {
    int fd = synth::connect_loopback(port, 1000);
    CHECK(fd >= 0);
    std::string req = "GET /health HTTP/1.1\r\nBadHeaderNoColon\r\n\r\n";
    CHECK(synth::send_raw_all(fd, req.data(), req.size()));
    synth::RawHttpResp r;
    CHECK(synth::read_raw_http_response(fd, r, 1000));
    CHECK_EQ(r.status, 400);
    ::close(fd);
  }

  // 5. Chunked request body -> 400
  {
    int fd = synth::connect_loopback(port, 1000);
    CHECK(fd >= 0);
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
    CHECK(synth::send_raw_all(fd, req.data(), req.size()));
    synth::RawHttpResp r;
    CHECK(synth::read_raw_http_response(fd, r, 1000));
    CHECK_EQ(r.status, 400);
    ::close(fd);
  }

  // 6. Negative / non-numeric / overflowing / conflicting Content-Length -> 400
  for (const char* bad_cl : {"-5", "12abc", "99999999999999999999999999999"}) {
    int fd = synth::connect_loopback(port, 1000);
    CHECK(fd >= 0);
    std::string req = std::string("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: ") +
                      bad_cl + "\r\n\r\n";
    CHECK(synth::send_raw_all(fd, req.data(), req.size()));
    synth::RawHttpResp r;
    CHECK(synth::read_raw_http_response(fd, r, 1000));
    CHECK_EQ(r.status, 400);
    ::close(fd);
  }
  {
    int fd = synth::connect_loopback(port, 1000);
    CHECK(fd >= 0);
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Length: 5\r\nContent-Length: 10\r\n\r\n12345";
    CHECK(synth::send_raw_all(fd, req.data(), req.size()));
    synth::RawHttpResp r;
    CHECK(synth::read_raw_http_response(fd, r, 1000));
    CHECK_EQ(r.status, 400);
    ::close(fd);
  }

  // 7. Oversized Content-Length (> max_body_bytes = 256) -> 413
  {
    int fd = synth::connect_loopback(port, 1000);
    CHECK(fd >= 0);
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1024\r\n\r\n";
    CHECK(synth::send_raw_all(fd, req.data(), req.size()));
    synth::RawHttpResp r;
    CHECK(synth::read_raw_http_response(fd, r, 1000));
    CHECK_EQ(r.status, 413);
    ::close(fd);
  }

  // 8. Truncated body (client half-closes write side after sending partial body) -> 400
  {
    int fd = synth::connect_loopback(port, 1000);
    CHECK(fd >= 0);
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 100\r\n\r\n{\"a\":1";
    CHECK(synth::send_raw_all(fd, req.data(), req.size()));
    ::shutdown(fd, SHUT_WR);
    synth::RawHttpResp r;
    CHECK(synth::read_raw_http_response(fd, r, 1000));
    CHECK_EQ(r.status, 400);
    ::close(fd);
  }

  // 9. Slowloris / stalled header timeout -> 408 Request Timeout within ~300ms
  {
    int fd = synth::connect_loopback(port, 1500);
    CHECK(fd >= 0);
    std::string partial = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    CHECK(synth::send_raw_all(fd, partial.data(), partial.size()));
    synth::RawHttpResp r;
    CHECK(synth::read_raw_http_response(fd, r, 1500));
    CHECK_EQ(r.status, 408);
    ::close(fd);
  }

  // 10. Server remains healthy after all malformed/timed-out requests
  auto ok = synth::http_request(port, "GET", "/health");
  CHECK_EQ(ok.status, 200);

  srv.stop();
}

static void test_auth_and_scoped_cors(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.api_key = "secret-test-key-42";
  cfg.cors_origin = "http://localhost:3000";
  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  const int port = srv.port();

  // /health remains accessible without auth
  auto h = synth::http_request(port, "GET", "/health");
  CHECK_EQ(h.status, 200);

  // Missing Authorization header -> 401
  auto no_auth = synth::http_request(port, "GET", "/v1/models");
  CHECK_EQ(no_auth.status, 401);

  // Wrong Bearer token -> 401
  auto bad_auth = synth::http_request(port, "POST", "/v1/chat/completions", valid_chat_body(),
                                      {{"Authorization", "Bearer wrong-key"}});
  CHECK_EQ(bad_auth.status, 401);

  // Valid Bearer token -> 200
  auto ok_auth = synth::http_request(port, "POST", "/v1/chat/completions", valid_chat_body(),
                                     {{"Authorization", "Bearer secret-test-key-42"}});
  CHECK_EQ(ok_auth.status, 200);

  // Scoped CORS: matching Origin receives exact configured origin (never "*")
  auto cors_ok = synth::http_request(port, "OPTIONS", "/v1/chat/completions", "",
                                     {{"Origin", "http://localhost:3000"}});
  CHECK_EQ(cors_ok.status, 204);
  CHECK_EQ(cors_ok.header("access-control-allow-origin"), std::string("http://localhost:3000"));
  CHECK(cors_ok.header("access-control-allow-origin") != "*");

  // Scoped CORS: non-matching Origin must NOT receive Access-Control-Allow-Origin
  auto cors_bad = synth::http_request(port, "GET", "/v1/models", "",
                                      {{"Authorization", "Bearer secret-test-key-42"},
                                       {"Origin", "https://evil.example"}});
  CHECK_EQ(cors_bad.status, 200);
  CHECK(cors_bad.header("access-control-allow-origin").empty());

  srv.stop();
}

static void test_concurrency_limit(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_connections = 2;
  cfg.read_timeout_ms = 400;
  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  const int port = srv.port();

  // Hold 2 connections open by sending partial request lines
  int fd1 = synth::connect_loopback(port, 1000);
  int fd2 = synth::connect_loopback(port, 1000);
  CHECK(fd1 >= 0 && fd2 >= 0);
  const char* part = "GET /health";
  CHECK(synth::send_raw_all(fd1, part, strlen(part)));
  CHECK(synth::send_raw_all(fd2, part, strlen(part)));
  std::this_thread::sleep_for(std::chrono::milliseconds(40));

  // 3rd concurrent connection must be rejected with 503 Service Unavailable
  auto over = synth::http_request(port, "GET", "/health", "", {}, 1000);
  CHECK_EQ(over.status, 503);

  ::close(fd1);
  ::close(fd2);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));

  // Once slots free up, requests succeed again
  auto recovered = synth::http_request(port, "GET", "/health", "", {}, 1000);
  CHECK_EQ(recovered.status, 200);

  srv.stop();
}

static void test_sampling_param_bounds(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  const int port = srv.port();

  const char* invalid_extras[] = {
      R"("temperature":-0.1)",
      R"("temperature":NaN)",
      R"("temperature":Infinity)",
      R"("top_p":0.0)",
      R"("top_p":1.5)",
      R"("top_k":-1)",
      R"("min_p":-0.01)",
      R"("min_p":1.1)",
      R"("max_tokens":-5)",
      R"("presence_penalty":3.0)",
      R"("frequency_penalty":-3.0)",
      R"("repetition_penalty":0.0)",
      R"("repeat_last_n":-1)",
      R"("logit_bias":{"5":NaN})",
  };
  for (const char* ex : invalid_extras) {
    auto r = synth::http_request(port, "POST", "/v1/chat/completions", valid_chat_body(ex));
    CHECK_EQ(r.status, 400);
  }

  // Valid boundary values succeed
  auto valid = synth::http_request(
      port, "POST", "/v1/chat/completions",
      valid_chat_body(R"("temperature":0.0,"top_p":1.0,"top_k":0,"min_p":0.0,"presence_penalty":-2.0,"frequency_penalty":2.0,"repetition_penalty":1.0,"repeat_last_n":0,"max_tokens":16)"));
  CHECK_EQ(valid.status, 200);

  srv.stop();
}

int main() {
  std::string err;
  auto tk = synth::make_synth_tokenizer(true, &err);
  CHECK(tk && err.empty());
  if (tk) {
    test_framing_and_body_limits(*tk);
    test_auth_and_scoped_cors(*tk);
    test_concurrency_limit(*tk);
    test_sampling_param_bounds(*tk);
  }
  fprintf(stderr, "test_http_adversarial: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
