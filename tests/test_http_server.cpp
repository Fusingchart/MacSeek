// Unit tests for ms::server::Server:
//   - Bounded worker pool & max_connections cap (HTTP 503 with Connection: close)
//   - Monotonic poll deadlines for stalled headers (HTTP 408), stalled bodies (HTTP 408),
//     and idle keep-alive sockets (silent close)
//   - Short SSE write deadline cancelling stalled readers and releasing gen_mu_
//   - Clean teardown (Server::stop() and ~Server()) unblocking active sockets and joining all threads
//   - Async-signal-safe wait() wakeup on SIGINT / SIGTERM
//   - Latency / throughput check on healthy streaming and non-streaming requests
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "server/http.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(c)                                                                       \
  do {                                                                                 \
    if (c) {                                                                           \
      g_pass++;                                                                        \
    } else {                                                                           \
      g_fail++;                                                                        \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                     \
    }                                                                                  \
  } while (0)

#define CHECK_EQ(a, b)                                                                             \
  do {                                                                                             \
    auto _a = (a);                                                                                 \
    auto _b = (b);                                                                                 \
    if (_a == _b) {                                                                                \
      g_pass++;                                                                                    \
    } else {                                                                                       \
      g_fail++;                                                                                    \
      fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b);                       \
    }                                                                                              \
  } while (0)

namespace {

using SteadyClock = std::chrono::steady_clock;

double elapsed_ms(SteadyClock::time_point t0) {
  return std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
}

// Build a minimal in-memory GPT-2 byte-level Tokenizer (no external GGUF file required).
std::unique_ptr<tok::Tokenizer> make_test_tokenizer() {
  tok::VocabData v;
  v.model = "gpt2";
  v.pre = "deepseek-v3";

  // 0: BOS, 1: EOS, 2..257: single-byte tokens, 258..261: DeepSeek control/special tokens
  v.tokens.push_back("<｜begin▁of▁sentence｜>");
  v.types.push_back(tok::kTokControl);
  v.tokens.push_back("<｜end▁of▁sentence｜>");
  v.types.push_back(tok::kTokControl);

  // GPT-2 byte-to-unicode mapping so every byte 0..255 is representable.
  for (int x = 0, n = 0; x < 256; x++) {
    bool direct = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
    uint32_t cp = direct ? (uint32_t)x : (uint32_t)(256 + n++);
    std::string s;
    if (cp < 0x80) {
      s.push_back((char)cp);
    } else {
      s.push_back((char)(0xC0 | (cp >> 6)));
      s.push_back((char)(0x80 | (cp & 63)));
    }
    v.tokens.push_back(std::move(s));
    v.types.push_back(tok::kTokNormal);
  }

  v.tokens.push_back("<｜User｜>");
  v.types.push_back(tok::kTokControl);
  v.tokens.push_back("<｜Assistant｜>");
  v.types.push_back(tok::kTokControl);
  v.tokens.push_back("<think>");
  v.types.push_back(tok::kTokUserDefined);
  v.tokens.push_back("</think>");
  v.types.push_back(tok::kTokUserDefined);

  v.bos = 0;
  v.eos = 1;

  auto tk = std::make_unique<tok::Tokenizer>();
  std::string err;
  if (!tk->init(std::move(v), &err)) {
    fprintf(stderr, "make_test_tokenizer failed: %s\n", err.c_str());
    return nullptr;
  }
  return tk;
}

struct Resp {
  int status = 0;
  std::string headers;
  std::string body;
};

int connect_to(int port, int rcvbuf = 0) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  if (rcvbuf > 0) {
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof rcvbuf);
  }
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

bool read_resp_timeout(int fd, std::string& buf, Resp& r, int timeout_ms = 5000) {
  auto deadline = SteadyClock::now() + std::chrono::milliseconds(timeout_ms);
  auto fill = [&]() {
    while (true) {
      auto now = SteadyClock::now();
      if (now >= deadline) return false;
      int rem = (int)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      if (rem <= 0) rem = 1;
      struct pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLIN;
      int rc = ::poll(&pfd, 1, rem);
      if (rc <= 0) {
        if (rc < 0 && errno == EINTR) continue;
        return false;
      }
      char tmp[8192];
      ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
      if (k <= 0) return false;
      buf.append(tmp, (size_t)k);
      return true;
    }
  };

  size_t he;
  while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
    if (!fill()) return false;
  }
  r.headers = buf.substr(0, he);
  r.status = r.headers.size() >= 12 ? atoi(r.headers.c_str() + 9) : 0;
  buf.erase(0, he + 4);
  std::string lh = r.headers;
  for (char& c : lh) c = (char)tolower((unsigned char)c);
  if (lh.find("transfer-encoding: chunked") != std::string::npos) {
    r.body.clear();
    while (true) {
      size_t le;
      while ((le = buf.find("\r\n")) == std::string::npos) {
        if (!fill()) return false;
      }
      size_t n = strtoul(buf.c_str(), nullptr, 16);
      while (buf.size() < le + 2 + n + 2) {
        if (!fill()) return false;
      }
      r.body += buf.substr(le + 2, n);
      buf.erase(0, le + 2 + n + 2);
      if (n == 0) return true;
    }
  }
  size_t cl = 0;
  size_t p = lh.find("content-length:");
  if (p != std::string::npos) cl = strtoul(lh.c_str() + p + 15, nullptr, 10);
  while (buf.size() < cl) {
    if (!fill()) return false;
  }
  r.body = buf.substr(0, cl);
  buf.erase(0, cl);
  return true;
}

Resp http_req(int port, const std::string& method, const std::string& path, const std::string& body = "",
              int timeout_ms = 5000) {
  Resp r;
  int fd = connect_to(port);
  if (fd < 0) return r;
  std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                    "Content-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body;
  if (server::send_all(fd, req.data(), req.size(), timeout_ms)) {
    std::string buf;
    read_resp_timeout(fd, buf, r, timeout_ms);
  }
  ::close(fd);
  return r;
}

// Backend that emits a large stream of tokens until cancelled or max_tokens reached.
class FloodBackend : public server::Backend {
 public:
  explicit FloodBackend(const tok::Tokenizer& tk) : tk_(tk), tok_a_(tk.find_token("A")) {}
  std::string model_id() const override { return "flood-test"; }
  server::Finish generate(const std::vector<int32_t>&, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    in_generate_.fetch_add(1, std::memory_order_relaxed);
    int limit = p.max_tokens > 0 ? p.max_tokens : 200000;
    for (int i = 0; i < limit; i++) {
      if (!emit(tok_a_)) {
        cancelled_count_.fetch_add(1, std::memory_order_relaxed);
        in_generate_.fetch_sub(1, std::memory_order_relaxed);
        return server::Finish::Cancelled;
      }
    }
    emit(tk_.eos());
    in_generate_.fetch_sub(1, std::memory_order_relaxed);
    return server::Finish::Stop;
  }

  std::atomic<int> cancelled_count_{0};
  std::atomic<int> in_generate_{0};

 private:
  const tok::Tokenizer& tk_;
  int32_t tok_a_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------
// Test 1: Connection cap returns HTTP 503 with Connection: close
// ---------------------------------------------------------------------------------------------------------------
void test_connection_cap_503(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_connections = 3;
  cfg.worker_threads = 2;
  cfg.header_timeout_ms = 5000;
  cfg.body_timeout_ms = 5000;
  cfg.keep_alive_timeout_ms = 5000;
  cfg.write_timeout_ms = 2000;

  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  int port = srv.port();

  // Hold 3 connections open (fills 2 workers + 1 queued slot = max_connections 3).
  std::vector<int> held;
  for (int i = 0; i < 3; i++) {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    held.push_back(fd);
  }
  // Give accept_loop a brief moment to accept all 3 sockets into active_fds_.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Burst of excess connections must receive HTTP 503 and Connection: close.
  int got_503 = 0;
  for (int i = 0; i < 8; i++) {
    Resp r = http_req(port, "GET", "/health", "", 2000);
    if (r.status == 503) {
      got_503++;
      CHECK(r.headers.find("Connection: close") != std::string::npos);
    }
  }
  CHECK_EQ(got_503, 8);

  // Release held sockets; server must immediately accept healthy requests again.
  for (int fd : held) ::close(fd);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  Resp ok = http_req(port, "GET", "/health", "", 2000);
  CHECK_EQ(ok.status, 200);

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 2: Stalled header (408), stalled body (408), and idle keep-alive (silent close)
// ---------------------------------------------------------------------------------------------------------------
void test_read_deadlines(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_connections = 8;
  cfg.worker_threads = 4;
  cfg.header_timeout_ms = 150;
  cfg.body_timeout_ms = 150;
  cfg.keep_alive_timeout_ms = 150;
  cfg.write_timeout_ms = 1000;

  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  // 2a. Stalled partial header -> HTTP 408 within header_timeout_ms.
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    auto t0 = SteadyClock::now();
    const std::string partial = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    CHECK(server::send_all(fd, partial.data(), partial.size(), 1000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    double ms = elapsed_ms(t0);
    CHECK_EQ(r.status, 408);
    CHECK(r.headers.find("Connection: close") != std::string::npos);
    CHECK(ms >= 100.0 && ms < 1000.0);
    ::close(fd);
  }

  // 2b. Stalled request body -> HTTP 408 within body_timeout_ms.
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    auto t0 = SteadyClock::now();
    const std::string partial =
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 100\r\n\r\n{\"prompt\":";
    CHECK(server::send_all(fd, partial.data(), partial.size(), 1000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    double ms = elapsed_ms(t0);
    CHECK_EQ(r.status, 408);
    CHECK(r.headers.find("Connection: close") != std::string::npos);
    CHECK(ms >= 100.0 && ms < 1000.0);
    ::close(fd);
  }

  // 2c. Idle keep-alive socket -> closes silently (EOF, no 408) within keep_alive_timeout_ms.
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    const std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    CHECK(server::send_all(fd, req.data(), req.size(), 1000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    CHECK_EQ(r.status, 200);

    auto t0 = SteadyClock::now();
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    int rc = ::poll(&pfd, 1, 2000);
    double ms = elapsed_ms(t0);
    CHECK(rc > 0);
    char tmp[256];
    ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
    CHECK_EQ(k, (ssize_t)0);  // clean EOF, no 408 body sent
    CHECK(ms >= 100.0 && ms < 1000.0);
    ::close(fd);
  }

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 3: Slow SSE reader cancels stream & releases gen_mu_ for both chat and completions
// ---------------------------------------------------------------------------------------------------------------
void test_slow_sse_cancellation(const tok::Tokenizer& tk) {
  FloodBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_connections = 8;
  cfg.worker_threads = 4;
  cfg.header_timeout_ms = 2000;
  cfg.body_timeout_ms = 2000;
  cfg.keep_alive_timeout_ms = 2000;
  cfg.write_timeout_ms = 2000;
  cfg.sse_write_timeout_ms = 150;

  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  auto run_slow_case = [&](const std::string& path, const std::string& slow_body, const std::string& fast_body) {
    int prev_cancelled = be.cancelled_count_.load();

    // Slow reader: tiny receive buffer and never calls recv().
    int slow_fd = connect_to(port, 4096);
    CHECK(slow_fd >= 0);
    std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(slow_body.size()) + "\r\n\r\n" + slow_body;
    CHECK(server::send_all(slow_fd, req.data(), req.size(), 1000));

    // Wait briefly so the slow request enters be_.generate() and fills TCP buffers.
    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    // Second healthy request must succeed once gen_mu_ is released by the SSE write timeout.
    auto t0 = SteadyClock::now();
    Resp r2 = http_req(port, "POST", path, fast_body, 3000);
    double ms = elapsed_ms(t0);
    CHECK_EQ(r2.status, 200);
    CHECK(ms < 1500.0);
    CHECK(be.cancelled_count_.load() > prev_cancelled);

    ::close(slow_fd);
  };

  run_slow_case(
      "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"thinking_mode":"chat","max_tokens":50000})",
      R"({"messages":[{"role":"user","content":"hi"}],"stream":false,"thinking_mode":"chat","max_tokens":4})");

  run_slow_case(
      "/v1/completions",
      R"({"prompt":"hi","stream":true,"max_tokens":50000})",
      R"({"prompt":"hi","stream":false,"max_tokens":4})");

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 4: Server::stop() and ~Server() unblock active connections & join all workers promptly
// ---------------------------------------------------------------------------------------------------------------
void test_clean_teardown(const tok::Tokenizer& tk) {
  auto run_teardown = [&](bool explicit_stop) {
    server::EchoBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_connections = 8;
    cfg.worker_threads = 4;
    cfg.header_timeout_ms = 30000;
    cfg.body_timeout_ms = 30000;
    cfg.keep_alive_timeout_ms = 30000;
    cfg.write_timeout_ms = 30000;

    std::vector<int> fds;
    double stop_ms = 0.0;
    {
      server::Server srv(tk, be, cfg);
      CHECK(srv.start());
      int port = srv.port();

      // Open 6 connections (4 active in workers + 2 queued in pending_fds_), some idle in keep-alive.
      for (int i = 0; i < 6; i++) {
        int fd = connect_to(port);
        CHECK(fd >= 0);
        if (i < 2) {
          std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
          CHECK(server::send_all(fd, req.data(), req.size(), 1000));
          std::string buf;
          Resp r;
          CHECK(read_resp_timeout(fd, buf, r, 2000));
          CHECK_EQ(r.status, 200);
        }
        fds.push_back(fd);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));

      auto t0 = SteadyClock::now();
      if (explicit_stop) {
        srv.stop();
        stop_ms = elapsed_ms(t0);
      } else {
        // Let ~Server() run at scope exit.
        struct ScopeTimer {
          SteadyClock::time_point t0;
          double* out;
          ~ScopeTimer() { *out = elapsed_ms(t0); }
        } st{t0, &stop_ms};
      }
    }
    // Must complete promptly (well under the old 5-second abandonment loop).
    CHECK(stop_ms < 1000.0);
    for (int fd : fds) ::close(fd);
  };

  run_teardown(true);
  run_teardown(false);
}

// ---------------------------------------------------------------------------------------------------------------
// Test 5: Async-signal-safe wait() wakeup on SIGINT and SIGTERM
// ---------------------------------------------------------------------------------------------------------------
volatile sig_atomic_t g_test_sig = 0;
int g_test_sig_fd = -1;

void test_sig_handler(int sig) {
  g_test_sig = sig ? sig : 1;
  int fd = g_test_sig_fd;
  if (fd >= 0) {
    char b = 1;
    ssize_t ignored = ::write(fd, &b, 1);
    (void)ignored;
  }
}

void test_signal_shutdown(const tok::Tokenizer& tk) {
  for (int sig : {SIGINT, SIGTERM}) {
    server::EchoBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_connections = 4;
    cfg.worker_threads = 2;

    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int idle_fd = connect_to(srv.port());
    CHECK(idle_fd >= 0);

    int sig_pipe[2] = {-1, -1};
    CHECK(::pipe(sig_pipe) == 0);
    fcntl(sig_pipe[0], F_SETFL, O_NONBLOCK);
    fcntl(sig_pipe[1], F_SETFL, O_NONBLOCK);
    g_test_sig = 0;
    g_test_sig_fd = sig_pipe[1];

    struct sigaction sa{};
    sa.sa_handler = test_sig_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    struct sigaction old_sa{};
    sigaction(sig, &sa, &old_sa);

    std::thread sender([sig] {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      ::kill(::getpid(), sig);
    });

    auto t0 = SteadyClock::now();
    srv.wait(&g_test_sig, sig_pipe[0]);
    srv.stop();
    double ms = elapsed_ms(t0);

    sender.join();
    sigaction(sig, &old_sa, nullptr);
    g_test_sig_fd = -1;
    ::close(sig_pipe[0]);
    ::close(sig_pipe[1]);
    ::close(idle_fd);

    CHECK_EQ((int)g_test_sig, sig);
    CHECK(ms < 1000.0);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 6: Healthy streaming and non-streaming throughput / latency sanity check
// ---------------------------------------------------------------------------------------------------------------
void test_healthy_latency(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  int fd = connect_to(port);
  CHECK(fd >= 0);
  std::string buf;

  const int N = 100;
  const std::string body_nonstream =
      R"({"messages":[{"role":"user","content":"hello world benchmark test"}],"stream":false,"thinking_mode":"chat"})";
  const std::string req_nonstream =
      "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
      std::to_string(body_nonstream.size()) + "\r\n\r\n" + body_nonstream;

  auto t0 = SteadyClock::now();
  for (int i = 0; i < N; i++) {
    CHECK(server::send_all(fd, req_nonstream.data(), req_nonstream.size(), 2000));
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    CHECK_EQ(r.status, 200);
  }
  double nonstream_ms = elapsed_ms(t0);

  const std::string body_stream =
      R"({"messages":[{"role":"user","content":"hello world benchmark test"}],"stream":true,"thinking_mode":"chat"})";
  const std::string req_stream =
      "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
      std::to_string(body_stream.size()) + "\r\n\r\n" + body_stream;

  auto t1 = SteadyClock::now();
  for (int i = 0; i < N; i++) {
    CHECK(server::send_all(fd, req_stream.data(), req_stream.size(), 2000));
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    CHECK_EQ(r.status, 200);
    CHECK(r.body.find("[DONE]") != std::string::npos);
  }
  double stream_ms = elapsed_ms(t1);
  ::close(fd);

  fprintf(stderr, "  healthy keep-alive latency: non-stream=%.3f ms/req, stream=%.3f ms/req (%d reqs each)\n",
          nonstream_ms / N, stream_ms / N, N);
  CHECK(nonstream_ms / N < 50.0);
  CHECK(stream_ms / N < 50.0);

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 7: >16 concurrent / idle keep-alive connections do not starve new requests
// ---------------------------------------------------------------------------------------------------------------
void test_keep_alive_no_starvation(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;  // default max_connections == 64, worker_threads == 64, keep_alive_timeout_ms == 30000
  cfg.port = 0;

  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  int port = srv.port();

  // Open 24 (>16) keep-alive connections, send one request on each, and leave them idle.
  constexpr int kIdleConns = 24;
  std::vector<int> idle_fds;
  idle_fds.reserve(kIdleConns);
  const std::string health_req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
  for (int i = 0; i < kIdleConns; i++) {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    CHECK(server::send_all(fd, health_req.data(), health_req.size(), 2000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    CHECK_EQ(r.status, 200);
    idle_fds.push_back(fd);
  }

  // New requests must complete promptly without waiting on the 30s keep-alive timeout.
  auto t0 = SteadyClock::now();
  for (int i = 0; i < 8; i++) {
    Resp r = http_req(port, "GET", "/health", "", 2000);
    CHECK_EQ(r.status, 200);
  }
  Resp chat = http_req(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"ping"}],"stream":false,"thinking_mode":"chat"})",
      2000);
  CHECK_EQ(chat.status, 200);
  double ms = elapsed_ms(t0);
  CHECK(ms < 1500.0);

  for (int fd : idle_fds) ::close(fd);
  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 8: HTTP security hardening (Host, Origin, Content-Type, security headers, sanitized UI errors)
// ---------------------------------------------------------------------------------------------------------------
Resp send_raw_http(int port, const std::string& raw, int timeout_ms = 5000) {
  Resp r;
  int fd = connect_to(port);
  if (fd < 0) return r;
  if (server::send_all(fd, raw.data(), raw.size(), timeout_ms)) {
    std::string buf;
    read_resp_timeout(fd, buf, r, timeout_ms);
  }
  ::close(fd);
  return r;
}

std::string lower_hdrs(const std::string& s) {
  std::string out = s;
  for (char& c : out) c = (char)tolower((unsigned char)c);
  return out;
}

class CountingBackend : public server::EchoBackend {
 public:
  explicit CountingBackend(const tok::Tokenizer& tk) : EchoBackend(tk) {}
  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    generate_calls.fetch_add(1, std::memory_order_relaxed);
    return EchoBackend::generate(prompt, p, emit);
  }
  std::atomic<int> generate_calls{0};
};

void test_http_security_hardening(const tok::Tokenizer& tk) {
  const std::string ui_path = "/tmp/macseek_sec_ui_" + std::to_string((long)getpid()) + ".html";
  const std::string ui_html = "<!doctype html><html><body>MacSeek UI</body></html>";
  {
    std::ofstream out(ui_path, std::ios::binary | std::ios::trunc);
    out << ui_html;
  }

  CountingBackend be(tk);
  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.ui_path = ui_path;
  cfg.max_ui_bytes = 512;
  cfg.cors_origins = {"https://allowed.example"};
  cfg.allowed_hosts = {"proxy.internal"};

  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  const int port = srv.port();
  CHECK(port > 0);

  // 1. Host header validation (DNS rebinding protection + duplicate/missing Host)
  {
    Resp evil = send_raw_http(port, "GET /health HTTP/1.1\r\nHost: evil.example:8080\r\nConnection: close\r\n\r\n");
    CHECK_EQ(evil.status, 403);

    Resp wrong_port = send_raw_http(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:1\r\nConnection: close\r\n\r\n");
    CHECK_EQ(wrong_port.status, 403);

    Resp dup = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    CHECK_EQ(dup.status, 400);

    Resp missing_11 = send_raw_http(port, "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n");
    CHECK_EQ(missing_11.status, 400);

    Resp ok_ip = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n");
    CHECK_EQ(ok_ip.status, 200);

    Resp ok_lh = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: localhost:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n");
    CHECK_EQ(ok_lh.status, 200);

    Resp ok_v6 = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: [::1]:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n");
    CHECK_EQ(ok_v6.status, 200);

    Resp ok_allowed = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: proxy.internal:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n");
    CHECK_EQ(ok_allowed.status, 200);
  }

  // 2. Content-Type validation on /v1/tokenize, /v1/chat/completions, /v1/completions
  {
    const std::pair<std::string, std::string> endpoints[] = {
        {"/v1/tokenize", R"({"content":"hello"})"},
        {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"thinking_mode":"chat","stream":false})"},
        {"/v1/completions", R"({"prompt":"hi","stream":false})"},
    };
    for (const auto& [path, body] : endpoints) {
      int calls_before = be.generate_calls.load();
      // text/plain -> 415
      std::string req_plain = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                              "\r\nContent-Type: text/plain\r\nConnection: close\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
      Resp r_plain = send_raw_http(port, req_plain);
      CHECK_EQ(r_plain.status, 415);
      CHECK_EQ(be.generate_calls.load(), calls_before);

      // missing Content-Type -> 415
      std::string req_missing = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                                "\r\nConnection: close\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body;
      Resp r_missing = send_raw_http(port, req_missing);
      CHECK_EQ(r_missing.status, 415);
      CHECK_EQ(be.generate_calls.load(), calls_before);

      // application/json; charset=utf-8 -> 200
      std::string req_ok = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                           "\r\nContent-Type: application/json; charset=utf-8\r\nConnection: close\r\nContent-Length: " +
                           std::to_string(body.size()) + "\r\n\r\n" + body;
      Resp r_ok = send_raw_http(port, req_ok);
      CHECK_EQ(r_ok.status, 200);
    }
  }

  // 3. Origin validation on JSON POST routes (never invokes Backend::generate() on rejection)
  {
    const std::string chat_body = R"({"messages":[{"role":"user","content":"hi"}],"thinking_mode":"chat","stream":false})";
    auto post_with_origin = [&](const std::string& path, const std::string& body, const std::string& origin_hdr) {
      std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                        "\r\nContent-Type: application/json\r\n";
      if (!origin_hdr.empty()) req += "Origin: " + origin_hdr + "\r\n";
      req += "Connection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
      return send_raw_http(port, req);
    };

    int calls_before = be.generate_calls.load();
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "https://evil.example").status, 403);
    CHECK_EQ(post_with_origin("/v1/completions", R"({"prompt":"hi","stream":false})", "https://evil.example").status, 403);
    CHECK_EQ(post_with_origin("/v1/tokenize", R"({"content":"hi"})", "https://evil.example").status, 403);
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "null").status, 403);
    CHECK_EQ(be.generate_calls.load(), calls_before);

    // Same-origin and allowlisted origins succeed
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "http://127.0.0.1:" + std::to_string(port)).status, 200);
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "http://localhost:" + std::to_string(port)).status, 200);
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "https://allowed.example").status, 200);
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "").status, 200);
  }

  // 4. Security headers on HTML, JSON, SSE, and OPTIONS
  {
    auto check_baseline = [&](const std::string& hdrs) {
      std::string lh = lower_hdrs(hdrs);
      CHECK(lh.find("x-content-type-options: nosniff\r\n") != std::string::npos);
      CHECK(lh.find("x-frame-options: deny\r\n") != std::string::npos);
      CHECK(lh.find("referrer-policy: no-referrer\r\n") != std::string::npos);
      CHECK(lh.find("content-security-policy:") != std::string::npos);
    };

    // HTML (GET /)
    Resp r_html = http_req(port, "GET", "/");
    CHECK_EQ(r_html.status, 200);
    check_baseline(r_html.headers);
    {
      std::string lh = lower_hdrs(r_html.headers);
      CHECK(lh.find("cache-control: no-store\r\n") != std::string::npos);
      CHECK(lh.find("script-src 'self' 'unsafe-inline'") != std::string::npos);
      CHECK(lh.find("img-src 'self' data: blob:") != std::string::npos);
      CHECK(lh.find("frame-ancestors 'none'") != std::string::npos);
    }

    // JSON (GET /health)
    Resp r_json = http_req(port, "GET", "/health");
    CHECK_EQ(r_json.status, 200);
    check_baseline(r_json.headers);
    {
      std::string lh = lower_hdrs(r_json.headers);
      CHECK(lh.find("cache-control: no-store\r\n") != std::string::npos);
      CHECK(lh.find("content-security-policy: default-src 'none'; frame-ancestors 'none'\r\n") != std::string::npos);
    }

    // SSE (POST /v1/chat/completions stream=true)
    Resp r_sse = http_req(
        port, "POST", "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"thinking_mode":"chat","stream":true})");
    CHECK_EQ(r_sse.status, 200);
    check_baseline(r_sse.headers);
    {
      std::string lh = lower_hdrs(r_sse.headers);
      CHECK(lh.find("cache-control: no-cache, no-store\r\n") != std::string::npos);
      CHECK(lh.find("content-security-policy: default-src 'none'; frame-ancestors 'none'\r\n") != std::string::npos);
    }

    // OPTIONS
    Resp r_opt = http_req(port, "OPTIONS", "/v1/chat/completions");
    CHECK_EQ(r_opt.status, 204);
    check_baseline(r_opt.headers);
    {
      std::string lh = lower_hdrs(r_opt.headers);
      CHECK(lh.find("cache-control: no-store\r\n") != std::string::npos);
      CHECK(lh.find("content-security-policy: default-src 'none'; frame-ancestors 'none'\r\n") != std::string::npos);
    }
  }

  // 5. Sanitized UI error responses never leak ui_path or strerror(errno)
  {
    auto check_no_leak = [&](const Resp& r, int expected_status, const std::string& expected_msg) {
      CHECK_EQ(r.status, expected_status);
      CHECK(r.body.find(ui_path) == std::string::npos);
      CHECK(r.body.find(strerror(ENOENT)) == std::string::npos);
      CHECK(r.body.find(strerror(EACCES)) == std::string::npos);
      CHECK(r.body.find(expected_msg) != std::string::npos);
    };

    // Oversized
    {
      std::ofstream out(ui_path, std::ios::binary | std::ios::trunc);
      out << std::string(1024, 'X');
    }
    check_no_leak(http_req(port, "GET", "/"), 413, "UI file exceeds maximum size");

    // Unreadable (chmod 000)
    {
      std::ofstream out(ui_path, std::ios::binary | std::ios::trunc);
      out << "<html>ok</html>";
    }
    if (::chmod(ui_path.c_str(), 0000) == 0 && ::geteuid() != 0) {
      check_no_leak(http_req(port, "GET", "/"), 500, "failed to load UI file");
      ::chmod(ui_path.c_str(), 0600);
    }

    // Missing
    ::unlink(ui_path.c_str());
    check_no_leak(http_req(port, "GET", "/"), 404, "UI file not available");

    // Directory at ui_path
    CHECK(::mkdir(ui_path.c_str(), 0700) == 0);
    check_no_leak(http_req(port, "GET", "/index.html"), 500, "failed to load UI file");
    ::rmdir(ui_path.c_str());
  }

  srv.stop();
}

}  // namespace

int main() {
  auto tk = make_test_tokenizer();
  if (!tk) return 1;

  test_connection_cap_503(*tk);
  test_read_deadlines(*tk);
  test_slow_sse_cancellation(*tk);
  test_clean_teardown(*tk);
  test_signal_shutdown(*tk);
  test_healthy_latency(*tk);
  test_keep_alive_no_starvation(*tk);
  test_http_security_hardening(*tk);

  fprintf(stderr, "test_http_server: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
