#include "server/http.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <deque>
#include <limits>
#include <string_view>

#include "model/ds41.hpp"
#include "tok/chat.hpp"
#include "tok/json.hpp"

namespace ms::server {

using json::Value;

// ---------------------------------------------------------------------------------------------------------------
// Echo backend
// ---------------------------------------------------------------------------------------------------------------

Finish EchoBackend::generate(const std::vector<int32_t>& prompt, const GenParams& p,
                             const std::function<bool(int32_t)>& emit) {
  const int32_t user = t_.find_token("<｜User｜>");
  const int32_t think = t_.find_token("<think>");
  const int32_t think_end = t_.find_token("</think>");
  std::vector<int32_t> out;
  if (!prompt.empty() && prompt.back() == think && think_end >= 0) out.push_back(think_end);
  size_t s = 0;
  for (size_t i = prompt.size(); i-- > 0;)
    if (prompt[i] == user) { s = i + 1; break; }
  for (size_t i = s; i < prompt.size() && !t_.is_control(prompt[i]); i++) out.push_back(prompt[i]);
  out.push_back(t_.eos());
  int n = 0;
  for (int32_t id : out) {
    if (p.max_tokens >= 0 && n >= p.max_tokens) return Finish::Length;
    if (!emit(id)) return Finish::Cancelled;
    n++;
    if (t_.is_eog(id)) return Finish::Stop;
  }
  return Finish::Stop;
}

// ---------------------------------------------------------------------------------------------------------------
// HTTP plumbing
// ---------------------------------------------------------------------------------------------------------------

bool send_all(int fd, const void* p, size_t n) {
  const char* c = (const char*)p;
#if defined(MSG_NOSIGNAL) && !defined(SO_NOSIGPIPE)
  constexpr int kSendFlags = MSG_NOSIGNAL;
#else
  constexpr int kSendFlags = 0;
#endif
  while (n) {
    ssize_t k = ::send(fd, c, n, kSendFlags);
    if (k <= 0) {
      if (k < 0 && errno == EINTR) continue;
      return false;
    }
    c += k;
    n -= (size_t)k;
  }
  return true;
}
static bool send_str(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

static std::string lower(std::string s) {
  for (char& c : s) c = (char)tolower((unsigned char)c);
  return s;
}
static bool is_tchar(unsigned char c) {
  if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) return true;
  switch (c) {
    case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
    case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
      return true;
    default:
      return false;
  }
}

static bool is_token(std::string_view s) {
  if (s.empty()) return false;
  for (unsigned char c : s) {
    if (!is_tchar(c)) return false;
  }
  return true;
}

static bool has_cr_lf_nul(std::string_view s) {
  for (char c : s) {
    if (c == '\r' || c == '\n' || c == '\0') return true;
  }
  return false;
}

static std::string_view trim_ows(std::string_view s) {
  size_t a = 0;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\t')) a++;
  size_t b = s.size();
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) b--;
  return s.substr(a, b - a);
}

static bool parse_content_length(std::string_view s, size_t& out) {
  if (s.empty()) return false;
  constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
  size_t val = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    size_t d = (size_t)(c - '0');
    if (val > (kMaxSize - d) / 10) return false;
    val = val * 10 + d;
  }
  out = val;
  return true;
}

bool read_request(int fd, std::string& buf, HttpRequest& rq, size_t max_body, std::string* err,
                  int* http_status, size_t max_header_bytes, size_t max_header_count,
                  size_t max_request_line_bytes) {
  if (http_status) *http_status = 0;
  auto fail = [&](int code, const char* msg) {
    if (http_status) *http_status = code;
    if (err) *err = msg;
    return false;
  };
  auto fill = [&]() {
    char tmp[65536];
    ssize_t k;
    do { k = ::recv(fd, tmp, sizeof tmp, 0); } while (k < 0 && errno == EINTR);
    if (k <= 0) return false;
    buf.append(tmp, (size_t)k);
    return true;
  };
  size_t hdr_end;
  while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
    if (buf.size() > max_header_bytes && buf.size() - max_header_bytes > 3) {
      return fail(431, "request header fields too large");
    }
    if (!fill()) {
      if (buf.empty()) return fail(0, "");
      return fail(400, "connection closed in headers");
    }
  }
  if (hdr_end > max_header_bytes) {
    return fail(431, "request header fields too large");
  }
  std::string_view head(buf.data(), hdr_end);
  size_t le = head.find("\r\n");
  std::string_view line = (le == std::string_view::npos) ? head : head.substr(0, le);
  if (line.size() > max_request_line_bytes) {
    return fail(431, "request line too long");
  }
  if (has_cr_lf_nul(line)) {
    return fail(400, "invalid character in request line");
  }
  rq = HttpRequest();
  size_t sp1 = line.find(' ');
  size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos ||
      line.find(' ', sp2 + 1) != std::string_view::npos) {
    return fail(400, "bad request line");
  }
  std::string_view method = line.substr(0, sp1);
  std::string_view target = line.substr(sp1 + 1, sp2 - sp1 - 1);
  std::string_view version = line.substr(sp2 + 1);
  if (!is_token(method)) {
    return fail(400, "invalid HTTP method");
  }
  if (target.empty()) {
    return fail(400, "empty request target");
  }
  for (unsigned char c : target) {
    if (c <= 0x20 || c == 0x7f) return fail(400, "invalid request target");
  }
  if (version != "HTTP/1.1" && version != "HTTP/1.0") {
    return fail(400, "unsupported HTTP version");
  }
  rq.method.assign(method);
  rq.version.assign(version);
  size_t qm = target.find('?');
  rq.path.assign(qm == std::string_view::npos ? target : target.substr(0, qm));
  if (qm != std::string_view::npos) rq.query.assign(target.substr(qm + 1));

  size_t pos = (le == std::string_view::npos) ? head.size() : le + 2;
  size_t header_count = 0;
  int cl_count = 0;
  int te_count = 0;
  std::string cl_val;
  while (pos < head.size()) {
    size_t e = head.find("\r\n", pos);
    if (e == std::string_view::npos) e = head.size();
    std::string_view h = head.substr(pos, e - pos);
    pos = (e == head.size()) ? head.size() : e + 2;
    if (++header_count > max_header_count) {
      return fail(431, "too many request headers");
    }
    if (has_cr_lf_nul(h)) {
      return fail(400, "invalid character in header");
    }
    size_t c = h.find(':');
    if (c == std::string_view::npos) {
      return fail(400, "malformed header line");
    }
    std::string_view raw_name = h.substr(0, c);
    if (!is_token(raw_name)) {
      return fail(400, "invalid header name");
    }
    std::string name = lower(std::string(raw_name));
    std::string val(trim_ows(h.substr(c + 1)));
    if (name == "content-length") {
      cl_count++;
      cl_val = val;
    } else if (name == "transfer-encoding") {
      te_count++;
    }
    rq.headers[std::move(name)] = std::move(val);
  }
  if (cl_count > 1) {
    return fail(400, "duplicate Content-Length header");
  }
  if (te_count > 1) {
    return fail(400, "duplicate Transfer-Encoding header");
  }
  if (cl_count > 0 && te_count > 0) {
    return fail(400, "both Content-Length and Transfer-Encoding present");
  }
  if (te_count > 0) {
    return fail(501, "Transfer-Encoding not supported");
  }
  size_t clen = 0;
  if (cl_count == 1) {
    if (!parse_content_length(cl_val, clen)) {
      return fail(400, "invalid Content-Length");
    }
    if (clen > max_body) {
      return fail(413, "body too large");
    }
  }
  size_t body_start = hdr_end + 4;
  if (clen > std::numeric_limits<size_t>::max() - body_start) {
    return fail(413, "body too large");
  }
  size_t total_len = body_start + clen;
  while (buf.size() < total_len) {
    if (!fill()) return fail(400, "connection closed in body");
  }
  rq.body = buf.substr(body_start, clen);
  buf.erase(0, total_len);
  return true;
}

static const char* status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    default: return "Error";
  }
}

static bool send_response(int fd, int code, const std::string& body, bool keep_alive,
                          const char* ctype = "application/json") {
  std::string h = "HTTP/1.1 " + std::to_string(code) + " " + status_text(code) + "\r\n";
  h += std::string("Content-Type: ") + ctype + "\r\n";
  h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  h += "Access-Control-Allow-Origin: *\r\n";
  h += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
  h += "\r\n";
  return send_str(fd, h) && send_str(fd, body);
}

static std::string error_json(const std::string& msg, const char* type = "invalid_request_error",
                              const std::string& code = "") {
  Value e = Value::object(), inner = Value::object();
  inner.set("message", Value(msg));
  inner.set("type", Value(type));
  if (!code.empty()) inner.set("code", Value(code));
  e.set("error", std::move(inner));
  return e.dump();
}

static std::string format_gen_error(const GenError& ge, int& status) {
  status = (ge.http_status >= 400 && ge.http_status < 600) ? ge.http_status : 500;
  const char* type = !ge.type.empty()
                         ? ge.type.c_str()
                         : (status >= 400 && status < 500 ? "invalid_request_error" : "server_error");
  const std::string msg = !ge.message.empty() ? ge.message : "generation failed";
  return error_json(msg, type, ge.code);
}

// Asynchronous bounded SSE writer over HTTP/1.1 chunked transfer encoding.
// Producers enqueue formatted chunked frames in O(1) without blocking on ::send(); a per-request writer thread
// drains frames via send_all(). Queue overflow or socket write error/timeout sets `failed_` immediately so the
// generation loop can cancel and release `gen_mu_`. ~SseWriter() always joins the writer thread before `fd` closes.
class SseWriter {
 public:
  SseWriter(int fd, size_t max_queued_chunks, size_t max_queued_bytes)
      : fd_(fd), max_chunks_(max_queued_chunks), max_bytes_(max_queued_bytes) {}
  SseWriter(const SseWriter&) = delete;
  SseWriter& operator=(const SseWriter&) = delete;
  ~SseWriter() {
    if (writer_thr_.joinable()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        abort_ = true;
        q_.clear();
        queued_bytes_ = 0;
      }
      cv_.notify_one();
      writer_thr_.join();
    }
  }

  bool ok() const { return !failed_.load(std::memory_order_acquire); }
  bool begin(bool keep_alive) {
    std::string h =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\nTransfer-Encoding: chunked\r\n";
    h += keep_alive ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n";
    if (!send_str(fd_, h)) {
      failed_.store(true, std::memory_order_release);
      return false;
    }
    writer_thr_ = std::thread([this] { writer_loop(); });
    return true;
  }

  bool chunk(const std::string& data) {
    if (!ok()) return false;
    char len[32];
    int n = snprintf(len, sizeof len, "%zx\r\n", data.size());
    std::string frame;
    frame.reserve((size_t)n + data.size() + 2);
    frame.append(len, (size_t)n);
    frame.append(data);
    frame.append("\r\n", 2);
    return enqueue(std::move(frame));
  }

  bool event(const std::string& json) { return chunk("data: " + json + "\n\n"); }

  bool end() {
    if (ok()) {
      if (chunk("data: [DONE]\n\n")) enqueue("0\r\n\r\n");
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      eof_ = true;
    }
    cv_.notify_one();
    if (writer_thr_.joinable()) writer_thr_.join();
    return ok();
  }

 private:
  bool enqueue(std::string frame) {
    if (!ok()) return false;
    bool overflow = false;
    {
      std::unique_lock<std::mutex> lk(mu_);
      auto has_space = [&] {
        if (failed_.load(std::memory_order_relaxed) || eof_ || abort_) return true;
        bool chunks_ok = (max_chunks_ == 0 || q_.size() < max_chunks_);
        bool bytes_ok = (max_bytes_ == 0 || q_.empty() || queued_bytes_ + frame.size() <= max_bytes_);
        return chunks_ok && bytes_ok;
      };
      if (!has_space()) {
        cv_.wait_for(lk, std::chrono::milliseconds(kBackpressureMs), has_space);
      }
      if (failed_.load(std::memory_order_relaxed) || eof_ || abort_) return false;
      if ((max_chunks_ > 0 && q_.size() >= max_chunks_) ||
          (max_bytes_ > 0 && !q_.empty() && queued_bytes_ + frame.size() > max_bytes_)) {
        overflow = true;
        failed_.store(true, std::memory_order_release);
        abort_ = true;
        q_.clear();
        queued_bytes_ = 0;
      } else {
        queued_bytes_ += frame.size();
        q_.push_back(std::move(frame));
      }
    }
    cv_.notify_all();
    return !overflow;
  }

  void writer_loop() {
    while (true) {
      std::string batch;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return abort_ || !q_.empty() || eof_; });
        if (abort_) return;
        if (q_.empty()) {
          if (eof_) return;
          continue;
        }
        batch = std::move(q_.front());
        q_.pop_front();
        queued_bytes_ -= batch.size();
        constexpr size_t kMaxBatchBytes = 64u << 10;
        while (!q_.empty() && batch.size() + q_.front().size() <= kMaxBatchBytes) {
          batch += q_.front();
          queued_bytes_ -= q_.front().size();
          q_.pop_front();
        }
      }
      cv_.notify_all();
      if (!send_all(fd_, batch.data(), batch.size())) {
        failed_.store(true, std::memory_order_release);
        {
          std::lock_guard<std::mutex> lk(mu_);
          abort_ = true;
          q_.clear();
          queued_bytes_ = 0;
        }
        cv_.notify_all();
        return;
      }
    }
  }

  static constexpr int kBackpressureMs = 200;
  int fd_;
  size_t max_chunks_;
  size_t max_bytes_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::string> q_;
  size_t queued_bytes_ = 0;
  bool eof_ = false;
  bool abort_ = false;
  std::atomic<bool> failed_{false};
  std::thread writer_thr_;
};

// ---------------------------------------------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------------------------------------------

Server::Server(const tok::Tokenizer& t, Backend& b, ServerConfig cfg) : tok_(t), be_(b), cfg_(std::move(cfg)) {
  if (cfg_.model_name.empty()) cfg_.model_name = be_.model_id();
}
Server::~Server() { stop(); }

bool Server::start(std::string* err) {
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) { if (err) *err = "socket() failed"; return false; }
  int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)cfg_.port);
  if (inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) addr.sin_addr.s_addr = htonl(INADDR_ANY);
  if (::bind(listen_fd_, (sockaddr*)&addr, sizeof addr) != 0) {
    if (err) *err = "bind() failed on " + cfg_.host + ":" + std::to_string(cfg_.port) + ": " + strerror(errno);
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  if (::listen(listen_fd_, 64) != 0) {
    if (err) *err = "listen() failed";
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  socklen_t len = sizeof addr;
  getsockname(listen_fd_, (sockaddr*)&addr, &len);
  port_ = ntohs(addr.sin_port);
  stopping_ = false;
  accept_thr_ = std::thread([this] { accept_loop(); });
  return true;
}

void Server::stop() {
  std::lock_guard<std::mutex> lk(stop_mu_);
  if (listen_fd_ < 0 && !accept_thr_.joinable()) return;
  stopping_ = true;
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
  }
  if (accept_thr_.joinable()) accept_thr_.join();
  listen_fd_ = -1;
  for (int i = 0; i < 500 && active_.load() > 0; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

void Server::wait() {
  while (!stopping_) std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

void Server::accept_loop() {
  while (!stopping_) {
    int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd < 0) {
      if (stopping_) break;
      if (errno == EINTR || errno == ECONNABORTED) continue;
      break;
    }
    int one = 1;
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    if (cfg_.send_timeout_ms > 0) {
      timeval tv{};
      tv.tv_sec = cfg_.send_timeout_ms / 1000;
      tv.tv_usec = (cfg_.send_timeout_ms % 1000) * 1000;
      setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    }
    active_++;
    std::thread([this, fd] {
      serve_conn(fd);
      ::close(fd);
      active_--;
    }).detach();
  }
}

void Server::serve_conn(int fd) {
  std::string buf;
  while (!stopping_) {
    HttpRequest rq;
    std::string err;
    int status = 0;
    if (!read_request(fd, buf, rq, cfg_.max_body_bytes, &err, &status,
                      cfg_.max_header_bytes, cfg_.max_header_count, cfg_.max_request_line_bytes)) {
      if (!err.empty()) send_response(fd, status ? status : 400, error_json(err), false);
      return;
    }
    std::string conn = lower(rq.header("connection"));
    bool keep_alive = rq.version == "HTTP/1.1" ? conn != "close" : conn == "keep-alive";
    if (!handle(fd, rq, keep_alive) || !keep_alive) return;
  }
}

bool Server::handle(int fd, const HttpRequest& rq, bool keep_alive) {
  if (rq.method == "OPTIONS") {
    std::string h =
        "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, "
        "OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: 0\r\n\r\n";
    return send_str(fd, h);
  }
  if (rq.path == "/health" || rq.path == "/v1/health") return send_response(fd, 200, "{\"status\": \"ok\"}", keep_alive);
  if (rq.method == "GET" && (rq.path == "/" || rq.path == "/index.html")) {
    std::string html;
    if (!cfg_.ui_path.empty()) {
      FILE* f = fopen(cfg_.ui_path.c_str(), "rb");
      if (f) { char b[65536]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) html.append(b, k); fclose(f); }
    }
    if (html.empty()) return send_response(fd, 404, error_json("no UI file (serve --ui PATH)"), keep_alive);
    std::string h = "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: " +
                    std::to_string(html.size()) + (keep_alive ? "\r\nConnection: keep-alive" : "\r\nConnection: close") + "\r\n\r\n";
    return send_str(fd, h) && send_str(fd, html);
  }
  if (rq.path == "/v1/stats" || rq.path == "/stats") return send_response(fd, 200, be_.status_json(), keep_alive);
  if (rq.path == "/props" || rq.path == "/v1/props") {
    const BackendCapabilities cap = be_.capabilities();
    Value r = Value::object();
    r.set("model", Value(cfg_.model_name));
    r.set("n_ctx", Value((long long)be_.max_context()));
    r.set("default_max_tokens", Value((long long)cfg_.default_max_tokens));
    r.set("max_body_bytes", Value((long long)cfg_.max_body_bytes));
    Value sp = Value::array();
    for (const char* k : {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty",
                          "repeat_last_n", "seed", "max_tokens", "max_completion_tokens", "stop", "logit_bias", "ignore_eos",
                          "stream", "stream_options.include_usage", "reasoning_effort", "thinking", "chat_template_kwargs",
                          "tools", "tool_choice", "response_format"})
      sp.push_back(Value(k));
    r.set("supported_params", std::move(sp));
    Value mod = Value::object();
    mod.set("vision", Value(cap.vision_loaded));
    r.set("modalities", std::move(mod));
    r.set("vision_loaded", Value(cap.vision_loaded));
    if (cap.vision_loaded) {
      Value vl = Value::object();
      vl.set("max_images_per_request", Value((long long)cap.max_images_per_request));
      vl.set("max_image_edge", Value((long long)cap.max_image_edge));
      vl.set("max_image_pixels", Value((long long)cap.max_image_pixels));
      vl.set("max_request_pixels", Value((long long)cap.max_request_pixels));
      vl.set("max_image_bytes", Value((long long)cap.max_image_bytes));
      r.set("vision_limits", std::move(vl));
    }
    Value spec = Value::object();
    spec.set("enabled", Value(cap.spec_k >= 2));
    spec.set("spec_k", Value((long long)cap.spec_k));
    r.set("speculation", std::move(spec));
    return send_response(fd, 200, r.dump(), keep_alive);
  }
  if (rq.path == "/v1/models" || rq.path == "/models") {
    if (rq.method != "GET") return send_response(fd, 405, error_json("use GET"), keep_alive);
    Value m = Value::object();
    m.set("id", Value(cfg_.model_name));
    m.set("object", Value("model"));
    m.set("created", Value((long long)time(nullptr)));
    m.set("owned_by", Value("macseek"));
    Value data = Value::array();
    data.push_back(std::move(m));
    Value r = Value::object();
    r.set("object", Value("list"));
    r.set("data", std::move(data));
    return send_response(fd, 200, r.dump(), keep_alive);
  }
  if (rq.path == "/v1/chat/completions" || rq.path == "/chat/completions") {
    if (rq.method != "POST") return send_response(fd, 405, error_json("use POST"), keep_alive);
    return handle_chat(fd, rq, keep_alive);
  }
  if (rq.path == "/v1/completions" || rq.path == "/completions") {
    if (rq.method != "POST") return send_response(fd, 405, error_json("use POST"), keep_alive);
    return handle_completion(fd, rq, keep_alive);
  }
  return send_response(fd, 404, error_json("not found: " + rq.path), keep_alive);
}

namespace {

constexpr size_t kMaxLogitBiasEntries = 256;
constexpr size_t kMaxStopStrings = 16;
constexpr size_t kMaxStopBytes = 256;

bool parse_params(const Value& body, int default_max, int32_t n_vocab, GenParams& p, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };
  p = GenParams{};
  p.max_tokens = default_max;

  const Value* mt = body.find("max_tokens");
  if (mt && !mt->is_null()) {
    if (!mt->try_as_int<int>(p.max_tokens, 1))
      return fail("max_tokens must be an integer >= 1");
  }
  const Value* mct = body.find("max_completion_tokens");
  if (mct && !mct->is_null()) {
    if (!mct->try_as_int<int>(p.max_tokens, 1))
      return fail("max_completion_tokens must be an integer >= 1");
  }

  auto parse_double_range = [&](const char* key, double& dst, double lo, double hi, bool lo_inclusive) -> bool {
    const Value* v = body.find(key);
    if (!v || v->is_null()) return true;
    if (!v->is_number()) return fail(std::string(key) + " must be a finite number");
    const double d = v->as_double();
    if (!std::isfinite(d) || (lo_inclusive ? d < lo : d <= lo) || d > hi)
      return fail(std::string(key) + " out of valid range");
    dst = d;
    return true;
  };

  if (!parse_double_range("temperature", p.temperature, 0.0, 2.0, true)) return false;
  if (!parse_double_range("top_p", p.top_p, 0.0, 1.0, false)) return false;

  if (const Value* v = body.find("top_k"); v && !v->is_null()) {
    if (!v->try_as_int<int>(p.top_k, 0)) return fail("top_k must be a non-negative integer");
  }

  if (!parse_double_range("min_p", p.min_p, 0.0, 1.0, true)) return false;
  if (!parse_double_range("presence_penalty", p.presence_penalty, -2.0, 2.0, true)) return false;
  if (!parse_double_range("frequency_penalty", p.frequency_penalty, -2.0, 2.0, true)) return false;

  const Value* rp = body.find("repetition_penalty");
  if (!rp || rp->is_null()) rp = body.find("repeat_penalty");
  if (rp && !rp->is_null()) {
    if (!rp->is_number()) return fail("repetition_penalty must be a positive finite number");
    const double d = rp->as_double();
    if (!std::isfinite(d) || d <= 0.0) return fail("repetition_penalty must be > 0");
    p.repetition_penalty = d;
  }

  if (const Value* v = body.find("repeat_last_n"); v && !v->is_null()) {
    if (!v->try_as_int<int>(p.repeat_last_n, -1)) return fail("repeat_last_n must be an integer >= -1");
  }

  if (const Value* v = body.find("seed"); v && !v->is_null()) {
    long long s = 0;
    uint64_t u = 0;
    if (v->try_as_int<long long>(s)) {
      p.seed = static_cast<uint64_t>(s);
      p.has_seed = true;
    } else if (v->try_as_int<uint64_t>(u)) {
      p.seed = u;
      p.has_seed = true;
    } else {
      return fail("seed must be a finite integer");
    }
  }

  if (const Value* v = body.find("ignore_eos"); v && !v->is_null()) {
    if (!v->is_bool()) return fail("ignore_eos must be a boolean");
    p.ignore_eos = v->as_bool();
  }

  if (const Value* lb = body.find("logit_bias"); lb && !lb->is_null()) {
    if (!lb->is_object()) return fail("logit_bias must be an object");
    if (lb->size() > kMaxLogitBiasEntries)
      return fail("logit_bias has too many entries (max " + std::to_string(kMaxLogitBiasEntries) + ")");
    p.logit_bias.reserve(lb->size());
    for (const auto& kv : lb->obj()) {
      int32_t tid = 0;
      const char* beg = kv.first.data();
      const char* end = beg + kv.first.size();
      auto res = std::from_chars(beg, end, tid);
      if (res.ec != std::errc() || res.ptr != end || tid < 0 || tid >= n_vocab)
        return fail("logit_bias key '" + kv.first + "' must be a token id in [0, " + std::to_string(n_vocab) + ")");
      if (!kv.second.is_number()) return fail("logit_bias value must be a finite number");
      const double bias = kv.second.as_double();
      if (!std::isfinite(bias) || bias < -100.0 || bias > 100.0)
        return fail("logit_bias value must be in [-100.0, 100.0]");
      p.logit_bias.push_back({tid, static_cast<float>(bias)});
    }
  }
  return true;
}

bool parse_stop(const Value& body, std::vector<std::string>& stop, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };
  stop.clear();
  const Value* s = body.find("stop");
  if (!s || s->is_null()) return true;
  if (s->is_string()) {
    if (s->str().size() > kMaxStopBytes)
      return fail("stop string exceeds max length of " + std::to_string(kMaxStopBytes) + " bytes");
    if (!s->str().empty()) stop.push_back(s->str());
    return true;
  }
  if (s->is_array()) {
    if (s->size() > kMaxStopStrings)
      return fail("too many stop strings (max " + std::to_string(kMaxStopStrings) + ")");
    for (const Value& v : s->arr()) {
      if (!v.is_string()) return fail("stop array elements must be strings");
      if (v.str().size() > kMaxStopBytes)
        return fail("stop string exceeds max length of " + std::to_string(kMaxStopBytes) + " bytes");
      if (!v.str().empty()) stop.push_back(v.str());
    }
    return true;
  }
  return fail("stop must be a string or an array of strings");
}

Value timings_json(const GenStats& g) {
  Value t = Value::object();
  t.set("prompt_n", Value((long long)g.prompt_n));
  t.set("cache_n", Value((long long)g.cached_n));
  t.set("prompt_ms", Value(g.prompt_ms));
  const int pn = g.prompt_n - g.cached_n;
  t.set("prompt_per_second", Value(g.prompt_ms > 0 ? pn / (g.prompt_ms / 1e3) : 0.0));
  t.set("predicted_n", Value((long long)g.predicted_n));
  t.set("predicted_ms", Value(g.predicted_ms));
  t.set("predicted_per_second", Value(g.predicted_ms > 0 ? g.predicted_n / (g.predicted_ms / 1e3) : 0.0));
  return t;
}

const char* finish_str(Finish f, bool tool_calls) {
  if (tool_calls) return "tool_calls";
  switch (f) {
    case Finish::Length: return "length";
    case Finish::Error: return "error";
    default: return "stop";
  }
}

// Incremental text assembly with stop strings and a hold-back window so streamed text never contains (a prefix
// of) a stop string. `markers` are additional strings that end plain streaming (e.g. tool-call start).
struct TextStream {
  const tok::Tokenizer& t;
  tok::StreamDecoder dec;
  std::vector<std::string> stop;
  std::string text;     // full decoded text so far (truncated at a stop string)
  size_t emitted = 0;   // bytes of `text` already released
  bool stopped = false; // a stop string matched
  size_t hold = 0;
  TextStream(const tok::Tokenizer& tk, std::vector<std::string> st) : t(tk), dec(tk, true), stop(std::move(st)) {
    for (auto& s : stop) hold = std::max(hold, s.size());
  }
  // returns false when a stop string matched
  bool push(int32_t id) {
    text += dec.push(id);
    return check();
  }
  bool check() {
    size_t from = emitted > hold ? emitted - hold : 0;
    size_t best = std::string::npos;
    for (auto& s : stop) {
      size_t p = text.find(s, from);
      if (p < best) best = p;
    }
    if (best != std::string::npos) {
      text.resize(best);
      stopped = true;
      return false;
    }
    return true;
  }
  void finish() {
    if (!stopped) {
      text += dec.flush();
      check();
    }
  }
  // releasable prefix length: everything except a tail that could still become a stop string
  size_t safe_end(bool final) const {
    if (final || stopped) return text.size();
    size_t h = 0;
    for (auto& s : stop) h = std::max(h, partial_suffix(text, emitted, s));
    return utf8_floor(text, text.size() - h, emitted);
  }
  // longest k < pat.size() such that text[from..] ends with pat[0..k)
  static size_t partial_suffix(const std::string& text, size_t from, const std::string& pat) {
    size_t avail = text.size() - std::min(from, text.size());
    for (size_t k = std::min(pat.size() - 1, avail); k > 0; k--)
      if (text.compare(text.size() - k, k, pat, 0, k) == 0) return k;
    return 0;
  }
  static size_t utf8_floor(const std::string& text, size_t e, size_t lo) {
    while (e > lo && e < text.size() && ((unsigned char)text[e] & 0xC0) == 0x80) e--;
    return std::max(e, lo);
  }
};

}  // namespace

size_t Server::prompt_byte_limit() const {
  const int max_ctx = be_.max_context();
  if (max_ctx > 0) return std::min(cfg_.max_body_bytes, (size_t)max_ctx * 32);
  return cfg_.max_prompt_bytes;
}

bool Server::handle_chat(int fd, const HttpRequest& rq, bool keep_alive) {
  Value body;
  std::string err;
  if (!json::parse(rq.body, body, &err) || !body.is_object())
    return send_response(fd, 400, error_json("invalid JSON body: " + err), keep_alive);
  chat::Options opt;
  std::string prompt;
  std::vector<Value> image_blocks;
  if (!chat::format_request(body, prompt, &err, &opt, &image_blocks))
    return send_response(fd, 400, error_json(err), keep_alive);
  const size_t max_prompt = prompt_byte_limit();
  if (prompt.size() > max_prompt) {
    return send_response(fd, 413,
                         error_json("prompt too large (" + std::to_string(prompt.size()) +
                                    " bytes > max " + std::to_string(max_prompt) + ")"),
                         keep_alive);
  }
  const bool thinking = opt.thinking_mode == "thinking";
  GenParams gp;
  if (!parse_params(body, cfg_.default_max_tokens, tok_.n_vocab(), gp, &err))
    return send_response(fd, 400, error_json(err), keep_alive);
  std::vector<std::string> stops;
  if (!parse_stop(body, stops, &err))
    return send_response(fd, 400, error_json(err), keep_alive);
  std::vector<int32_t> raw_ids = tok_.encode(prompt, true, false);
  std::vector<int32_t> ids;
  if (!image_blocks.empty()) {
    int status = 400;
    if (!be_.prepare_images(image_blocks, raw_ids, ids, gp.images, &err, &status)) {
      const int code = (status >= 400 && status < 500) ? status : 400;
      return send_response(fd, code, error_json(err), keep_alive);
    }
  } else {
    ids = std::move(raw_ids);
  }
  if (ids.empty())
    return send_response(fd, 400, error_json("prompt must not be empty"), keep_alive);
  const int max_ctx = be_.max_context();
  if (max_ctx > 0 && ids.size() >= (size_t)max_ctx)
    return send_response(fd, 400,
                         error_json("prompt of " + std::to_string(ids.size()) + " tokens exceeds maximum context length (" +
                                    std::to_string(max_ctx) + ")",
                                    "invalid_request_error", "context_length_exceeded"),
                         keep_alive);
  const bool stream = body["stream"].as_bool(false);
  const bool include_usage = body["stream_options"]["include_usage"].as_bool(false);

  const uint64_t req_id = ++req_counter_;
  const std::string id = "chatcmpl-" + std::to_string(req_id);
  const long long created = (long long)time(nullptr);
  const int32_t think_end_id = tok_.find_token(chat::kThinkEnd);
  const std::string tc_marker = std::string("\n\n<") + chat::kDsml + " calls>";

  TextStream ts(tok_, std::move(stops));
  // Streaming state: phase 0 = reasoning (thinking mode, until </think>), 1 = content, 2 = tool-call block.
  int phase = thinking ? 0 : 1;
  size_t content_start = 0;  // byte offset in ts.text where content begins
  int n_gen = 0;
  SseWriter sse(fd, cfg_.sse_max_queued_chunks, cfg_.sse_max_queued_bytes);
  auto chunk_json = [&](const Value& delta, const Value& finish) {
    Value ch = Value::object();
    ch.set("id", Value(id));
    ch.set("object", Value("chat.completion.chunk"));
    ch.set("created", Value(created));
    ch.set("model", Value(cfg_.model_name));
    Value choice = Value::object();
    choice.set("index", Value(0));
    choice.set("delta", delta);
    choice.set("finish_reason", finish);
    Value choices = Value::array();
    choices.push_back(std::move(choice));
    ch.set("choices", std::move(choices));
    return ch.dump();
  };
  auto send_delta = [&](const char* key, const std::string& s) {
    if (s.empty()) return true;
    Value d = Value::object();
    d.set(key, Value(s));
    return sse.event(chunk_json(d, Value()));
  };
  // release newly safe text as reasoning/content deltas
  auto pump = [&](bool final) {
    size_t end = ts.safe_end(final);
    if (phase == 0) {
      if (end > ts.emitted) { send_delta("reasoning_content", ts.text.substr(ts.emitted, end - ts.emitted)); ts.emitted = end; }
      return;
    }
    if (phase == 1) {
      // hold back anything that could start the tool-call marker
      const size_t scan_from =
          std::max(content_start, ts.emitted > tc_marker.size() ? ts.emitted - tc_marker.size() : size_t(0));
      size_t m = ts.text.find(tc_marker, scan_from);
      if (m != std::string::npos) {
        if (m > ts.emitted) send_delta("content", ts.text.substr(ts.emitted, m - ts.emitted));
        ts.emitted = m;
        phase = 2;
        return;
      }
      if (!final) {  // hold back a tail that could still become the tool-call marker
        size_t k = TextStream::partial_suffix(ts.text, ts.emitted, tc_marker);
        end = std::min(end, TextStream::utf8_floor(ts.text, ts.text.size() - k, ts.emitted));
      }
      if (end > ts.emitted) { send_delta("content", ts.text.substr(ts.emitted, end - ts.emitted)); ts.emitted = end; }
    }
  };

  if (stream) {
    if (!sse.begin(keep_alive)) return false;
    Value d = Value::object();
    d.set("role", Value("assistant"));
    d.set("content", Value(""));
    if (!sse.event(chunk_json(d, Value()))) return sse.end();
  }

  Finish fin;
  GenStats stats;
  GenError gen_err;
  {
    std::lock_guard<std::mutex> lk(gen_mu_);
    fin = be_.generate(ids, gp, [&](int32_t tok) {
      if (tok_.is_eog(tok)) return true;  // do not render EOS; backend returns Stop
      n_gen++;
      if (thinking && phase == 0 && tok == think_end_id) {
        // close the reasoning part: everything before </think> is reasoning
        ts.text += ts.dec.flush();
        if (stream) pump(true);      // release the rest of the reasoning
        ts.text += chat::kThinkEnd;  // keep the full text parseable by chat::parse_reply
        ts.emitted = content_start = ts.text.size();
        phase = 1;
        return !stream || sse.ok();
      }
      bool go = ts.push(tok);
      if (stream) pump(false);
      if (stream && !sse.ok()) return false;
      return go;
    });
    stats = be_.last_stats();
    if (fin == Finish::Error) gen_err = be_.last_error();
  }
  if (fin == Finish::Error) {
    int status = 500;
    std::string payload = format_gen_error(gen_err, status);
    if (stream) {
      sse.event(payload);
      return sse.end();
    }
    return send_response(fd, status, payload, keep_alive);
  }
  ts.finish();
  if (ts.stopped && fin == Finish::Cancelled) fin = Finish::Stop;

  // final parse of the whole reply (reasoning / content / tool calls)
  chat::Reply rep = chat::parse_reply(ts.text, thinking);
  const bool has_tc = rep.tool_calls.size() > 0;

  if (stream) {
    if (!sse.ok()) return sse.end();
    pump(true);
    if (phase == 2) {
      if (has_tc) {
        Value tcs = Value::array();
        int idx = 0;
        for (const Value& tc : rep.tool_calls.arr()) {
          Value t = tc;
          t.set("index", Value(idx));
          t.set("id", Value("call_" + std::to_string(req_id) + "_" + std::to_string(idx)));
          idx++;
          tcs.push_back(std::move(t));
        }
        Value d = Value::object();
        d.set("tool_calls", std::move(tcs));
        sse.event(chunk_json(d, Value()));
      } else {
        send_delta("content", ts.text.substr(ts.emitted));  // malformed DSML: plain content
      }
    }
    {
      Value ch = Value::object();
      ch.set("id", Value(id));
      ch.set("object", Value("chat.completion.chunk"));
      ch.set("created", Value(created));
      ch.set("model", Value(cfg_.model_name));
      Value choice = Value::object();
      choice.set("index", Value(0));
      choice.set("delta", Value::object());
      choice.set("finish_reason", Value(finish_str(fin, has_tc)));
      Value choices = Value::array();
      choices.push_back(std::move(choice));
      ch.set("choices", std::move(choices));
      ch.set("timings", timings_json(stats));
      sse.event(ch.dump());
    }
    if (include_usage) {
      Value u = Value::object();
      u.set("prompt_tokens", Value((long long)ids.size()));
      u.set("completion_tokens", Value(n_gen));
      u.set("total_tokens", Value((long long)ids.size() + n_gen));
      Value ch = Value::object();
      ch.set("id", Value(id));
      ch.set("object", Value("chat.completion.chunk"));
      ch.set("created", Value(created));
      ch.set("model", Value(cfg_.model_name));
      ch.set("choices", Value::array());
      ch.set("usage", std::move(u));
      sse.event(ch.dump());
    }
    return sse.end();
  }

  Value msg = Value::object();
  msg.set("role", Value("assistant"));
  msg.set("content", Value(rep.content));
  if (thinking) msg.set("reasoning_content", Value(rep.reasoning));
  if (has_tc) {
    Value tcs = Value::array();
    int idx = 0;
    for (const Value& tc : rep.tool_calls.arr()) {
      Value t = Value::object();
      t.set("id", Value("call_" + std::to_string(req_id) + "_" + std::to_string(idx++)));
      t.set("type", Value("function"));
      t.set("function", tc["function"]);
      tcs.push_back(std::move(t));
    }
    msg.set("tool_calls", std::move(tcs));
  }
  Value choice = Value::object();
  choice.set("index", Value(0));
  choice.set("message", std::move(msg));
  choice.set("finish_reason", Value(finish_str(fin, has_tc)));
  Value choices = Value::array();
  choices.push_back(std::move(choice));
  Value u = Value::object();
  u.set("prompt_tokens", Value((long long)ids.size()));
  u.set("completion_tokens", Value(n_gen));
  u.set("total_tokens", Value((long long)ids.size() + n_gen));
  Value r = Value::object();
  r.set("id", Value(id));
  r.set("object", Value("chat.completion"));
  r.set("created", Value(created));
  r.set("model", Value(cfg_.model_name));
  r.set("choices", std::move(choices));
  r.set("usage", std::move(u));
  r.set("timings", timings_json(stats));
  return send_response(fd, 200, r.dump(), keep_alive);
}

bool Server::handle_completion(int fd, const HttpRequest& rq, bool keep_alive) {
  Value body;
  std::string err;
  if (!json::parse(rq.body, body, &err) || !body.is_object())
    return send_response(fd, 400, error_json("invalid JSON body: " + err), keep_alive);
  std::vector<int32_t> ids;
  const Value& pr = body["prompt"];
  const int32_t n_vocab = tok_.n_vocab();
  if (pr.is_string()) {
    const size_t max_prompt = prompt_byte_limit();
    if (pr.str().size() > max_prompt) {
      return send_response(fd, 413,
                           error_json("prompt too large (" + std::to_string(pr.str().size()) +
                                      " bytes > max " + std::to_string(max_prompt) + ")"),
                           keep_alive);
    }
    ids = tok_.encode(pr.str(), true, false);
  } else if (pr.is_array() && pr.size() > 0 && pr[0].is_number()) {
    ids.reserve(pr.size());
    for (const Value& v : pr.arr()) {
      int32_t tid = 0;
      if (n_vocab <= 0 || !v.try_as_int<int32_t>(tid, 0, n_vocab - 1))
        return send_response(fd, 400,
                             error_json("prompt token id must be an integer in [0, " + std::to_string(n_vocab) + ")"),
                             keep_alive);
      ids.push_back(tid);
    }
  } else if (pr.is_array() && pr.size() == 1 && pr[0].is_string()) {
    const size_t max_prompt = prompt_byte_limit();
    if (pr[0].str().size() > max_prompt) {
      return send_response(fd, 413,
                           error_json("prompt too large (" + std::to_string(pr[0].str().size()) +
                                      " bytes > max " + std::to_string(max_prompt) + ")"),
                           keep_alive);
    }
    ids = tok_.encode(pr[0].str(), true, false);
  } else {
    return send_response(fd, 400, error_json("prompt must be a string or an array of token ids"), keep_alive);
  }
  GenParams gp;
  if (!parse_params(body, cfg_.default_max_tokens, n_vocab, gp, &err))
    return send_response(fd, 400, error_json(err), keep_alive);
  std::vector<std::string> stops;
  if (!parse_stop(body, stops, &err))
    return send_response(fd, 400, error_json(err), keep_alive);
  if (ids.empty())
    return send_response(fd, 400, error_json("prompt must not be empty"), keep_alive);
  const int max_ctx = be_.max_context();
  if (max_ctx > 0 && ids.size() >= (size_t)max_ctx)
    return send_response(fd, 400,
                         error_json("prompt of " + std::to_string(ids.size()) + " tokens exceeds maximum context length (" +
                                    std::to_string(max_ctx) + ")",
                                    "invalid_request_error", "context_length_exceeded"),
                         keep_alive);
  const bool stream = body["stream"].as_bool(false);
  const std::string id = "cmpl-" + std::to_string(++req_counter_);
  const long long created = (long long)time(nullptr);
  TextStream ts(tok_, std::move(stops));
  int n_gen = 0;
  SseWriter sse(fd, cfg_.sse_max_queued_chunks, cfg_.sse_max_queued_bytes);
  auto chunk_json = [&](const std::string& text, const Value& finish) {
    Value c = Value::object();
    c.set("index", Value(0));
    c.set("text", Value(text));
    c.set("logprobs", Value());
    c.set("finish_reason", finish);
    Value choices = Value::array();
    choices.push_back(std::move(c));
    Value r = Value::object();
    r.set("id", Value(id));
    r.set("object", Value("text_completion"));
    r.set("created", Value(created));
    r.set("model", Value(cfg_.model_name));
    r.set("choices", std::move(choices));
    return r;
  };
  auto pump = [&](bool final) {
    size_t end = ts.safe_end(final);
    if (end > ts.emitted) {
      sse.event(chunk_json(ts.text.substr(ts.emitted, end - ts.emitted), Value()).dump());
      ts.emitted = end;
    }
  };
  if (stream && !sse.begin(keep_alive)) return false;
  Finish fin;
  GenStats stats;
  GenError gen_err;
  {
    std::lock_guard<std::mutex> lk(gen_mu_);
    fin = be_.generate(ids, gp, [&](int32_t tok) {
      if (tok_.is_eog(tok)) return true;
      n_gen++;
      bool go = ts.push(tok);
      if (stream) {
        pump(false);
        if (!sse.ok()) return false;
      }
      return go;
    });
    stats = be_.last_stats();
    if (fin == Finish::Error) gen_err = be_.last_error();
  }
  if (fin == Finish::Error) {
    int status = 500;
    std::string payload = format_gen_error(gen_err, status);
    if (stream) {
      sse.event(payload);
      return sse.end();
    }
    return send_response(fd, status, payload, keep_alive);
  }
  ts.finish();
  if (ts.stopped && fin == Finish::Cancelled) fin = Finish::Stop;
  if (stream) {
    if (!sse.ok()) return sse.end();
    pump(true);
    sse.event(chunk_json("", Value(finish_str(fin, false))).dump());
    return sse.end();
  }
  Value r = chunk_json(ts.text, Value(finish_str(fin, false)));
  Value u = Value::object();
  u.set("prompt_tokens", Value((long long)ids.size()));
  u.set("completion_tokens", Value(n_gen));
  u.set("total_tokens", Value((long long)ids.size() + n_gen));
  r.set("usage", std::move(u));
  r.set("timings", timings_json(stats));
  return send_response(fd, 200, r.dump(), keep_alive);
}

bool slice_image_attachments(const std::vector<ImageAttachment>& images,
                             int seg_off, int seg_len, int model_dim,
                             std::vector<ds41::VlSpan>& out_spans,
                             std::string* err) {
  out_spans.clear();
  if (images.empty() || seg_len <= 0) return seg_len >= 0 && model_dim > 0;
  if (model_dim <= 0 || seg_off < 0) {
    if (err) *err = "invalid model_dim or segment bounds for image slice";
    return false;
  }
  const int64_t seg_start = (int64_t)seg_off;
  const int64_t seg_end = seg_start + (int64_t)seg_len;
  if (seg_end > (int64_t)INT_MAX) {
    if (err) *err = "segment bounds overflow int32 for image slice";
    return false;
  }
  const size_t dim = (size_t)model_dim;
  int64_t prev_end = 0;
  for (size_t idx = 0; idx < images.size(); idx++) {
    const auto& cur = images[idx];
    if (cur.start < 0 || cur.n_tokens <= 0 || !cur.embeds) {
      if (err) *err = "invalid ImageAttachment metadata or null embedding buffer";
      return false;
    }
    const int64_t cur_start = (int64_t)cur.start;
    const int64_t cur_end = cur_start + (int64_t)cur.n_tokens;
    if (cur_end > (int64_t)INT_MAX) {
      if (err) *err = "ImageAttachment span end exceeds INT_MAX";
      return false;
    }
    if (idx > 0 && cur_start < prev_end) {
      if (err) *err = "overlapping or unsorted ImageAttachment spans";
      return false;
    }
    prev_end = cur_end;
    if ((size_t)cur.n_tokens > cur.embeds_len / dim) {
      if (err) {
        *err = "image embedding buffer length (" + std::to_string(cur.embeds_len) +
               " floats) is smaller than attachment (" + std::to_string((size_t)cur.n_tokens * dim) + " floats)";
      }
      return false;
    }
    const int64_t lo = std::max(seg_start, cur_start);
    const int64_t hi = std::min(seg_end, cur_end);
    if (hi > lo) {
      const size_t row0 = (size_t)(lo - cur_start);
      const size_t sub_tokens = (size_t)(hi - lo);
      const size_t off = row0 * dim;
      const size_t rem = cur.embeds_len - off;
      if (sub_tokens > rem / dim) {
        if (err) *err = "image embedding slice exceeds attachment buffer length";
        return false;
      }
      out_spans.push_back(ds41::VlSpan{(int)(lo - seg_start), (int)(hi - lo), cur.embeds + off, rem});
    }
  }
  return true;
}

}  // namespace ms::server
