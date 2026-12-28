#include "server/http.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstring>
#include <ctime>
#include <limits>
#include <string_view>

#include "model/ds41.hpp"
#include "model/vision.hpp"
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
  while (n) {
    ssize_t k = ::send(fd, c, n, 0);
    if (k < 0) {
      if (errno == EINTR) continue;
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

bool constant_time_equals(std::string_view a, std::string_view b) {
  const size_t max_len = std::max(a.size(), b.size());
  volatile unsigned char diff = (a.size() != b.size()) ? 1u : 0u;
  for (size_t i = 0; i < max_len; i++) {
    const unsigned char ca = i < a.size() ? static_cast<unsigned char>(a[i]) : 0u;
    const unsigned char cb = i < b.size() ? static_cast<unsigned char>(b[i]) : 0u;
    diff = static_cast<unsigned char>(diff | (ca ^ cb));
  }
  return diff == 0;
}

void append_cors_origins(std::vector<std::string>& out, std::string_view raw) {
  size_t pos = 0;
  while (pos <= raw.size()) {
    size_t comma = raw.find(',', pos);
    std::string_view item = comma == std::string_view::npos ? raw.substr(pos) : raw.substr(pos, comma - pos);
    size_t a = item.find_first_not_of(" \t\r\n");
    if (a != std::string_view::npos) {
      size_t b = item.find_last_not_of(" \t\r\n");
      out.emplace_back(item.substr(a, b - a + 1));
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
}

static bool origin_allowed(const std::string& origin, const std::vector<std::string>& allowlist) {
  if (origin.empty() || origin == "*") return false;
  if (origin.find('\r') != std::string::npos || origin.find('\n') != std::string::npos) return false;
  for (const auto& allowed : allowlist) {
    if (!allowed.empty() && allowed != "*" && allowed == origin) return true;
  }
  return false;
}

static std::string cors_headers(const std::string& origin, const std::vector<std::string>& allowlist,
                                bool is_preflight) {
  std::string h;
  if (origin_allowed(origin, allowlist)) {
    h += "Access-Control-Allow-Origin: " + origin + "\r\n";
    h += "Vary: Origin\r\n";
    if (is_preflight) {
      h += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
      h += "Access-Control-Allow-Headers: Authorization, Content-Type\r\n";
    }
  } else if (!allowlist.empty()) {
    h += "Vary: Origin\r\n";
  }
  return h;
}

static const char* status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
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
                          const std::string& cors_hdrs = "", const std::string& extra_hdrs = "",
                          const char* ctype = "application/json") {
  std::string h = "HTTP/1.1 " + std::to_string(code) + " " + status_text(code) + "\r\n";
  h += std::string("Content-Type: ") + ctype + "\r\n";
  h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  h += cors_hdrs;
  h += extra_hdrs;
  h += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
  h += "\r\n";
  return send_str(fd, h) && send_str(fd, body);
}

static std::string error_json(const std::string& msg, const char* type = "invalid_request_error") {
  Value e = Value::object(), inner = Value::object();
  inner.set("message", Value(msg));
  inner.set("type", Value(type));
  e.set("error", std::move(inner));
  return e.dump();
}

// SSE over chunked transfer encoding
struct SseWriter {
  int fd;
  bool ok = true;
  bool begin(bool keep_alive, const std::string& cors_hdrs = "") {
    std::string h =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n" +
        cors_hdrs + "Transfer-Encoding: chunked\r\n";
    h += keep_alive ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n";
    return ok = send_str(fd, h);
  }
  bool chunk(const std::string& data) {
    if (!ok) return false;
    char len[32];
    snprintf(len, sizeof len, "%zx\r\n", data.size());
    ok = send_str(fd, std::string(len) + data + "\r\n");
    return ok;
  }
  bool event(const std::string& json) { return chunk("data: " + json + "\n\n"); }
  bool end() {
    if (!ok) return false;
    chunk("data: [DONE]\n\n");
    ok = ok && send_str(fd, "0\r\n\r\n");
    return ok;
  }
};

// ---------------------------------------------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------------------------------------------

Server::Server(const tok::Tokenizer& t, Backend& b, ServerConfig cfg) : tok_(t), be_(b), cfg_(std::move(cfg)) {
  if (cfg_.model_name.empty()) cfg_.model_name = be_.model_id();
}
Server::~Server() { stop(); }

enum class UiReadResult { Ok, NotFound, TooLarge, Invalid };

static UiReadResult read_ui_file(const std::string& path, size_t max_bytes, std::string& out, std::string* err) {
  out.clear();
  if (path.empty()) {
    if (err) *err = "no UI file (serve --ui PATH)";
    return UiReadResult::NotFound;
  }
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0) {
    if (errno == ENOENT) {
      if (err) *err = "no UI file (serve --ui PATH)";
      return UiReadResult::NotFound;
    }
    if (err) *err = "failed to stat UI file '" + path + "': " + strerror(errno);
    return UiReadResult::Invalid;
  }
  if (!S_ISREG(st.st_mode)) {
    if (err) *err = "UI path is not a regular file: " + path;
    return UiReadResult::Invalid;
  }
  if (st.st_size < 0 || (uint64_t)st.st_size > max_bytes) {
    if (err) *err = "UI file exceeds max_ui_bytes (" + std::to_string(max_bytes) + "): " + path;
    return UiReadResult::TooLarge;
  }
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    if (errno == ENOENT) {
      if (err) *err = "no UI file (serve --ui PATH)";
      return UiReadResult::NotFound;
    }
    if (err) *err = "failed to open UI file '" + path + "': " + strerror(errno);
    return UiReadResult::Invalid;
  }
  struct stat fst{};
  if (fstat(fileno(f), &fst) != 0 || !S_ISREG(fst.st_mode)) {
    fclose(f);
    if (err) *err = "UI path is not a regular file: " + path;
    return UiReadResult::Invalid;
  }
  if (fst.st_size < 0 || (uint64_t)fst.st_size > max_bytes) {
    fclose(f);
    if (err) *err = "UI file exceeds max_ui_bytes (" + std::to_string(max_bytes) + "): " + path;
    return UiReadResult::TooLarge;
  }
  std::string html;
  html.reserve((size_t)fst.st_size);
  char b[65536];
  size_t k;
  while ((k = fread(b, 1, sizeof b, f)) > 0) {
    if (html.size() + k > max_bytes) {
      fclose(f);
      if (err) *err = "UI file exceeds max_ui_bytes (" + std::to_string(max_bytes) + "): " + path;
      return UiReadResult::TooLarge;
    }
    html.append(b, k);
  }
  const bool read_err = ferror(f) != 0;
  fclose(f);
  if (read_err) {
    if (err) *err = "failed to read UI file: " + path;
    return UiReadResult::Invalid;
  }
  out = std::move(html);
  return UiReadResult::Ok;
}

bool Server::start(std::string* err) {
  std::string bind_host = cfg_.host == "localhost" ? "127.0.0.1" : cfg_.host;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)cfg_.port);
  if (inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
    if (err) *err = "invalid IPv4 host '" + cfg_.host + "' (expected an IPv4 address or 'localhost')";
    return false;
  }

  if (!cfg_.ui_path.empty()) {
    struct stat st{};
    if (::stat(cfg_.ui_path.c_str(), &st) != 0) {
      if (errno != ENOENT) {
        if (err) *err = "failed to stat UI file '" + cfg_.ui_path + "': " + strerror(errno);
        return false;
      }
    } else {
      if (!S_ISREG(st.st_mode)) {
        if (err) *err = "UI path is not a regular file: " + cfg_.ui_path;
        return false;
      }
      if (st.st_size < 0 || (uint64_t)st.st_size > cfg_.max_ui_bytes) {
        if (err) {
          *err = "UI file exceeds max_ui_bytes (" + std::to_string(cfg_.max_ui_bytes) + "): " + cfg_.ui_path;
        }
        return false;
      }
    }
  }

  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) { if (err) *err = "socket() failed"; return false; }
  int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  if (::bind(listen_fd_, (sockaddr*)&addr, sizeof addr) != 0) {
    if (err) *err = "bind() failed on " + bind_host + ":" + std::to_string(cfg_.port) + ": " + strerror(errno);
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
  bound_host_ = bind_host;
  const uint32_t ip_host = ntohl(addr.sin_addr.s_addr);
  loopback_ = ((ip_host >> 24) & 0xFFu) == 127u;
  if (!loopback_) {
    if (cfg_.api_key.empty()) {
      fprintf(stderr,
              "macseek: WARNING: listening on non-loopback address %s:%d without API key authentication "
              "(set --api-key or MACSEEK_API_KEY)\n",
              bound_host_.c_str(), port_);
    } else {
      fprintf(stderr, "macseek: WARNING: listening on non-loopback address %s:%d (API key auth enabled)\n",
              bound_host_.c_str(), port_);
    }
  }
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
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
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
  const std::string origin = rq.header("origin");
  if (rq.method == "OPTIONS") {
    std::string h = "HTTP/1.1 204 No Content\r\n" + cors_headers(origin, cfg_.cors_origins, true) +
                    "Content-Length: 0\r\n" + (keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n") +
                    "\r\n";
    return send_str(fd, h);
  }
  const std::string cors_hdrs = cors_headers(origin, cfg_.cors_origins, false);
  if (rq.path == "/health" || rq.path == "/v1/health") {
    return send_response(fd, 200, "{\"status\": \"ok\"}", keep_alive, cors_hdrs);
  }
  if (rq.method == "GET" && (rq.path == "/" || rq.path == "/index.html")) {
    std::string html;
    std::string ui_err;
    switch (read_ui_file(cfg_.ui_path, cfg_.max_ui_bytes, html, &ui_err)) {
      case UiReadResult::Ok:
        return send_response(fd, 200, html, keep_alive, cors_hdrs, "Cache-Control: no-store\r\n",
                             "text/html; charset=utf-8");
      case UiReadResult::NotFound:
        return send_response(fd, 404, error_json(ui_err), keep_alive, cors_hdrs);
      case UiReadResult::TooLarge:
        return send_response(fd, 413, error_json(ui_err), keep_alive, cors_hdrs);
      case UiReadResult::Invalid:
        return send_response(fd, 500, error_json(ui_err), keep_alive, cors_hdrs);
    }
  }
  if (!cfg_.api_key.empty()) {
    const std::string auth = rq.header("authorization");
    bool authorized = false;
    if (auth.size() >= 7 && lower(auth.substr(0, 7)) == "bearer ") {
      authorized = constant_time_equals(std::string_view(auth).substr(7), cfg_.api_key);
    }
    if (!authorized) {
      return send_response(fd, 401, error_json("missing or invalid API key", "authentication_error"), keep_alive,
                           cors_hdrs, "WWW-Authenticate: Bearer\r\n");
    }
  }
  if (rq.path == "/v1/stats" || rq.path == "/stats") {
    return send_response(fd, 200, be_.status_json(), keep_alive, cors_hdrs);
  }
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
    return send_response(fd, 200, r.dump(), keep_alive, cors_hdrs);
  }
  if (rq.path == "/v1/models" || rq.path == "/models") {
    if (rq.method != "GET") return send_response(fd, 405, error_json("use GET"), keep_alive, cors_hdrs);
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
    return send_response(fd, 200, r.dump(), keep_alive, cors_hdrs);
  }
  if (rq.path == "/v1/chat/completions" || rq.path == "/chat/completions") {
    if (rq.method != "POST") return send_response(fd, 405, error_json("use POST"), keep_alive, cors_hdrs);
    return handle_chat(fd, rq, keep_alive, cors_hdrs);
  }
  if (rq.path == "/v1/completions" || rq.path == "/completions") {
    if (rq.method != "POST") return send_response(fd, 405, error_json("use POST"), keep_alive, cors_hdrs);
    return handle_completion(fd, rq, keep_alive, cors_hdrs);
  }
  return send_response(fd, 404, error_json("not found: " + rq.path), keep_alive, cors_hdrs);
}

namespace {

GenParams parse_params(const Value& body, int default_max) {
  GenParams p;
  p.max_tokens = default_max;
  const Value* mt = body.find("max_completion_tokens");
  if (!mt || mt->is_null()) mt = body.find("max_tokens");
  if (mt && mt->is_number()) p.max_tokens = (int)mt->as_int();
  if (body["temperature"].is_number()) p.temperature = body["temperature"].as_double();
  if (body["top_p"].is_number()) p.top_p = body["top_p"].as_double();
  if (body["top_k"].is_number()) p.top_k = (int)body["top_k"].as_int();
  if (body["min_p"].is_number()) p.min_p = body["min_p"].as_double();
  if (body["presence_penalty"].is_number()) p.presence_penalty = body["presence_penalty"].as_double();
  if (body["frequency_penalty"].is_number()) p.frequency_penalty = body["frequency_penalty"].as_double();
  const Value* rp = body.find("repetition_penalty");
  if (!rp || !rp->is_number()) rp = body.find("repeat_penalty");
  if (rp && rp->is_number()) p.repetition_penalty = rp->as_double();
  if (body["repeat_last_n"].is_number()) p.repeat_last_n = (int)body["repeat_last_n"].as_int();
  if (body["seed"].is_number()) { p.seed = (uint64_t)body["seed"].as_int(); p.has_seed = true; }
  p.ignore_eos = body["ignore_eos"].as_bool(false);
  const Value& lb = body["logit_bias"];
  if (lb.is_object())
    for (const auto& kv : lb.obj())
      if (kv.second.is_number()) p.logit_bias.push_back({(int32_t)atoi(kv.first.c_str()), (float)kv.second.as_double()});
  return p;
}

std::vector<std::string> parse_stop(const Value& body) {
  std::vector<std::string> stop;
  const Value& s = body["stop"];
  if (s.is_string() && !s.str().empty()) stop.push_back(s.str());
  if (s.is_array())
    for (const Value& v : s.arr())
      if (v.is_string() && !v.str().empty()) stop.push_back(v.str());
  return stop;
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

bool Server::handle_chat(int fd, const HttpRequest& rq, bool keep_alive, const std::string& cors_hdrs) {
  Value body;
  std::string err;
  if (!json::parse(rq.body, body, &err) || !body.is_object())
    return send_response(fd, 400, error_json("invalid JSON body: " + err), keep_alive, cors_hdrs);
  chat::Options opt;
  std::string prompt;
  std::vector<Value> image_blocks;
  if (!chat::format_request(body, prompt, &err, &opt, &image_blocks))
    return send_response(fd, 400, error_json(err), keep_alive, cors_hdrs);
  const size_t max_prompt = prompt_byte_limit();
  if (prompt.size() > max_prompt) {
    return send_response(fd, 413,
                         error_json("prompt too large (" + std::to_string(prompt.size()) +
                                    " bytes > max " + std::to_string(max_prompt) + ")"),
                         keep_alive, cors_hdrs);
  }
  const bool thinking = opt.thinking_mode == "thinking";
  std::vector<int32_t> raw_ids = tok_.encode(prompt, true, false);
  GenParams gp = parse_params(body, cfg_.default_max_tokens);
  std::vector<int32_t> ids;
  if (!image_blocks.empty()) {
    int status = 400;
    if (!be_.prepare_images(image_blocks, raw_ids, ids, gp.images, &err, &status)) {
      const int code = (status >= 400 && status < 500) ? status : 400;
      return send_response(fd, code, error_json(err), keep_alive, cors_hdrs);
    }
  } else {
    ids = std::move(raw_ids);
  }
  const bool stream = body["stream"].as_bool(false);
  const bool include_usage = body["stream_options"]["include_usage"].as_bool(false);

  const uint64_t req_id = ++req_counter_;
  const std::string id = "chatcmpl-" + std::to_string(req_id);
  const long long created = (long long)time(nullptr);
  const int32_t think_end_id = tok_.find_token(chat::kThinkEnd);
  const std::string tc_marker = std::string("\n\n<") + chat::kDsml + " calls>";

  std::vector<std::string> stops = parse_stop(body);
  TextStream ts(tok_, stops);
  // Streaming state: phase 0 = reasoning (thinking mode, until </think>), 1 = content, 2 = tool-call block.
  int phase = thinking ? 0 : 1;
  size_t content_start = 0;  // byte offset in ts.text where content begins
  int n_gen = 0;
  SseWriter sse{fd};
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
    if (!sse.begin(keep_alive, cors_hdrs)) return false;
    Value d = Value::object();
    d.set("role", Value("assistant"));
    d.set("content", Value(""));
    sse.event(chunk_json(d, Value()));
  }

  Finish fin;
  GenStats stats;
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
        return !stream || sse.ok;
      }
      bool go = ts.push(tok);
      if (stream) pump(false);
      if (stream && !sse.ok) return false;
      return go;
    });
    stats = be_.last_stats();
  }
  ts.finish();
  if (ts.stopped && fin == Finish::Cancelled) fin = Finish::Stop;

  // final parse of the whole reply (reasoning / content / tool calls)
  chat::Reply rep = chat::parse_reply(ts.text, thinking);
  const bool has_tc = rep.tool_calls.size() > 0;

  if (stream) {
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
  return send_response(fd, 200, r.dump(), keep_alive, cors_hdrs);
}

bool Server::handle_completion(int fd, const HttpRequest& rq, bool keep_alive, const std::string& cors_hdrs) {
  Value body;
  std::string err;
  if (!json::parse(rq.body, body, &err) || !body.is_object())
    return send_response(fd, 400, error_json("invalid JSON body: " + err), keep_alive, cors_hdrs);
  std::vector<int32_t> ids;
  const Value& pr = body["prompt"];
  if (pr.is_string()) {
    const size_t max_prompt = prompt_byte_limit();
    if (pr.str().size() > max_prompt) {
      return send_response(fd, 413,
                           error_json("prompt too large (" + std::to_string(pr.str().size()) +
                                      " bytes > max " + std::to_string(max_prompt) + ")"),
                           keep_alive, cors_hdrs);
    }
    ids = tok_.encode(pr.str(), true, false);
  } else if (pr.is_array() && pr.size() > 0 && pr[0].is_number()) {
    for (const Value& v : pr.arr()) ids.push_back((int32_t)v.as_int());
  } else if (pr.is_array() && pr.size() == 1 && pr[0].is_string()) {
    const size_t max_prompt = prompt_byte_limit();
    if (pr[0].str().size() > max_prompt) {
      return send_response(fd, 413,
                           error_json("prompt too large (" + std::to_string(pr[0].str().size()) +
                                      " bytes > max " + std::to_string(max_prompt) + ")"),
                           keep_alive, cors_hdrs);
    }
    ids = tok_.encode(pr[0].str(), true, false);
  } else {
    return send_response(fd, 400, error_json("prompt must be a string or an array of token ids"), keep_alive, cors_hdrs);
  }
  GenParams gp = parse_params(body, cfg_.default_max_tokens);
  const bool stream = body["stream"].as_bool(false);
  const std::string id = "cmpl-" + std::to_string(++req_counter_);
  const long long created = (long long)time(nullptr);
  TextStream ts(tok_, parse_stop(body));
  int n_gen = 0;
  SseWriter sse{fd};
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
  if (stream && !sse.begin(keep_alive, cors_hdrs)) return false;
  Finish fin;
  GenStats stats;
  {
    std::lock_guard<std::mutex> lk(gen_mu_);
    fin = be_.generate(ids, gp, [&](int32_t tok) {
      if (tok_.is_eog(tok)) return true;
      n_gen++;
      bool go = ts.push(tok);
      if (stream) {
        pump(false);
        if (!sse.ok) return false;
      }
      return go;
    });
    stats = be_.last_stats();
  }
  ts.finish();
  if (ts.stopped && fin == Finish::Cancelled) fin = Finish::Stop;
  if (stream) {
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
  return send_response(fd, 200, r.dump(), keep_alive, cors_hdrs);
}

bool prepare_multimodal_images(const ds41::VisionEncoder* ve, int model_dim,
                               const std::vector<json::Value>& image_blocks,
                               const std::vector<int32_t>& raw_ids,
                               std::vector<int32_t>& expanded_ids,
                               std::vector<ImageAttachment>& out_atts,
                               std::string* err,
                               int* http_status) {
  if (http_status) *http_status = 400;
  if (image_blocks.empty()) {
    expanded_ids = raw_ids;
    out_atts.clear();
    return true;
  }
  if (!ve) {
    if (err) *err = "vision projector (mmproj) is not loaded; place mmproj-*.gguf in the model folder or set MACSEEK_MMPROJ";
    return false;
  }
  if (!ve->validate_for_model_dim(model_dim, err)) {
    return false;
  }
  const auto& lim = ve->limits();
  if ((int)image_blocks.size() > lim.max_images_per_request) {
    if (http_status) *http_status = 413;
    if (err) {
      *err = "too many images in request (" + std::to_string(image_blocks.size()) +
             " > max " + std::to_string(lim.max_images_per_request) + ")";
    }
    return false;
  }
  size_t n_ph = 0;
  for (int32_t id : raw_ids) if (id == ds41::kImageTokenId) n_ph++;
  if (n_ph != image_blocks.size()) {
    if (err) {
      *err = "image placeholder count mismatch (" + std::to_string(n_ph) + " placeholders vs " +
             std::to_string(image_blocks.size()) + " image blocks)";
    }
    return false;
  }
  const size_t dim = (size_t)model_dim;
  uint64_t rem_pixels = lim.max_request_pixels;
  expanded_ids.clear();
  out_atts.clear();
  expanded_ids.reserve(raw_ids.size() + image_blocks.size() * 256);
  out_atts.reserve(image_blocks.size());
  size_t img_idx = 0;
  for (int32_t id : raw_ids) {
    if (id != ds41::kImageTokenId) {
      expanded_ids.push_back(id);
      continue;
    }
    bool over_budget = false;
    auto sp = ve->encode_json_block(image_blocks[img_idx++], /*allow_local_file=*/false, err, &over_budget, &rem_pixels);
    if (!sp) {
      if (over_budget && http_status) *http_status = 413;
      return false;
    }
    if (sp->n_tokens <= 0 || sp->proj_dim != model_dim || sp->embeds.size() != (size_t)sp->n_tokens * dim) {
      if (err) {
        *err = "encoded image embedding buffer size (" + std::to_string(sp->embeds.size()) +
               ") does not match expected (" + std::to_string((size_t)std::max(0, sp->n_tokens) * dim) + ")";
      }
      return false;
    }
    ImageAttachment att;
    att.hash_lo = sp->hash_lo;
    att.hash_hi = sp->hash_hi;
    att.start = (int)expanded_ids.size();
    att.n_tokens = sp->n_tokens;
    att.embeds = sp->embeds.data();
    att.embeds_len = sp->embeds.size();
    att.owner = sp;
    out_atts.push_back(std::move(att));
    expanded_ids.insert(expanded_ids.end(), (size_t)sp->n_tokens, ds41::kImageTokenId);
  }
  return true;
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
