#include "http.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <thread>

#include "common.h"

namespace fq {

const char* http_status_text(int s) {
  switch (s) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    default: return "Unknown";
  }
}

bool HttpConn::write_all(const std::string& s) {
  if (broken_) return false;
  size_t off = 0;
  while (off < s.size()) {
    ssize_t n = ::send(fd_, s.data() + off, s.size() - off, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) { broken_ = true; return false; }
    off += (size_t)n;
  }
  return true;
}

std::string HttpConn::head(int status, const std::string& ct) {
  std::string h = "HTTP/1.1 " + std::to_string(status) + " " + http_status_text(status) + "\r\n";
  h += "Server: fastqwen\r\n";
  h += "Access-Control-Allow-Origin: *\r\n";
  h += "Access-Control-Allow-Headers: *\r\n";
  h += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
  if (!ct.empty()) h += "Content-Type: " + ct + "\r\n";
  h += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
  return h;
}

bool HttpConn::respond(int status, const std::string& ct, const std::string& body) {
  responded = true;
  std::string h = head(status, ct);
  h += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
  return write_all(h + body);
}

bool HttpConn::begin_stream(int status, const std::string& ct) {
  responded = true;
  std::string h = head(status, ct);
  h += "Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n";
  return write_all(h);
}

bool HttpConn::chunk(const std::string& d) {
  if (d.empty()) return !broken_;
  char len[32];
  snprintf(len, sizeof len, "%zx\r\n", d.size());
  return write_all(len + d + "\r\n");
}

bool HttpConn::end_stream() { return write_all("0\r\n\r\n"); }

bool HttpConn::peer_closed() {
  if (broken_) return true;
  pollfd p{fd_, POLLIN, 0};
  if (::poll(&p, 1, 0) <= 0) return false;
  if (p.revents & (POLLHUP | POLLERR)) return true;
  if (p.revents & POLLIN) {
    char c;
    ssize_t n = ::recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0;
  }
  return false;
}

HttpServer::HttpServer(const std::string& host, int port) {
  signal(SIGPIPE, SIG_IGN);
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  int rc = getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res);
  FQ_CHECK(rc == 0 && res, "cannot resolve %s: %s\n", host.c_str(), gai_strerror(rc));
  fd_ = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  FQ_CHECK(fd_ >= 0, "socket failed\n");
  int one = 1;
  setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  FQ_CHECK(::bind(fd_, res->ai_addr, res->ai_addrlen) == 0, "cannot bind %s:%d (%s)\n", host.c_str(), port,
           strerror(errno));
  FQ_CHECK(::listen(fd_, 64) == 0, "listen failed\n");
  freeaddrinfo(res);
  sockaddr_storage sa{};
  socklen_t sl = sizeof sa;
  getsockname(fd_, (sockaddr*)&sa, &sl);
  port_ = ntohs(sa.ss_family == AF_INET6 ? ((sockaddr_in6*)&sa)->sin6_port : ((sockaddr_in*)&sa)->sin_port);
}

namespace {

std::string lower(std::string s) {
  for (auto& c : s) c = (char)tolower((unsigned char)c);
  return s;
}
std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t\r");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

constexpr size_t kMaxHeader = 64 << 10, kMaxBody = 64 << 20;

// reads one request; 0 = ok, -1 = connection closed/idle, otherwise an HTTP error status to send
int read_request(int fd, std::string& buf, HttpRequest& req) {
  size_t he;
  while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
    if (buf.size() > kMaxHeader) return 431;
    char tmp[16384];
    ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return -1;
    buf.append(tmp, (size_t)n);
  }
  std::string head = buf.substr(0, he);
  buf.erase(0, he + 4);
  size_t le = head.find("\r\n");
  std::string line = head.substr(0, le);
  size_t s1 = line.find(' '), s2 = line.rfind(' ');
  if (s1 == std::string::npos || s2 == s1) return 400;
  req = HttpRequest{};
  req.method = line.substr(0, s1);
  std::string target = line.substr(s1 + 1, s2 - s1 - 1);
  size_t qm = target.find('?');
  req.path = target.substr(0, qm);
  if (qm != std::string::npos) req.query = target.substr(qm + 1);
  std::string version = line.substr(s2 + 1);
  size_t p = le == std::string::npos ? head.size() : le + 2;
  while (p < head.size()) {
    size_t e = head.find("\r\n", p);
    if (e == std::string::npos) e = head.size();
    std::string h = head.substr(p, e - p);
    size_t c = h.find(':');
    if (c != std::string::npos) req.headers[lower(trim(h.substr(0, c)))] = trim(h.substr(c + 1));
    p = e + 2;
  }
  if (lower(req.header("transfer-encoding")).find("chunked") != std::string::npos) return 501;
  size_t len = 0;
  if (!req.header("content-length").empty()) {
    char* end;
    unsigned long long v = strtoull(req.header("content-length").c_str(), &end, 10);
    if (*end) return 400;
    if (v > kMaxBody) return 413;
    len = (size_t)v;
  }
  while (buf.size() < len) {
    char tmp[65536];
    ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return -1;
    buf.append(tmp, (size_t)n);
  }
  req.body = buf.substr(0, len);
  buf.erase(0, len);
  std::string conn = lower(req.header("connection"));
  if (version == "HTTP/1.0" ? conn != "keep-alive" : conn == "close") req.headers["connection"] = "close";
  return 0;
}

void connection(int fd, HttpHandler handler) {
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  timeval tv{300, 0};  // idle keep-alive / slow client timeout
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  std::string buf;
  while (true) {
    HttpRequest req;
    int rc = read_request(fd, buf, req);
    if (rc < 0) break;
    HttpConn conn(fd);
    if (rc > 0) {
      conn.keep_alive = false;
      conn.respond(rc, "application/json",
                   std::string("{\"error\":{\"message\":\"") + http_status_text(rc) + "\",\"code\":" +
                       std::to_string(rc) + "}}");
      break;
    }
    conn.keep_alive = req.header("connection") != "close";
    try {
      handler(req, conn);
    } catch (const std::exception& ex) {
      if (!conn.responded) conn.respond(500, "application/json", "{\"error\":{\"message\":\"internal error\"}}");
      fprintf(stderr, "[fq] handler error: %s\n", ex.what());
      conn.keep_alive = false;
    }
    if (!conn.responded) conn.respond(500, "application/json", "{\"error\":{\"message\":\"no response\"}}");
    if (!conn.keep_alive) break;
  }
  ::close(fd);
}

}  // namespace

void HttpServer::serve(HttpHandler handler) {
  while (true) {
    int c = ::accept(fd_, nullptr, nullptr);
    if (c < 0) {
      if (errno == EINTR) continue;
      perror("accept");
      continue;
    }
    std::thread(connection, c, handler).detach();
  }
}

}  // namespace fq
