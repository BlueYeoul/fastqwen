#pragma once
// Minimal dependency-free HTTP/1.1 server (POSIX sockets): keep-alive, Content-Length request bodies,
// chunked responses for server-sent events, one thread per connection.
#include <functional>
#include <map>
#include <string>

namespace fq {

struct HttpRequest {
  std::string method, path, query, body;
  std::map<std::string, std::string> headers;  // lower-case names
  std::string header(const std::string& k) const {
    auto it = headers.find(k);
    return it == headers.end() ? "" : it->second;
  }
};

class HttpConn {
 public:
  explicit HttpConn(int fd) : fd_(fd) {}
  // complete response with a body
  bool respond(int status, const std::string& content_type, const std::string& body);
  // chunked streaming response (e.g. text/event-stream); returns false once the peer is gone
  bool begin_stream(int status, const std::string& content_type);
  bool chunk(const std::string& data);
  bool end_stream();
  // peer closed its side (checked without blocking)
  bool peer_closed();
  bool keep_alive = true;
  bool responded = false;

 private:
  bool write_all(const std::string& s);
  std::string head(int status, const std::string& content_type);
  int fd_;
  bool broken_ = false;
};

using HttpHandler = std::function<void(const HttpRequest&, HttpConn&)>;

class HttpServer {
 public:
  // binds host:port (host may be an IP or name; "0.0.0.0"/"::" for all interfaces). Exits on failure.
  HttpServer(const std::string& host, int port);
  [[noreturn]] void serve(HttpHandler handler);
  int port() const { return port_; }

 private:
  int fd_ = -1, port_ = 0;
};

const char* http_status_text(int status);

}  // namespace fq
