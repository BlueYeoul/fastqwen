#pragma once
// Minimal JSON (objects, arrays, strings, numbers, bools, null): parser + serializer.
// The parser is bounds-checked and throws std::runtime_error on malformed input (it also parses untrusted
// HTTP request bodies). Numbers keep their source lexeme so they round-trip exactly.
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.h"

namespace fq {

struct Json {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  bool b = false;
  double num = 0;
  std::string str;  // string value, or the number lexeme for Num
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;  // preserves order

  Json() = default;
  static Json string(std::string s) { Json j; j.type = Str; j.str = std::move(s); return j; }
  static Json number(double v) {
    Json j; j.type = Num; j.num = v;
    char buf[32];
    if (v == (double)(long long)v && std::fabs(v) < 1e15) snprintf(buf, sizeof buf, "%lld", (long long)v);
    else snprintf(buf, sizeof buf, "%.17g", v);
    j.str = buf;
    return j;
  }
  static Json boolean(bool v) { Json j; j.type = Bool; j.b = v; return j; }
  static Json object() { Json j; j.type = Obj; return j; }
  static Json array() { Json j; j.type = Arr; return j; }

  bool is_null() const { return type == Null; }
  bool is_str() const { return type == Str; }
  bool is_num() const { return type == Num; }
  bool is_obj() const { return type == Obj; }
  bool is_arr() const { return type == Arr; }

  const Json* find(const std::string& k) const {
    for (auto& kv : obj)
      if (kv.first == k) return &kv.second;
    return nullptr;
  }
  const Json& operator[](const std::string& k) const {
    auto* p = find(k);
    if (!p) throw std::runtime_error("json key missing: " + k);
    return *p;
  }
  // object builder: set (replace or append)
  Json& set(const std::string& k, Json v) {
    type = Obj;
    for (auto& kv : obj)
      if (kv.first == k) { kv.second = std::move(v); return kv.second; }
    obj.emplace_back(k, std::move(v));
    return obj.back().second;
  }
  Json& push(Json v) { type = Arr; arr.push_back(std::move(v)); return arr.back(); }
  int64_t i() const { return (int64_t)num; }
  double d() const { return num; }

  // typed getters with defaults (for request fields)
  std::string get_str(const std::string& k, const std::string& def = "") const {
    auto* p = find(k);
    return p && p->type == Str ? p->str : def;
  }
  double get_num(const std::string& k, double def) const {
    auto* p = find(k);
    return p && p->type == Num ? p->num : def;
  }
  bool get_bool(const std::string& k, bool def) const {
    auto* p = find(k);
    return p && p->type == Bool ? p->b : def;
  }

  static Json parse(const char* s, size_t n) {
    size_t p = 0;
    return parse_value(s, n, p, 0);
  }
  // whole input must be one JSON value (trailing whitespace only)
  static Json parse_full(const std::string& s) {
    size_t p = 0;
    Json j = parse_value(s.data(), s.size(), p, 0);
    ws(s.data(), s.size(), p);
    if (p != s.size()) throw std::runtime_error("json: trailing characters");
    return j;
  }
  static bool try_parse_full(const std::string& s, Json& out) {
    try { out = parse_full(s); return true; } catch (const std::exception&) { return false; }
  }

  // Serializer. py_style: Python json.dumps defaults (", " and ": " separators); ensure_ascii is never applied.
  std::string dump(bool py_style = false) const {
    std::string o;
    dump_to(o, py_style);
    return o;
  }
  void dump_to(std::string& o, bool py) const {
    switch (type) {
      case Null: o += "null"; break;
      case Bool: o += b ? "true" : "false"; break;
      case Num: o += str.empty() ? Json::number(num).str : str; break;
      case Str: quote(o, str); break;
      case Arr:
        o += '[';
        for (size_t k = 0; k < arr.size(); k++) {
          if (k) o += py ? ", " : ",";
          arr[k].dump_to(o, py);
        }
        o += ']';
        break;
      case Obj:
        o += '{';
        for (size_t k = 0; k < obj.size(); k++) {
          if (k) o += py ? ", " : ",";
          quote(o, obj[k].first);
          o += py ? ": " : ":";
          obj[k].second.dump_to(o, py);
        }
        o += '}';
        break;
    }
  }
  static void quote(std::string& o, const std::string& s) {
    o += '"';
    for (unsigned char c : s) {
      switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        case '\b': o += "\\b"; break;
        case '\f': o += "\\f"; break;
        default:
          if (c < 0x20) {
            char buf[8];
            snprintf(buf, sizeof buf, "\\u%04x", c);
            o += buf;
          } else {
            o += (char)c;
          }
      }
    }
    o += '"';
  }

 private:
  [[noreturn]] static void fail(const char* m) { throw std::runtime_error(std::string("json: ") + m); }
  static void ws(const char* s, size_t n, size_t& p) {
    while (p < n && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) p++;
  }
  static unsigned hex4(const char* s, size_t n, size_t p) {
    if (p + 4 > n) fail("bad \\u escape");
    unsigned v = 0;
    for (int k = 0; k < 4; k++) {
      char c = s[p + k];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else fail("bad \\u escape");
    }
    return v;
  }
  static void utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 63)); }
    else if (cp < 0x10000) { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 63)); out += (char)(0x80 | (cp & 63)); }
    else { out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 63)); out += (char)(0x80 | ((cp >> 6) & 63)); out += (char)(0x80 | (cp & 63)); }
  }
  static std::string parse_string(const char* s, size_t n, size_t& p) {
    std::string out;
    if (p >= n || s[p] != '"') fail("expected string");
    p++;
    while (true) {
      if (p >= n) fail("unterminated string");
      char c = s[p++];
      if (c == '"') break;
      if (c != '\\') { out += c; continue; }
      if (p >= n) fail("unterminated string");
      char e = s[p++];
      switch (e) {
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case '/': out += '/'; break;
        case '\\': out += '\\'; break;
        case '"': out += '"'; break;
        case 'u': {
          unsigned cp = hex4(s, n, p);
          p += 4;
          if (cp >= 0xD800 && cp < 0xDC00 && p + 1 < n && s[p] == '\\' && s[p + 1] == 'u') {
            unsigned lo = hex4(s, n, p + 2);
            if (lo >= 0xDC00 && lo < 0xE000) {
              p += 6;
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            }
          }
          utf8(out, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
    return out;
  }
  static void lit(const char* s, size_t n, size_t& p, const char* w) {
    size_t L = strlen(w);
    if (p + L > n || memcmp(s + p, w, L) != 0) fail("bad literal");
    p += L;
  }
  static Json parse_value(const char* s, size_t n, size_t& p, int depth) {
    if (depth > 256) fail("nesting too deep");
    ws(s, n, p);
    Json j;
    if (p >= n) fail("unexpected end");
    char c = s[p];
    if (c == '{') {
      j.type = Obj;
      p++;
      ws(s, n, p);
      if (p < n && s[p] == '}') { p++; return j; }
      while (true) {
        ws(s, n, p);
        std::string k = parse_string(s, n, p);
        ws(s, n, p);
        if (p >= n || s[p] != ':') fail("expected :");
        p++;
        j.obj.emplace_back(std::move(k), parse_value(s, n, p, depth + 1));
        ws(s, n, p);
        if (p < n && s[p] == ',') { p++; continue; }
        if (p >= n || s[p] != '}') fail("expected }");
        p++;
        break;
      }
    } else if (c == '[') {
      j.type = Arr;
      p++;
      ws(s, n, p);
      if (p < n && s[p] == ']') { p++; return j; }
      while (true) {
        j.arr.push_back(parse_value(s, n, p, depth + 1));
        ws(s, n, p);
        if (p < n && s[p] == ',') { p++; continue; }
        if (p >= n || s[p] != ']') fail("expected ]");
        p++;
        break;
      }
    } else if (c == '"') {
      j.type = Str;
      j.str = parse_string(s, n, p);
    } else if (c == 't') { lit(s, n, p, "true"); j.type = Bool; j.b = true; }
    else if (c == 'f') { lit(s, n, p, "false"); j.type = Bool; j.b = false; }
    else if (c == 'n') { lit(s, n, p, "null"); j.type = Null; }
    else if (c == '-' || (c >= '0' && c <= '9')) {
      size_t q = p;
      if (s[q] == '-') q++;
      if (q >= n || s[q] < '0' || s[q] > '9') fail("bad number");
      while (q < n && ((s[q] >= '0' && s[q] <= '9') || s[q] == '.' || s[q] == 'e' || s[q] == 'E' || s[q] == '+' ||
                       s[q] == '-'))
        q++;
      j.type = Num;
      j.str.assign(s + p, q - p);
      char* end;
      j.num = strtod(j.str.c_str(), &end);
      if (*end) fail("bad number");
      p = q;
    } else {
      fail("unexpected character");
    }
    return j;
  }
};

inline std::string read_file(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  FQ_CHECK(f, "cannot open %s\n", path.c_str());
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::string s(n, '\0');
  FQ_CHECK(fread(s.data(), 1, n, f) == (size_t)n, "read failed %s\n", path.c_str());
  fclose(f);
  return s;
}

}  // namespace fq
