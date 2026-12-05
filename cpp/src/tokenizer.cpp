#include "tokenizer.h"

#include <algorithm>
#include <climits>

#include "common.h"
#include "json.h"
#include "unicode_tables.h"

namespace fq {

// ---------------- unicode helpers ----------------
static int ucat(uint32_t cp) {  // 1=L 2=M 3=N 0=other
  int lo = 0, hi = uni::kNumRanges - 1;
  while (lo <= hi) {
    int mid = (lo + hi) / 2;
    if (cp < uni::kRanges[mid].lo) hi = mid - 1;
    else if (cp > uni::kRanges[mid].hi) lo = mid + 1;
    else return uni::kRanges[mid].cat;
  }
  return 0;
}
static bool is_ws(uint32_t c) {  // Unicode White_Space (regex \s)
  return (c >= 0x9 && c <= 0xD) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

static std::vector<uint32_t> utf8_decode(const std::string& s, std::vector<size_t>& offs) {
  std::vector<uint32_t> cps;
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = s[i];
    uint32_t cp;
    int n;
    if (c < 0x80) { cp = c; n = 1; }
    else if ((c >> 5) == 6) { cp = c & 0x1F; n = 2; }
    else if ((c >> 4) == 14) { cp = c & 0x0F; n = 3; }
    else if ((c >> 3) == 30) { cp = c & 0x07; n = 4; }
    else { cp = 0xFFFD; n = 1; }
    if (i + n > s.size()) { cp = 0xFFFD; n = 1; }
    for (int k = 1; k < n; k++) cp = (cp << 6) | (s[i + k] & 0x3F);
    offs.push_back(i);
    cps.push_back(cp);
    i += n;
  }
  offs.push_back(s.size());
  return cps;
}

static std::string b64decode(const std::string& in) {
  static int T[256];
  static bool init = false;
  if (!init) {
    for (int i = 0; i < 256; i++) T[i] = -1;
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; i++) T[(unsigned char)a[i]] = i;
    init = true;
  }
  std::string out;
  int val = 0, bits = -8;
  for (unsigned char c : in) {
    if (T[c] < 0) break;
    val = (val << 6) + T[c];
    bits += 6;
    if (bits >= 0) {
      out.push_back(char((val >> bits) & 0xFF));
      bits -= 8;
    }
  }
  return out;
}

Tokenizer::Tokenizer(const std::string& dir) {
  std::string data = read_file(dir + "/tiktoken.model");
  size_t p = 0;
  while (p < data.size()) {
    size_t e = data.find('\n', p);
    if (e == std::string::npos) e = data.size();
    size_t sp = data.find(' ', p);
    if (sp != std::string::npos && sp < e) {
      std::string tok = b64decode(data.substr(p, sp - p));
      int rank = atoi(data.c_str() + sp + 1);
      ranks_[tok] = rank;
      if ((int)id_to_bytes_.size() <= rank) id_to_bytes_.resize(rank + 1);
      id_to_bytes_[rank] = tok;
    }
    p = e + 1;
  }
  int first_special = (int)id_to_bytes_.size();
  const int kReserved = 276;
  id_to_bytes_.resize(first_special + kReserved);
  std::unordered_map<int, std::string> known;
  std::string tc_path = dir + "/tokenizer_config.json";
  if (FILE* f = fopen(tc_path.c_str(), "rb")) {
    fclose(f);
    std::string tc = read_file(tc_path);
    Json j = Json::parse(tc.data(), tc.size());
    if (auto* atd = j.find("added_tokens_decoder"))
      for (auto& kv : atd->obj) known[atoi(kv.first.c_str())] = kv.second["content"].str;
  }
  for (int id = first_special; id < first_special + kReserved; id++) {
    std::string s = known.count(id) ? known[id] : "<|reserved_token_" + std::to_string(id) + "|>";
    id_to_bytes_[id] = s;
    special_map_[s] = id;
    specials_.push_back({s, id});
  }
  std::sort(specials_.begin(), specials_.end(), [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
}

int Tokenizer::special(const std::string& s) const {
  auto it = special_map_.find(s);
  return it == special_map_.end() ? -1 : it->second;
}

// Hand-written equivalent of
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
  std::vector<size_t> off;
  auto cp = utf8_decode(text, off);
  size_t n = cp.size();
  std::vector<std::string> out;
  auto isLM = [&](size_t i) { int c = ucat(cp[i]); return c == 1 || c == 2; };
  auto isL = [&](size_t i) { return ucat(cp[i]) == 1; };
  auto isN = [&](size_t i) { return ucat(cp[i]) == 3; };
  auto isPunct = [&](size_t i) { int c = ucat(cp[i]); return !is_ws(cp[i]) && c == 0; };  // [^\s\p{L}\p{M}\p{N}]
  auto lower = [](uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };
  size_t i = 0;
  while (i < n) {
    size_t end = 0;
    // 1. contractions
    if (cp[i] == '\'' && i + 1 < n) {
      uint32_t a = lower(cp[i + 1]);
      uint32_t b = i + 2 < n ? lower(cp[i + 2]) : 0;
      if (a == 's' || a == 't' || a == 'm' || a == 'd') end = i + 2;
      else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) end = i + 3;
    }
    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (!end) {
      bool opt = cp[i] != '\r' && cp[i] != '\n' && !isL(i) && !isN(i);
      size_t j = SIZE_MAX;
      if (opt && i + 1 < n && isLM(i + 1)) j = i + 1;  // optional prefix char taken
      else if (isLM(i)) j = i;                          // regex backtracks: no prefix
      if (j != SIZE_MAX) {
        size_t k = j;
        while (k < n && isLM(k)) k++;
        end = k;
      }
    }
    // 3. \p{N}
    if (!end && isN(i)) end = i + 1;
    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    if (!end) {
      size_t j = i;
      if (cp[j] == ' ' && j + 1 < n && isPunct(j + 1)) j++;
      if (isPunct(j)) {
        size_t k = j;
        while (k < n && isPunct(k)) k++;
        while (k < n && (cp[k] == '\r' || cp[k] == '\n')) k++;
        end = k;
      }
    }
    if (!end && is_ws(cp[i])) {
      size_t k = i;
      while (k < n && is_ws(cp[k])) k++;
      // 5. \s*[\r\n]+ : up to last CR/LF in the whitespace run
      size_t last_nl = SIZE_MAX;
      for (size_t q = i; q < k; q++)
        if (cp[q] == '\r' || cp[q] == '\n') last_nl = q;
      if (last_nl != SIZE_MAX) end = last_nl + 1;
      // 6. \s+(?!\S)
      else if (k == n) end = k;
      else if (k - i >= 2) end = k - 1;
      // 7. \s+
      else end = k;
    }
    if (!end) end = i + 1;  // unreachable in practice; keep progress
    out.push_back(text.substr(off[i], off[end] - off[i]));
    i = end;
  }
  return out;
}

void Tokenizer::bpe(const std::string& piece, std::vector<int>& out) const {
  auto it = ranks_.find(piece);
  if (it != ranks_.end()) {
    out.push_back(it->second);
    return;
  }
  // parts: boundaries; merge lowest-rank adjacent pair repeatedly (tiktoken algorithm)
  std::vector<size_t> b(piece.size() + 1);
  for (size_t i = 0; i <= piece.size(); i++) b[i] = i;
  auto rank_of = [&](size_t i) -> int {  // rank of merging parts i and i+1
    if (i + 2 >= b.size()) return INT_MAX;
    auto r = ranks_.find(piece.substr(b[i], b[i + 2] - b[i]));
    return r == ranks_.end() ? INT_MAX : r->second;
  };
  std::vector<int> r(b.size());
  for (size_t i = 0; i < b.size(); i++) r[i] = rank_of(i);
  while (b.size() > 2) {
    int best = INT_MAX;
    size_t bi = 0;
    for (size_t i = 0; i + 2 < b.size(); i++)
      if (r[i] < best) { best = r[i]; bi = i; }
    if (best == INT_MAX) break;
    b.erase(b.begin() + bi + 1);
    r.erase(r.begin() + bi + 1);
    r[bi] = rank_of(bi);
    if (bi > 0) r[bi - 1] = rank_of(bi - 1);
  }
  for (size_t i = 0; i + 1 < b.size(); i++) {
    auto t = ranks_.find(piece.substr(b[i], b[i + 1] - b[i]));
    FQ_CHECK(t != ranks_.end(), "bpe: missing byte token\n");
    out.push_back(t->second);
  }
}

std::vector<int> Tokenizer::encode(const std::string& text, bool allow_special) const {
  std::vector<int> out;
  size_t start = 0;
  auto encode_plain = [&](const std::string& s) {
    for (auto& piece : pretokenize(s)) bpe(piece, out);
  };
  if (!allow_special) {
    encode_plain(text);
    return out;
  }
  size_t i = 0;
  while (i < text.size()) {
    bool matched = false;
    if (text[i] == '<') {
      for (auto& sp : specials_) {
        if (text.compare(i, sp.first.size(), sp.first) == 0) {
          if (i > start) encode_plain(text.substr(start, i - start));
          out.push_back(sp.second);
          i += sp.first.size();
          start = i;
          matched = true;
          break;
        }
      }
    }
    if (!matched) i++;
  }
  if (start < text.size()) encode_plain(text.substr(start));
  return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
  std::string s;
  for (int id : ids)
    if (id >= 0 && id < (int)id_to_bytes_.size()) s += id_to_bytes_[id];
  return s;
}

std::vector<int> Tokenizer::chat_prompt(const std::string& system, const std::string& user,
                                        const std::string& effort) const {
  // Mirrors Qwen4ChatEncoder.encode(): segments are tokenized independently; scaffolding allows specials,
  // message content does not (anti-injection).
  std::vector<int> ids;
  auto sp = [&](const std::string& s) { auto v = encode(s, true); ids.insert(ids.end(), v.begin(), v.end()); };
  auto dt = [&](const std::string& s) { auto v = encode(s, false); ids.insert(ids.end(), v.begin(), v.end()); };
  if (!effort.empty()) {
    sp("<|im_start|>system\n");
    dt("Reasoning effort is set to " + effort + ".");
    sp("<|im_end|>\n");
  }
  if (!system.empty()) {
    sp("<|im_start|>system\n");
    dt(system);
    sp("<|im_end|>\n");
  }
  sp("<|im_start|>user\n");
  dt(user);
  sp("<|im_end|>\n");
  sp("<|im_start|>assistant\n");
  sp("<think>");
  if (effort == "off") sp("</think>");
  return ids;
}

}  // namespace fq
