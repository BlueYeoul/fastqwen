#include "chat.h"

#include <algorithm>
#include <map>

namespace fq {

namespace {

struct Seg {
  std::string text;
  bool special;  // scaffolding: special tokens recognised; data segments are tokenized without them
};

const char* kWs = " \t\n\r\f\v";
std::string lstrip(const std::string& s) {
  size_t a = s.find_first_not_of(kWs);
  return a == std::string::npos ? "" : s.substr(a);
}
std::string rstrip(const std::string& s) {
  size_t b = s.find_last_not_of(kWs);
  return b == std::string::npos ? "" : s.substr(0, b + 1);
}

// Python json.dumps(v, ensure_ascii=False) for non-strings, verbatim for strings
std::string as_text(const Json& v) { return v.is_str() ? v.str : v.dump(true); }

struct Renderer {
  std::vector<Seg> segs;
  void sp(const std::string& t) { if (!t.empty()) segs.push_back({t, true}); }
  void dt(const std::string& t) { if (!t.empty()) segs.push_back({t, false}); }

  std::vector<Json>* images = nullptr;  // image parts in prompt order (nullptr: images not supported)

  void content(std::vector<Seg>& out, const Json* c) {
    if (!c || c->is_null()) return;
    auto add = [&](const std::string& t) { if (!t.empty()) out.push_back({t, false}); };
    if (c->is_str()) { add(c->str); return; }
    if (c->is_arr()) {
      for (const Json& part : c->arr) {
        if (part.is_str()) { add(part.str); continue; }
        std::string type = part.get_str("type");
        if (type == "text") add(part.get_str("text"));
        else if ((type == "image" || type == "image_url") && images) {
          out.push_back({"<|vision_start|><|image_pad|><|vision_end|>", true});
          images->push_back(part);
        } else if (type == "image" || type == "image_url" || type == "video" || type == "video_url" ||
                 type == "audio" || type == "audio_url" || type == "input_audio")
          throw ChatError("content part type '" + type + "' is not supported" +
                          (images || type.rfind("image", 0) != 0
                               ? std::string()
                               : " (no vision: the model has no vision weights or runs with --no-vision)"));
        else throw ChatError("unsupported content part type: '" + type + "'");
      }
      return;
    }
    add(as_text(*c));
  }

  static std::string reasoning_text(const Json* r) {
    if (!r || r->is_null()) return "";
    if (r->is_str()) return r->str;
    if (r->is_arr()) {
      std::string o;
      for (const Json& part : r->arr) {
        if (part.is_str()) o += part.str;
        else if (part.is_obj() && (!part.find("type") || part.get_str("type") == "text")) o += part.get_str("text");
        else o += as_text(part);
      }
      return o;
    }
    return as_text(*r);
  }

  static std::vector<std::pair<std::string, Json>> arguments(const Json* a) {
    std::vector<std::pair<std::string, Json>> pairs;
    if (!a || a->is_null()) return pairs;
    Json v = *a;
    if (v.is_str()) {
      std::string s = rstrip(lstrip(v.str));
      if (s.empty()) return pairs;
      if (!Json::try_parse_full(s, v)) throw ChatError("tool arguments not valid JSON: " + a->str);
    }
    if (v.is_obj()) return v.obj;
    if (v.is_arr()) {
      for (const Json& item : v.arr) {
        if (!item.is_obj()) throw ChatError("list argument element must be an object");
        pairs.insert(pairs.end(), item.obj.begin(), item.obj.end());
      }
      return pairs;
    }
    throw ChatError("unsupported tool arguments type");
  }

  void tool_call(const Json& tc) {
    std::string name;
    const Json* args = nullptr;
    if (const Json* fn = tc.find("function"); fn && fn->is_obj()) {
      name = fn->get_str("name");
      args = fn->find("arguments");
    } else {
      name = tc.get_str("name");
      args = tc.find("arguments");
    }
    std::string body = "<function=" + name + ">\n";
    for (auto& [k, v] : arguments(args)) body += "<parameter=" + k + ">\n" + as_text(v) + "\n</parameter>\n";
    body += "</function>\n";
    sp("<tool_call>\n");
    dt(body);
    sp("</tool_call>");
  }

  void tools_block(const std::vector<Json>& tools) {
    sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
       "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (const Json& t : tools) {
      dt(t.dump(true));
      sp("\n");
    }
    sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    sp("<tool_call>\n");
    dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    sp("</tool_call>");
  }

  void system(const Json& m, const std::vector<Json>* tools) {
    sp("<|im_start|>system\n");
    std::vector<Seg> c;
    content(c, m.find("content"));
    segs.insert(segs.end(), c.begin(), c.end());
    if (tools) {
      if (!c.empty()) sp("\n\n");
      tools_block(*tools);
    }
    sp("<|im_end|>\n");
  }

  void assistant(const Json& m) {
    sp("<|im_start|>assistant\n");
    std::vector<Seg> c;
    content(c, m.find("content"));
    // canonicalize the outer whitespace of the content (data segments only)
    for (auto& s : c) {
      if (s.text.empty()) continue;
      if (s.special) break;
      s.text = lstrip(s.text);
      if (!s.text.empty()) break;
    }
    for (auto it = c.rbegin(); it != c.rend(); ++it) {
      if (it->text.empty()) continue;
      if (it->special) break;
      it->text = rstrip(it->text);
      if (!it->text.empty()) break;
    }
    const Json* r = m.find("reasoning_content");
    if (!r) r = m.find("reasoning");
    sp("<think>");
    dt(rstrip(lstrip(reasoning_text(r))));
    sp("</think>");
    for (auto& s : c)
      if (!s.text.empty()) segs.push_back(s);
    if (const Json* tcs = m.find("tool_calls"); tcs && tcs->is_arr())
      for (const Json& tc : tcs->arr) tool_call(tc);
    sp("<|im_end|>");
    sp("\n");
  }
};

std::vector<Json> normalize_tools(const Json* tools) {
  std::vector<Json> out;
  if (!tools || tools->is_null()) return out;
  if (!tools->is_arr()) throw ChatError("'tools' must be an array");
  for (const Json& t : tools->arr) {
    if (!t.is_obj()) throw ChatError("unsupported tool spec");
    if (t.get_str("type") == "function" && t.find("function")) {
      out.push_back(t);
    } else if (const Json* fn = t.find("function")) {
      Json n = Json::object();
      n.set("type", Json::string("function"));
      n.set("function", *fn);
      out.push_back(n);
    } else {
      Json n = Json::object();
      n.set("type", Json::string("function"));
      n.set("function", t);
      out.push_back(n);
    }
  }
  return out;
}

std::string tool_call_id(const Json& m) {
  const Json* id = m.find("tool_call_id");
  if (!id) id = m.find("id");
  if (!id || id->is_null()) return "";
  return id->is_str() ? id->str : id->dump();
}

// reorder each run of tool messages to the preceding assistant's tool_calls order (when all ids resolve)
std::vector<Json> reorder_tool_results(const std::vector<Json>& msgs) {
  std::vector<Json> out;
  std::map<std::string, int> index;
  size_t i = 0;
  while (i < msgs.size()) {
    const Json& m = msgs[i];
    std::string role = m.get_str("role");
    if (role == "assistant") {
      index.clear();
      if (const Json* tcs = m.find("tool_calls"); tcs && tcs->is_arr())
        for (size_t k = 0; k < tcs->arr.size(); k++) {
          const Json* id = tcs->arr[k].find("id");
          if (!id || id->is_null()) continue;
          std::string key = id->is_str() ? id->str : id->dump();
          index.emplace(key, (int)k + 1);
        }
    }
    if (role != "tool") { out.push_back(m); i++; continue; }
    std::vector<std::pair<int, size_t>> run;  // (call position, original index)
    bool unresolved = false;
    size_t s = i;
    while (i < msgs.size() && msgs[i].get_str("role") == "tool") {
      auto it = index.find(tool_call_id(msgs[i]));
      if (tool_call_id(msgs[i]).empty() || it == index.end()) unresolved = true;
      else run.push_back({it->second, i});
      i++;
    }
    if (unresolved) {
      for (size_t k = s; k < i; k++) out.push_back(msgs[k]);
    } else {
      std::stable_sort(run.begin(), run.end(), [](auto& a, auto& b) { return a.first < b.first; });
      for (auto& [_, k] : run) out.push_back(msgs[k]);
    }
  }
  return out;
}

}  // namespace

std::vector<int> render_chat(const Tokenizer& tok, const Json& messages, const Json* tools, const std::string& effort,
                             std::vector<Json>* images) {
  if (!messages.is_arr() || messages.arr.empty()) throw ChatError("'messages' must be a non-empty array");
  std::vector<Json> msgs;
  for (const Json& m0 : messages.arr) {
    if (!m0.is_obj()) throw ChatError("each message must be an object");
    Json m = m0;
    std::string role = m.get_str("role");
    if (role == "developer") m.set("role", Json::string(role = "system"));
    if (role != "system" && role != "user" && role != "assistant" && role != "tool")
      throw ChatError("unsupported message role: '" + role + "'");
    msgs.push_back(std::move(m));
  }
  msgs = reorder_tool_results(msgs);
  Json eff = Json::object();
  eff.set("role", Json::string("system"));
  eff.set("content", Json::string("Reasoning effort is set to " + effort + "."));
  msgs.insert(msgs.begin(), eff);
  std::vector<Json> tl = normalize_tools(tools);  // tools go into the first (effort) system turn

  Renderer R;
  R.images = images;
  for (size_t i = 0; i < msgs.size(); i++) {
    const Json& m = msgs[i];
    std::string role = m.get_str("role");
    if (role == "system") R.system(m, i == 0 && !tl.empty() ? &tl : nullptr);
    else if (role == "user") {
      R.sp("<|im_start|>user\n");
      R.content(R.segs, m.find("content"));
      R.sp("<|im_end|>\n");
    } else if (role == "assistant") R.assistant(m);
    else {  // tool
      R.sp("<|im_start|>tool\n");
      R.content(R.segs, m.find("content"));
      R.sp("\n<|im_end|>\n");
    }
  }
  R.sp("<|im_start|>assistant\n");
  R.sp("<think>");
  if (effort == "off") R.sp("</think>");

  std::vector<int> ids;
  for (auto& s : R.segs) {
    auto v = tok.encode(s.text, s.special);
    ids.insert(ids.end(), v.begin(), v.end());
  }
  return ids;
}

std::string resolve_effort(const Json& req, const std::string& def) {
  const Json* kw = req.find("chat_template_kwargs");
  auto str_field = [&](const Json* o, const char* k) -> const Json* {
    if (!o || !o->is_obj()) return nullptr;
    const Json* v = o->find(k);
    return v && !v->is_null() ? v : nullptr;
  };
  const Json* e = str_field(&req, "reasoning_effort");
  if (!e) e = str_field(kw, "reasoning_effort");
  if (!e) e = str_field(str_field(&req, "reasoning"), "effort");
  const Json* t = str_field(kw, "enable_thinking");
  if (!t) t = str_field(&req, "enable_thinking");

  std::string effort;
  if (e) {
    if (!e->is_str()) throw ChatError("reasoning_effort must be a string");
    effort = e->str;
    if (effort == "none") effort = "off";
    else if (effort == "minimal") effort = "low";
    else if (effort == "medium") effort = "high";
    if (effort != "off" && effort != "low" && effort != "high" && effort != "xhigh")
      throw ChatError("unsupported reasoning_effort '" + e->str + "' (off|low|high|xhigh)");
  }
  if (t) {
    if (t->type != Json::Bool) throw ChatError("enable_thinking must be a boolean");
    if (effort.empty()) return t->b ? (def == "off" ? "high" : def) : "off";
    if (t->b == (effort == "off"))
      throw ChatError("conflicting thinking settings: enable_thinking=" + std::string(t->b ? "true" : "false") +
                      " reasoning_effort=" + effort);
  }
  return effort.empty() ? def : effort;
}

std::string utf8_take(std::string& buf) {
  size_t n = buf.size(), cut = n;
  for (size_t k = 1; k <= 4 && k <= n; k++) {
    unsigned char c = buf[n - k];
    if ((c & 0xC0) == 0x80) continue;
    int need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if ((int)k < need) cut = n - k;
    break;
  }
  std::string out = buf.substr(0, cut);
  buf.erase(0, cut);
  return out;
}

bool parse_tool_call(const std::string& t, ToolCall& out) {
  size_t p = t.compare(0, 2, "\r\n") == 0 ? 2 : t.compare(0, 1, "\n") == 0 ? 1 : std::string::npos;
  if (p == std::string::npos || t.compare(p, 10, "<function=") != 0) return false;
  p += 10;
  size_t nl = std::string::npos, q = p;
  while ((q = t.find('>', q)) != std::string::npos) {
    if (t.compare(q + 1, 1, "\n") == 0) { nl = q + 2; break; }
    if (t.compare(q + 1, 2, "\r\n") == 0) { nl = q + 3; break; }
    q++;
  }
  if (nl == std::string::npos) return false;
  out.name = t.substr(p, q - p);
  std::string body;
  if (t.size() >= nl + 12 && t.compare(t.size() - 12, 12, "</function>\n") == 0)
    body = t.substr(nl, t.size() - 12 - nl);
  else if (t.size() >= nl + 13 && t.compare(t.size() - 13, 13, "</function>\r\n") == 0)
    body = t.substr(nl, t.size() - 13 - nl);
  else
    return false;
  Json args = Json::object();
  size_t pos = 0;
  while (true) {
    size_t a = body.find("<parameter=", pos);
    if (a == std::string::npos) break;
    if (a != 0 && body[a - 1] != '\n') { pos = a + 1; continue; }
    size_t ks = a + 11, ke = body.find('>', ks);
    if (ke == std::string::npos) break;
    size_t vs;
    if (body.compare(ke + 1, 1, "\n") == 0) vs = ke + 2;
    else if (body.compare(ke + 1, 2, "\r\n") == 0) vs = ke + 3;
    else { pos = ke; continue; }
    size_t ve = body.find("\n</parameter>", vs);
    if (ve == std::string::npos) break;
    size_t vend = ve > vs && body[ve - 1] == '\r' ? ve - 1 : ve;
    std::string key = body.substr(ks, ke - ks), val = body.substr(vs, vend - vs);
    Json v;
    if (!Json::try_parse_full(val, v)) v = Json::string(val);
    args.set(key, v);
    pos = ve + 13;
  }
  out.arguments = args.dump();
  return true;
}

ChatParser::ChatParser(const Tokenizer& tok, bool start_in_reasoning, bool parse_tools, std::vector<std::string> stops)
    : tok_(tok), st_(start_in_reasoning ? Reasoning : Content), tools_(parse_tools) {
  for (auto& s : stops)
    if (!s.empty()) stops_.push_back(s);
  thinkO_ = tok.special("<think>");
  thinkC_ = tok.special("</think>");
  tcO_ = tok.special("<tool_call>");
  tcC_ = tok.special("</tool_call>");
}

bool ChatParser::feed(int id) {
  if (stopped) return false;
  if (id == thinkC_ && st_ == Reasoning) {
    if (!rUtf_.empty()) { std::string r = rUtf_; rUtf_.clear(); reasoning += r; rDelta_ += r; }
    st_ = Content;
    return true;
  }
  if (id == thinkO_) return true;
  if (tools_ && id == tcO_ && st_ == Content) {
    st_ = Tool;
    tcBuf_.clear();
    return true;
  }
  if (st_ == Tool && id == tcC_) {
    ToolCall tc;
    st_ = Content;
    if (parse_tool_call(tcBuf_, tc)) {
      tool_calls.push_back(tc);
      tcDelta_.push_back(tc);
    } else {
      put_content("<tool_call>" + tcBuf_ + "</tool_call>");
    }
    return !stopped;
  }
  const std::string& b = tok_.token_bytes(id);
  if (st_ == Reasoning) put_reasoning(b);
  else if (st_ == Content) put_content(b);
  else tcBuf_ += b;
  return !stopped;
}

void ChatParser::put_reasoning(const std::string& b) {
  rUtf_ += b;
  std::string s = utf8_take(rUtf_);
  if (reasoning.empty() && strip_leading) s = lstrip(s);
  reasoning += s;
  rDelta_ += s;
}

void ChatParser::put_content(const std::string& b) {
  cUtf_ += b;
  emit_content(utf8_take(cUtf_));
}

void ChatParser::emit_content(const std::string& s0) {
  if (stopped) return;
  std::string s = s0;
  if (content.empty() && hold_.empty() && strip_leading) s = lstrip(s);
  if (s.empty()) return;
  if (stops_.empty()) {
    content += s;
    cDelta_ += s;
    return;
  }
  hold_ += s;
  size_t best = std::string::npos;
  for (auto& st : stops_) best = std::min(best, hold_.find(st));
  if (best != std::string::npos) {
    std::string out = hold_.substr(0, best);
    content += out;
    cDelta_ += out;
    hold_.clear();
    stopped = true;
    return;
  }
  size_t keep = 0;  // longest suffix of hold_ that may start a stop string
  for (auto& st : stops_)
    for (size_t k = std::min(st.size() - 1, hold_.size()); k > keep; k--)
      if (hold_.compare(hold_.size() - k, k, st, 0, k) == 0) { keep = k; break; }
  std::string out = hold_.substr(0, hold_.size() - keep);
  hold_.erase(0, hold_.size() - keep);
  content += out;
  cDelta_ += out;
}

void ChatParser::finish() {
  if (!rUtf_.empty()) { reasoning += rUtf_; rDelta_ += rUtf_; rUtf_.clear(); }
  if (st_ == Tool) {  // unterminated tool call: surface the raw text
    st_ = Content;
    put_content("<tool_call>" + tcBuf_);
  }
  if (!cUtf_.empty()) { std::string c = cUtf_; cUtf_.clear(); emit_content(c); }
  if (!stopped && !hold_.empty()) {
    content += hold_;
    cDelta_ += hold_;
    hold_.clear();
  }
}

}  // namespace fq
