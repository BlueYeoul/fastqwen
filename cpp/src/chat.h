#pragma once
// Qwen4 chat protocol (mirrors Qwen4ChatEncoder in the model repo's encoding_qwen4.py):
// OpenAI-style messages (+ tools, reasoning effort) -> prompt token ids, and incremental parsing of the
// generated tokens into reasoning / content / tool calls.
#include <string>
#include <vector>

#include "json.h"
#include "tokenizer.h"

namespace fq {

struct ChatError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// effort: "off" | "low" | "high" | "xhigh" (already resolved, see resolve_effort)
// images: if given, image content parts render as <|vision_start|><|image_pad|><|vision_end|> (one pad token each,
// to be expanded by the caller) and are appended here in prompt order; otherwise they are an error.
std::vector<int> render_chat(const Tokenizer& tok, const Json& messages, const Json* tools, const std::string& effort,
                             std::vector<Json>* images = nullptr);

// OpenAI / vLLM / llama.cpp request knobs -> effective effort. Throws ChatError on conflicts.
std::string resolve_effort(const Json& req, const std::string& server_default);

struct ToolCall {
  std::string name, arguments;  // arguments: JSON object text
};

// Streams generated tokens into channels. Stop strings apply to the content channel.
class ChatParser {
 public:
  ChatParser(const Tokenizer& tok, bool start_in_reasoning, bool parse_tools, std::vector<std::string> stops);
  // feed one token; returns false once a stop string matched (generation should stop)
  bool feed(int id);
  void finish();  // flush held-back bytes
  // text produced since the last take_*() call
  std::string take_reasoning() { return std::move(rDelta_); }
  std::string take_content() { return std::move(cDelta_); }
  std::vector<ToolCall> take_tool_calls() { return std::move(tcDelta_); }

  std::string reasoning, content;  // full texts
  std::vector<ToolCall> tool_calls;
  bool stopped = false;
  bool strip_leading = true;  // drop leading whitespace of reasoning/content (chat); off for raw completions

 private:
  void put_reasoning(const std::string& b);
  void put_content(const std::string& b);
  void emit_content(const std::string& s);
  const Tokenizer& tok_;
  int thinkO_, thinkC_, tcO_, tcC_;
  enum { Reasoning, Content, Tool } st_;
  bool tools_;
  std::vector<std::string> stops_;
  std::string rUtf_, cUtf_, hold_, tcBuf_;
  std::string rDelta_, cDelta_;
  std::vector<ToolCall> tcDelta_;
};

// parse the inside of <tool_call>...</tool_call>; false if malformed
bool parse_tool_call(const std::string& body, ToolCall& out);

// split off the longest valid UTF-8 prefix of buf (incomplete trailing sequence stays in buf)
std::string utf8_take(std::string& buf);

}  // namespace fq
