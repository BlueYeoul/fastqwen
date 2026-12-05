#pragma once
#include <string>
#include <unordered_map>
#include <vector>

namespace fq {

// tiktoken-style byte-level BPE for Qwen4 (tiktoken.model + 276 special slots).
class Tokenizer {
 public:
  explicit Tokenizer(const std::string& model_dir);
  // allow_special: recognise "<|im_start|>" etc. as single tokens (scaffolding); false for user data.
  std::vector<int> encode(const std::string& text, bool allow_special) const;
  std::string decode(const std::vector<int>& ids) const;
  const std::string& token_bytes(int id) const { return id_to_bytes_[id]; }
  int special(const std::string& s) const;
  int vocab_size() const { return (int)id_to_bytes_.size(); }

  // Qwen4 chat protocol (encoding_qwen4.py): optional system, one user turn, generation prompt.
  std::vector<int> chat_prompt(const std::string& system, const std::string& user, const std::string& effort) const;

 private:
  void bpe(const std::string& piece, std::vector<int>& out) const;
  std::vector<std::string> pretokenize(const std::string& text) const;
  std::unordered_map<std::string, int> ranks_;
  std::vector<std::string> id_to_bytes_;
  std::vector<std::pair<std::string, int>> specials_;  // sorted longest-first
  std::unordered_map<std::string, int> special_map_;
};

}  // namespace fq
