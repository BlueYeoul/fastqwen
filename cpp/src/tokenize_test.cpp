// tokenize-test DIR [--special] < text  -> prints token ids (one line, comma separated)
#include <iostream>
#include <iterator>

#include "tokenizer.h"

int main(int argc, char** argv) {
  if (argc < 2) return 1;
  bool special = argc > 2 && std::string(argv[2]) == "--special";
  std::string text((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
  fq::Tokenizer tok(argv[1]);
  auto ids = tok.encode(text, special);
  for (size_t i = 0; i < ids.size(); i++) printf(i ? ",%d" : "%d", ids[i]);
  printf("\n");
  std::string back = tok.decode(ids);
  fprintf(stderr, "roundtrip %s\n", back == text ? "OK" : "MISMATCH");
  return back == text ? 0 : 2;
}
