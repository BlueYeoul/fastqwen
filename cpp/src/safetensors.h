#pragma once
#include <map>
#include <string>
#include <vector>

#include "common.h"

namespace fq {

enum class DType { BF16, F16, F32, F8_E4M3, I64, I32, U8, Unknown };

struct TensorRef {
  DType dtype = DType::Unknown;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t nbytes = 0;
  int file = -1;
  size_t file_offset = 0;  // offset of data from start of file mapping
  int64_t numel() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
};

// Memory-maps every *.safetensors shard of a model directory (zero-copy; pages fault in on demand, so the
// ~20 GB n-gram table and the 256x40 experts cost nothing until touched).
class SafeTensors {
 public:
  explicit SafeTensors(const std::string& dir);
  ~SafeTensors();
  bool has(const std::string& name) const { return map_.count(name) != 0; }
  const TensorRef& get(const std::string& name) const;
  const std::map<std::string, TensorRef>& all() const { return map_; }
  struct File {
    std::string path;
    uint8_t* base = nullptr;
    size_t size = 0;
    size_t mapped = 0;
  };
  const std::vector<File>& files() const { return files_; }
  // Advise the kernel that we will need the given tensor soon / randomly.
  void advise_random(const std::string& name) const;

 private:
  std::vector<File> files_;
  std::map<std::string, TensorRef> map_;
};

}  // namespace fq
