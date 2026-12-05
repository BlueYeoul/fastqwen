#include "safetensors.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>

#include "json.h"

namespace fq {

static DType parse_dtype(const std::string& s) {
  if (s == "BF16") return DType::BF16;
  if (s == "F16") return DType::F16;
  if (s == "F32") return DType::F32;
  if (s == "F8_E4M3") return DType::F8_E4M3;
  if (s == "I64") return DType::I64;
  if (s == "I32") return DType::I32;
  if (s == "U8") return DType::U8;
  return DType::Unknown;
}

SafeTensors::SafeTensors(const std::string& dir) {
  std::vector<std::string> names;
  DIR* d = opendir(dir.c_str());
  FQ_CHECK(d, "cannot open model dir %s\n", dir.c_str());
  while (auto* e = readdir(d)) {
    std::string n = e->d_name;
    if (n.size() > 12 && n.rfind(".safetensors") == n.size() - 12 && n[0] != '.') names.push_back(n);
  }
  closedir(d);
  std::sort(names.begin(), names.end());
  FQ_CHECK(!names.empty(), "no .safetensors files in %s\n", dir.c_str());
  long page = sysconf(_SC_PAGESIZE);
  for (auto& n : names) {
    File f;
    f.path = dir + "/" + n;
    int fd = open(f.path.c_str(), O_RDONLY);
    FQ_CHECK(fd >= 0, "open %s\n", f.path.c_str());
    struct stat st;
    fstat(fd, &st);
    f.size = st.st_size;
    f.mapped = (f.size + page - 1) / page * page;
    void* p = mmap(nullptr, f.mapped, PROT_READ, MAP_SHARED, fd, 0);
    FQ_CHECK(p != MAP_FAILED, "mmap %s\n", f.path.c_str());
    close(fd);
    f.base = (uint8_t*)p;
    uint64_t hlen;
    memcpy(&hlen, f.base, 8);
    Json h = Json::parse((const char*)f.base + 8, hlen);
    int fi = (int)files_.size();
    for (auto& kv : h.obj) {
      if (kv.first == "__metadata__") continue;
      TensorRef t;
      t.dtype = parse_dtype(kv.second["dtype"].str);
      for (auto& s : kv.second["shape"].arr) t.shape.push_back(s.i());
      auto& off = kv.second["data_offsets"].arr;
      t.file = fi;
      t.file_offset = 8 + hlen + (size_t)off[0].i();
      t.nbytes = (size_t)(off[1].i() - off[0].i());
      t.data = f.base + t.file_offset;
      map_[kv.first] = t;
    }
    files_.push_back(f);
  }
}

SafeTensors::~SafeTensors() {
  for (auto& f : files_) munmap(f.base, f.mapped);
}

const TensorRef& SafeTensors::get(const std::string& name) const {
  auto it = map_.find(name);
  FQ_CHECK(it != map_.end(), "missing tensor %s\n", name.c_str());
  return it->second;
}

void SafeTensors::advise_random(const std::string& name) const {
  auto& t = get(name);
  long page = sysconf(_SC_PAGESIZE);
  uintptr_t a = (uintptr_t)t.data & ~(uintptr_t)(page - 1);
  size_t len = (uintptr_t)t.data + t.nbytes - a;
  madvise((void*)a, len, MADV_RANDOM);
}

}  // namespace fq
