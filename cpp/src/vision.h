#pragma once
// Image inputs: decoding + preprocessing into vision-tower patches (Qwen2-VL image processor semantics), and the
// store of encoded images that the language model reads through "virtual" token ids.
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace fq {

struct Config;

// Patches of one image in the vision tower's input layout: [gh * gw][3 * temporal * patch * patch], ordered by
// 2x2 merge block (block row, block column, row in block, column in block); vector index = (c, t, y, x).
// gh, gw: patch grid (multiples of the merge size).
struct ImagePatches {
  std::vector<float> data;
  int gh = 0, gw = 0;
  int src_w = 0, src_h = 0;  // decoded size (after EXIF orientation)
};

struct ImageOpts {
  int min_pixels = 64 * 32 * 32;    // 64 tokens
  int max_pixels = 1024 * 32 * 32;  // 1024 tokens (the model allows up to 16384)
};

// Decode (PNG / JPEG / HEIC / GIF / BMP / TIFF / WebP: whatever ImageIO reads), apply EXIF orientation, resize so
// both sides are multiples of patch * merge within [min_pixels, max_pixels] (aspect ratio kept), map to [-1, 1]
// and cut into patches. Returns false with err on failure.
bool preprocess_image(const std::string& bytes, const Config& c, const ImageOpts& o, ImagePatches& out,
                      std::string& err);

// Image bytes for an OpenAI-style image URL: data: URL (base64), http(s):// (if allow_remote), file:// or a plain
// path (if allow_files).
bool fetch_image(const std::string& url, std::string& bytes, std::string& err, bool allow_remote, bool allow_files);

uint64_t hash_bytes(const void* p, size_t n, uint64_t h = 1469598103934665603ull);

// Per-patch inputs of the vision tower besides the pixels, in the patches' merge-block order: the learned position
// grid `pe` [side * side][dim] interpolated bilinearly (align_corners) to gh x gw -> pos [gh * gw][dim], and each
// patch's (row, column) for the 2D rope -> rc [gh * gw][2].
void vision_grid(const float* pe, int side, int dim, int gh, int gw, int merge, float* pos, uint32_t* rc);

struct ImageEntry {
  uint64_t key = 0;
  int base = 0, n = 0;   // virtual token ids [base, base + n)
  int gh = 0, gw = 0;    // token grid (patch grid / merge)
  std::vector<float> feat;  // [n][hidden]
  long epoch = 0, stamp = 0;
};

// Encoded images (thread-safe), addressed by virtual token ids >= vocab: an image of n tokens occupies [base, base + n), with
// base derived from the image's content hash. The prompt carries these ids in place of <|image_pad|>, so the prefix
// cache tells different images apart and recognizes a re-sent one; the engine maps them back to the image token
// (for the n-gram embedding and the MTP head) and takes their embeddings from here.
class ImageStore {
 public:
  explicit ImageStore(int vocab, size_t cap_bytes = (size_t)512 << 20) : vocab_(vocab), cap_(cap_bytes) {}
  // entries added or found during the current request are never evicted while it runs
  void begin_request() {
    std::lock_guard<std::mutex> g(mu_);
    epoch_++;
  }
  const ImageEntry* find(uint64_t key);
  bool contains(uint64_t key) const {
    std::lock_guard<std::mutex> g(mu_);
    return byKey_.count(key) != 0;
  }
  const ImageEntry& add(uint64_t key, int gh, int gw, std::vector<float> feat);
  // entry holding virtual id `id` (k = index of the token in the image), nullptr if none
  const ImageEntry* lookup(int id, int* k) const;
  bool is_image(int id) const { return id >= vocab_; }
  size_t bytes() const {
    std::lock_guard<std::mutex> g(mu_);
    return bytes_;
  }
  size_t count() const {
    std::lock_guard<std::mutex> g(mu_);
    return byBase_.size();
  }

 private:
  int vocab_;
  size_t cap_, bytes_ = 0;
  long epoch_ = 0, clock_ = 0;
  std::map<int, ImageEntry> byBase_;
  std::map<uint64_t, int> byKey_;
  mutable std::mutex mu_;  // entries are only added (and evicted) by the request holding the engine
};

}  // namespace fq
