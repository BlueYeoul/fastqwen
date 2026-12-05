#pragma once
// Experimental: the vision tower on the Apple Neural Engine through Core ML (a package built by
// scripts/build_vision_ane.py), so image encoding can run beside the GPU's decoding instead of stalling it.
#include <memory>
#include <string>
#include <vector>

namespace fq {

struct Config;

class VisionANE {
 public:
  // path: .mlpackage (compiled once to a sibling .mlmodelc) or .mlmodelc; dir: the model (for the position grid)
  static std::unique_ptr<VisionANE> open(const std::string& path, const std::string& dir, const Config& c,
                                         std::string& err);
  virtual ~VisionANE() = default;
  // largest image (in tokens) a bucket holds; larger images are the GPU's
  virtual int max_tokens() const = 0;
  // smallest bucket for `tokens`, and whether its model is loaded (the first load compiles it for the ANE: ~1 min)
  virtual bool ready(int tokens) const = 0;
  // load every bucket's model (blocking; call from a background thread)
  virtual void prepare() = 0;
  // patches as from preprocess_image -> features [gh * gw / merge^2][hidden]. Thread-safe (calls are serialized).
  virtual bool encode(const float* patches, int gh, int gw, std::vector<float>& out, std::string& err) = 0;
};

}  // namespace fq
