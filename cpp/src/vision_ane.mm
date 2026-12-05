#include "vision_ane.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <sys/stat.h>

#include "model.h"
#include "safetensors.h"
#include "vision.h"

namespace fq {
namespace {

std::string ns_err(NSError* e) { return e ? std::string(e.localizedDescription.UTF8String) : "unknown error"; }

double mtime(const std::string& p) {
  struct stat s;
  return stat(p.c_str(), &s) == 0 ? (double)s.st_mtimespec.tv_sec : -1;
}

// newest modification time inside a directory tree (an .mlpackage is a directory)
double tree_mtime(NSString* dir) {
  double t = mtime(dir.UTF8String);
  NSDirectoryEnumerator* en = [[NSFileManager defaultManager] enumeratorAtPath:dir];
  for (NSString* f in en) t = std::max(t, mtime([dir stringByAppendingPathComponent:f].UTF8String));
  return t;
}

MLMultiArray* f16_array(NSArray<NSNumber*>* shape, std::string& err) {
  NSError* e = nil;
  MLMultiArray* a = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:&e];
  if (!a) err = "MLMultiArray: " + ns_err(e);
  return a;
}

// n rows of `cols` floats into a 2D or 3D fp16 array [rows, (1,) cols] (last dimension contiguous); rows past n
// (bucket padding) are zeroed
void fill(MLMultiArray* a, const float* src, long n, long cols) {
  [a getMutableBytesWithHandler:^(void* bytes, NSInteger, NSArray<NSNumber*>* strides) {
    long rs = strides[0].longValue, rows = a.shape[0].longValue;
    auto* d = (_Float16*)bytes;
    for (long r = 0; r < rows; r++)
      for (long c = 0; c < cols; c++) d[r * rs + c] = r < n ? (_Float16)src[r * cols + c] : (_Float16)0;
  }];
}

class AneImpl : public VisionANE {
 public:
  struct Bucket {
    int tokens = 0;
    NSString* fn = nil;  // function name (nil: the package's only function)
    MLModel* model = nil;
  };

  bool init(const std::string& path, const std::string& dir, const Config& c, std::string& err) {
    const auto& v = c.vis;
    D_ = v.hidden;
    K_ = 3 * v.temporal * v.patch * v.patch;
    hd_ = v.hidden / v.heads;
    merge_ = v.merge;
    out_ = v.out;
    theta_ = v.theta;
    side_ = (int)std::lround(std::sqrt((double)v.n_pos));
    {
      SafeTensors st(dir);
      const TensorRef& t = st.get("model.visual.pos_embed.weight");
      if (t.dtype != DType::BF16 || t.numel() != (int64_t)side_ * side_ * D_) {
        err = "pos_embed: unexpected layout";
        return false;
      }
      pe_.resize(t.numel());
      auto* s = (const uint16_t*)t.data;
      for (size_t i = 0; i < pe_.size(); i++) pe_[i] = bf16_to_f32(s[i]);
    }
    @autoreleasepool {
      NSString* p = [NSString stringWithUTF8String:path.c_str()];
      NSFileManager* fm = [NSFileManager defaultManager];
      if (![fm fileExistsAtPath:p]) {
        err = "no such file: " + path;
        return false;
      }
      if ([p.pathExtension isEqualToString:@"mlmodelc"]) {
        url_ = [NSURL fileURLWithPath:p];
      } else {
        // compile once into ~/Library/Caches/fastqwen (rebuilt when the package is newer). Not next to the package:
        // Core ML fails to load a multi-function model from a non-APFS volume (exFAT)
        NSString* abs = [[NSURL fileURLWithPath:p].URLByStandardizingPath path];
        NSString* caches = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
        NSString* cdir = [caches stringByAppendingPathComponent:@"fastqwen"];
        [fm createDirectoryAtPath:cdir withIntermediateDirectories:YES attributes:nil error:nil];
        char name[64];
        snprintf(name, sizeof name, "vision-%016llx.mlmodelc",
                 (unsigned long long)hash_bytes(abs.UTF8String, strlen(abs.UTF8String)));
        NSString* dst = [cdir stringByAppendingPathComponent:@(name)];
        if (![fm fileExistsAtPath:dst] || tree_mtime(p) > mtime(dst.UTF8String)) {
          fprintf(stderr, "[fq] compiling %s ...\n", path.c_str());
          NSError* e = nil;
          NSURL* tmp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:p] error:&e];
          if (!tmp) {
            err = "Core ML compile: " + ns_err(e);
            return false;
          }
          [fm removeItemAtPath:dst error:nil];
          if (![fm moveItemAtURL:tmp toURL:[NSURL fileURLWithPath:dst] error:&e]) {
            err = "cannot write " + std::string(dst.UTF8String) + ": " + ns_err(e);
            return false;
          }
        }
        url_ = [NSURL fileURLWithPath:dst];
      }
      // buckets: functions named t<tokens>; a single-function package takes its size from its input
      NSError* e = nil;
      MLModelAsset* asset = [MLModelAsset modelAssetWithURL:url_ error:&e];
      __block NSArray<NSString*>* names = nil;
      if (asset) {
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [asset functionNamesWithCompletionHandler:^(NSArray<NSString*>* n, NSError*) {
          names = n;
          dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
      }
      for (NSString* n in names)
        if ([n hasPrefix:@"t"] && n.length > 1 && [n substringFromIndex:1].intValue > 0)
          buckets_.push_back({[n substringFromIndex:1].intValue, n, nil});
      if (buckets_.empty()) {
        Bucket b;
        if (!load(b, err)) return false;
        MLFeatureDescription* in = b.model.modelDescription.inputDescriptionsByName[@"patches"];
        if (!in || in.multiArrayConstraint.shape.count != 2) {
          err = "Core ML model has no 'patches' [N, K] input";
          return false;
        }
        b.tokens = in.multiArrayConstraint.shape[0].intValue / (merge_ * merge_);
        buckets_.push_back(b);
        loaded_ = 1;
      }
      std::sort(buckets_.begin(), buckets_.end(), [](auto& a, auto& b) { return a.tokens < b.tokens; });
      if (buckets_.size() > 32) {
        err = "too many buckets";
        return false;
      }
    }
    return true;
  }

  int max_tokens() const override { return buckets_.empty() ? 0 : buckets_.back().tokens; }

  bool ready(int tokens) const override {
    const Bucket* b = pick(tokens);
    return b && (loaded_.load() >> (b - buckets_.data()) & 1);
  }

  // loads outside the lock (the first load of a bucket compiles it for the ANE, ~1 min): smaller buckets already
  // loaded keep encoding meanwhile
  void prepare() override {
    for (size_t i = 0; i < buckets_.size(); i++) {
      if (loaded_.load() >> i & 1) continue;
      Bucket b = buckets_[i];
      std::string err;
      double t0 = now_s();
      if (!load(b, err)) {
        fprintf(stderr, "[fq] vision ANE: %d-token bucket: %s\n", b.tokens, err.c_str());
        continue;
      }
      std::lock_guard<std::mutex> g(mu_);
      if (!buckets_[i].model) buckets_[i].model = b.model;
      loaded_ |= 1u << i;
      fprintf(stderr, "[fq] vision ANE: %d-token bucket ready (%.1fs)\n", b.tokens, now_s() - t0);
    }
  }

  bool encode(const float* px, int gh, int gw, std::vector<float>& out, std::string& err) override {
    std::lock_guard<std::mutex> g(mu_);
    int N = gh * gw, M = N / (merge_ * merge_);
    Bucket* b = pick(M);
    if (!b) {
      err = "image of " + std::to_string(M) + " tokens exceeds the largest ANE bucket";
      return false;
    }
    if (!b->model) {
      if (!load(*b, err)) return false;
      loaded_ |= 1u << (b - buckets_.data());
    }
    int Nb = b->tokens * merge_ * merge_;
    @autoreleasepool {
      std::vector<float> pos((size_t)N * D_);
      std::vector<uint32_t> rc((size_t)N * 2);
      vision_grid(pe_.data(), side_, D_, gh, gw, merge_, pos.data(), rc.data());
      // 2D rope: angles [row * inv, column * inv] over head_dim / 2, repeated over both halves
      int q = hd_ / 4;
      std::vector<float> cs((size_t)N * hd_), sn((size_t)N * hd_);
      for (int k = 0; k < N; k++)
        for (int j = 0; j < hd_ / 2; j++) {
          float inv = 1.0f / std::pow(theta_, (float)(2 * (j % q)) / (hd_ / 2));
          float a = (float)rc[2 * k + (j < q ? 0 : 1)] * inv;
          cs[(size_t)k * hd_ + j] = cs[(size_t)k * hd_ + j + hd_ / 2] = std::cos(a);
          sn[(size_t)k * hd_ + j] = sn[(size_t)k * hd_ + j + hd_ / 2] = std::sin(a);
        }
      long K = K_;
      MLMultiArray *aP = f16_array(@[ @(Nb), @(K) ], err), *aPos = f16_array(@[ @(Nb), @(D_) ], err),
                   *aC = f16_array(@[ @(Nb), @1, @(hd_) ], err), *aS = f16_array(@[ @(Nb), @1, @(hd_) ], err),
                   *aM = f16_array(@[ @1, @1, @(Nb) ], err);
      if (!aP || !aPos || !aC || !aS || !aM) return false;
      MLFeatureDescription* in = b->model.modelDescription.inputDescriptionsByName[@"patches"];
      if (in.multiArrayConstraint.shape[1].longValue != K) {
        err = "Core ML model: patch size mismatch";
        return false;
      }
      fill(aP, px, N, K);
      fill(aPos, pos.data(), N, D_);
      fill(aC, cs.data(), N, hd_);
      fill(aS, sn.data(), N, hd_);
      [aM getMutableBytesWithHandler:^(void* bytes, NSInteger, NSArray<NSNumber*>* st) {  // padding: masked out
        auto* d = (_Float16*)bytes;
        long s = st[2].longValue;
        for (int i = 0; i < Nb; i++) d[i * s] = i < N ? (_Float16)0 : (_Float16)-1e4f;
      }];
      NSError* e = nil;
      MLDictionaryFeatureProvider* fp = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{@"patches" : aP, @"pos" : aPos, @"cos" : aC, @"sin" : aS, @"mask" : aM}
                       error:&e];
      id<MLFeatureProvider> r = fp ? [b->model predictionFromFeatures:fp error:&e] : nil;
      MLMultiArray* f = r ? [r featureValueForName:@"feat"].multiArrayValue : nil;
      if (!f) {
        err = "Core ML predict: " + ns_err(e);
        return false;
      }
      if (f.shape.count != 2 || f.shape[1].intValue != out_ || f.shape[0].intValue < M) {
        err = "Core ML model: unexpected output shape";
        return false;
      }
      out.resize((size_t)M * out_);
      float* o = out.data();
      MLMultiArrayDataType dt = f.dataType;
      int O = out_;
      [f getBytesWithHandler:^(const void* bytes, NSInteger) {
        long rs = f.strides[0].longValue;
        for (long r = 0; r < M; r++)
          for (long c = 0; c < O; c++)
            o[r * O + c] = dt == MLMultiArrayDataTypeFloat16 ? (float)((const _Float16*)bytes)[r * rs + c]
                                                             : ((const float*)bytes)[r * rs + c];
      }];
    }
    return true;
  }

 private:
  bool load(Bucket& b, std::string& err) {
    @autoreleasepool {
      MLModelConfiguration* cfg = [MLModelConfiguration new];
      cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
      if (b.fn) cfg.functionName = b.fn;
      NSError* e = nil;
      b.model = [MLModel modelWithContentsOfURL:url_ configuration:cfg error:&e];
      if (!b.model) err = "Core ML load: " + ns_err(e);
      return b.model != nil;
    }
  }

  Bucket* pick(int tokens) const {
    for (auto& b : buckets_)
      if (b.tokens >= tokens) return const_cast<Bucket*>(&b);
    return nullptr;
  }

  NSURL* url_ = nil;
  std::vector<Bucket> buckets_;
  std::vector<float> pe_;
  std::atomic<uint32_t> loaded_{0};  // bit i: buckets_[i].model is set
  int K_ = 0, D_ = 0, hd_ = 0, merge_ = 2, out_ = 0, side_ = 0;
  float theta_ = 10000.f;
  mutable std::mutex mu_;
};

}  // namespace

std::unique_ptr<VisionANE> VisionANE::open(const std::string& path, const std::string& dir, const Config& c,
                                           std::string& err) {
  auto a = std::make_unique<AneImpl>();
  if (!a->init(path, dir, c, err)) return nullptr;
  return a;
}

}  // namespace fq
