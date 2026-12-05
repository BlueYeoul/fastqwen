#include "vision.h"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <fstream>
#include <sstream>

#include "model.h"

namespace fq {

uint64_t hash_bytes(const void* p, size_t n, uint64_t h) {
  auto b = (const unsigned char*)p;
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

void vision_grid(const float* pe, int side, int D, int gh, int gw, int m, float* pos, uint32_t* rc) {
  auto linspace = [&](int n) {
    std::vector<float> r(n);
    for (int i = 0; i < n; i++) r[i] = n == 1 ? 0.f : (float)i * (side - 1) / (n - 1);
    return r;
  };
  std::vector<float> hy = linspace(gh), wx = linspace(gw);
  int k = 0;
  for (int br = 0; br < gh / m; br++)
    for (int bc = 0; bc < gw / m; bc++)
      for (int r = 0; r < m; r++)
        for (int cc = 0; cc < m; cc++, k++) {
          int y = br * m + r, x = bc * m + cc;
          rc[2 * k] = y;
          rc[2 * k + 1] = x;
          int y0 = (int)hy[y], x0 = (int)wx[x], y1 = std::min(y0 + 1, side - 1), x1 = std::min(x0 + 1, side - 1);
          float dy = hy[y] - y0, dx = wx[x] - x0;
          float w00 = (1 - dy) * (1 - dx), w01 = (1 - dy) * dx, w10 = dy * (1 - dx), w11 = dy * dx;
          const float *a = pe + (size_t)(y0 * side + x0) * D, *b = pe + (size_t)(y0 * side + x1) * D,
                      *c = pe + (size_t)(y1 * side + x0) * D, *d = pe + (size_t)(y1 * side + x1) * D;
          float* o = pos + (size_t)k * D;
          for (int j = 0; j < D; j++) o[j] = w00 * a[j] + w01 * b[j] + w10 * c[j] + w11 * d[j];
        }
}

namespace {

// Qwen2-VL smart_resize: both sides multiples of `f`, pixel count within [lo, hi], aspect ratio kept
void smart_resize(int h, int w, int f, long lo, long hi, int& oh, int& ow) {
  auto rnd = [&](double x) { return std::max<long>(f, (long)std::llround(x / f) * f); };
  long hb = rnd(h), wb = rnd(w);
  if (hb * wb > hi) {
    double beta = std::sqrt((double)h * w / hi);
    hb = std::max<long>(f, (long)std::floor(h / beta / f) * f);
    wb = std::max<long>(f, (long)std::floor(w / beta / f) * f);
  } else if (hb * wb < lo) {
    double beta = std::sqrt((double)lo / ((double)h * w));
    hb = (long)std::ceil(h * beta / f) * f;
    wb = (long)std::ceil(w * beta / f) * f;
  }
  oh = (int)hb;
  ow = (int)wb;
}

bool b64decode(const std::string& in, std::string& out) {
  static int8_t T[256];
  static bool init = false;
  if (!init) {
    std::fill(T, T + 256, -1);
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; i++) T[(unsigned char)a[i]] = (int8_t)i;
    T['-'] = 62;  // url-safe alphabet
    T['_'] = 63;
    init = true;
  }
  out.clear();
  out.reserve(in.size() * 3 / 4);
  uint32_t acc = 0;
  int bits = 0;
  for (unsigned char ch : in) {
    if (ch == '=' ) break;
    if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
    int v = T[ch];
    if (v < 0) return false;
    acc = (acc << 6) | (uint32_t)v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back((char)((acc >> bits) & 0xFF));
    }
  }
  return true;
}

}  // namespace

bool preprocess_image(const std::string& bytes, const Config& c, const ImageOpts& o, ImagePatches& out,
                      std::string& err) {
  @autoreleasepool {
    const int ps = c.vis.patch, m = c.vis.merge, tp = c.vis.temporal, f = ps * m;
    CFDataRef data = CFDataCreate(nullptr, (const UInt8*)bytes.data(), (CFIndex)bytes.size());
    CGImageSourceRef src = data ? CGImageSourceCreateWithData(data, nullptr) : nullptr;
    if (data) CFRelease(data);
    if (!src || CGImageSourceGetCount(src) < 1) {
      if (src) CFRelease(src);
      err = "could not decode the image (unsupported or corrupt data)";
      return false;
    }
    // full-size image with the EXIF orientation applied (transformers' load_image does exif_transpose)
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
    long pw = 0, ph = 0;
    if (props) {
      CFNumberRef nw = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelWidth);
      CFNumberRef nh = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelHeight);
      if (nw) CFNumberGetValue(nw, kCFNumberLongType, &pw);
      if (nh) CFNumberGetValue(nh, kCFNumberLongType, &ph);
      CFRelease(props);
    }
    NSDictionary* opt = @{
      (id)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
      (id)kCGImageSourceCreateThumbnailWithTransform : @YES,
      (id)kCGImageSourceThumbnailMaxPixelSize : @(std::max<long>(std::max(pw, ph), 1)),
      (id)kCGImageSourceShouldCacheImmediately : @YES,
    };
    CGImageRef img = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)opt);
    CFRelease(src);
    if (!img) {
      err = "could not decode the image";
      return false;
    }
    int w = (int)CGImageGetWidth(img), h = (int)CGImageGetHeight(img);
    if (w < 1 || h < 1 || std::max(w, h) > 200 * std::min(w, h)) {
      CGImageRelease(img);
      err = "unsupported image size " + std::to_string(w) + "x" + std::to_string(h) +
            " (aspect ratio must be below 200)";
      return false;
    }
    int oh, ow;
    smart_resize(h, w, f, o.min_pixels, o.max_pixels, oh, ow);
    // resample into an sRGB RGBA8 bitmap; transparent areas become white
    std::vector<uint8_t> px((size_t)oh * ow * 4);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(px.data(), ow, oh, 8, (size_t)ow * 4, cs,
                                             kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(cs);
    if (!ctx) {
      CGImageRelease(img);
      err = "could not allocate the image buffer";
      return false;
    }
    CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
    CGContextFillRect(ctx, CGRectMake(0, 0, ow, oh));
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, ow, oh), img);
    CGContextRelease(ctx);
    CGImageRelease(img);

    // patches: rescale 1/255, normalize (mean 0.5, std 0.5), the frame repeated temporal_patch_size times
    int gh = oh / ps, gw = ow / ps, D = 3 * tp * ps * ps;
    out.gh = gh;
    out.gw = gw;
    out.src_w = w;
    out.src_h = h;
    out.data.assign((size_t)gh * gw * D, 0.f);
    float* dst = out.data.data();
    for (int br = 0; br < gh / m; br++)
      for (int bc = 0; bc < gw / m; bc++)
        for (int ir = 0; ir < m; ir++)
          for (int ic = 0; ic < m; ic++) {
            int row = br * m + ir, col = bc * m + ic;
            for (int ch = 0; ch < 3; ch++)
              for (int t = 0; t < tp; t++)
                for (int y = 0; y < ps; y++) {
                  const uint8_t* s = &px[(((size_t)(row * ps + y)) * ow + (size_t)col * ps) * 4 + ch];
                  for (int x = 0; x < ps; x++) *dst++ = s[x * 4] * (2.0f / 255.0f) - 1.0f;
                }
          }
    return true;
  }
}

bool fetch_image(const std::string& url, std::string& bytes, std::string& err, bool allow_remote, bool allow_files) {
  const size_t kMax = (size_t)64 << 20;
  if (url.rfind("data:", 0) == 0) {
    size_t comma = url.find(',');
    if (comma == std::string::npos) { err = "malformed data URL"; return false; }
    std::string meta = url.substr(5, comma - 5);
    if (meta.find(";base64") == std::string::npos) { err = "data URL must be base64-encoded"; return false; }
    if (!b64decode(url.substr(comma + 1), bytes)) { err = "invalid base64 in data URL"; return false; }
    return true;
  }
  if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
    if (!allow_remote) { err = "image URLs are disabled on this server (send a data: URL)"; return false; }
    @autoreleasepool {
      NSURL* u = [NSURL URLWithString:[NSString stringWithUTF8String:url.c_str()]];
      if (!u) { err = "invalid image URL"; return false; }
      NSURLSessionConfiguration* cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
      cfg.timeoutIntervalForRequest = 20;
      cfg.timeoutIntervalForResource = 60;
      NSURLSession* session = [NSURLSession sessionWithConfiguration:cfg];
      dispatch_semaphore_t done = dispatch_semaphore_create(0);
      __block NSData* body = nil;
      __block NSString* fail = nil;
      __block long status = 0;
      NSURLSessionDataTask* task =
          [session dataTaskWithURL:u
                 completionHandler:^(NSData* d, NSURLResponse* r, NSError* e) {
                   if (e) fail = e.localizedDescription;
                   else {
                     body = d;
                     if ([r isKindOfClass:[NSHTTPURLResponse class]]) status = ((NSHTTPURLResponse*)r).statusCode;
                   }
                   dispatch_semaphore_signal(done);
                 }];
      [task resume];
      dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
      [session finishTasksAndInvalidate];
      if (fail) { err = std::string("image download failed: ") + fail.UTF8String; return false; }
      if (status >= 400) { err = "image download failed: HTTP " + std::to_string(status); return false; }
      if (!body || body.length == 0) { err = "image download returned no data"; return false; }
      if (body.length > kMax) { err = "image is too large (> 64 MB)"; return false; }
      bytes.assign((const char*)body.bytes, body.length);
      return true;
    }
  }
  std::string path = url.rfind("file://", 0) == 0 ? url.substr(7) : url;
  if (!allow_files) { err = "unsupported image URL (expected a data: or http(s): URL)"; return false; }
  std::ifstream fs(path, std::ios::binary);
  if (!fs) { err = "cannot open image file " + path; return false; }
  std::ostringstream ss;
  ss << fs.rdbuf();
  bytes = ss.str();
  if (bytes.empty()) { err = "empty image file " + path; return false; }
  return true;
}

const ImageEntry* ImageStore::find(uint64_t key) {
  std::lock_guard<std::mutex> g(mu_);
  auto it = byKey_.find(key);
  if (it == byKey_.end()) return nullptr;
  ImageEntry& e = byBase_.at(it->second);
  e.epoch = epoch_;
  e.stamp = ++clock_;
  return &e;
}

const ImageEntry& ImageStore::add(uint64_t key, int gh, int gw, std::vector<float> feat) {
  std::lock_guard<std::mutex> g(mu_);
  int n = gh * gw;
  // base from the content hash; on overlap with another image move past it (a different image never shares ids
  // with one still in the store)
  const long range = (long)INT_MAX - vocab_ - (1L << 22);
  long base = vocab_ + (long)((key >> 1) % (uint64_t)range);
  for (int tries = 0; tries < 64; tries++) {
    auto it = byBase_.upper_bound((int)(base + n - 1));
    bool clash = false;
    if (it != byBase_.begin()) {
      auto p = std::prev(it);
      if (p->second.base + p->second.n > base) { clash = true; base = p->second.base + p->second.n; }
    }
    if (!clash) break;
    if (base + n >= INT_MAX) base = vocab_;
  }
  ImageEntry e;
  e.key = key;
  e.base = (int)base;
  e.n = n;
  e.gh = gh;
  e.gw = gw;
  e.feat = std::move(feat);
  e.epoch = epoch_;
  e.stamp = ++clock_;
  bytes_ += e.feat.size() * sizeof(float);
  int b = e.base;
  byKey_[key] = b;
  byBase_[b] = std::move(e);
  ImageEntry& ref = byBase_[b];
  // evict least recently used images of earlier requests beyond the capacity
  while (bytes_ > cap_) {
    auto victim = byBase_.end();
    for (auto it = byBase_.begin(); it != byBase_.end(); ++it)
      if (it->second.epoch != epoch_ && (victim == byBase_.end() || it->second.stamp < victim->second.stamp))
        victim = it;
    if (victim == byBase_.end()) break;
    bytes_ -= victim->second.feat.size() * sizeof(float);
    byKey_.erase(victim->second.key);
    byBase_.erase(victim);
  }
  return ref;
}

const ImageEntry* ImageStore::lookup(int id, int* k) const {
  if (id < vocab_) return nullptr;
  std::lock_guard<std::mutex> g(mu_);
  auto it = byBase_.upper_bound(id);
  if (it == byBase_.begin()) return nullptr;
  const ImageEntry& e = std::prev(it)->second;
  if (id >= e.base + e.n) return nullptr;
  if (k) *k = id - e.base;
  return &e;
}

}  // namespace fq
