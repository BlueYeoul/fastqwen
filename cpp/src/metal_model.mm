// Metal backend for the C++ engine. Mirrors swift/Sources/FastQwenKit/Model.swift kernel-for-kernel and uses the
// shared shader source metal/kernels.metal (embedded at build time as kMetalSource).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_model.h"

#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <deque>
#include <future>
#include <sys/mount.h>
#include <sys/stat.h>
#include <map>
#include <tuple>
#include <unordered_map>

#include "iopool.h"
#include "kernels_metal_src.h"  // generated: static const char* kMetalSource
#include "vision.h"

namespace fq {
namespace {

// argument structs: layout mirrors the MSL structs (all 4-byte fields)
struct GemvArgs { uint32_t rows, cols, scols, T, ystride, xstride; };
struct GemmArgs { uint32_t T, R, K, scols, isfp8; };
struct MoeArgs { uint32_t hidden, inter, K, gscols, dscols, accum, T; };
struct HcArgs { uint32_t hs, hc; float eps; uint32_t nd, ni, dfp8, dscols, ifp8, iscols, ncols; };
struct HcUpArgs { uint32_t hs, hc, K, fp8, scols; };
struct DnArgs { uint32_t T, C, nk, nv, dk, dv, vd; float eps; };
struct AttnArgs {
  uint32_t T, pos0, nh, nkv, hd, rot;
  float theta, eps;
  uint32_t ih, id, G, gbudget, maxsel;
  uint32_t ms1, ms2;  // interleaved M-RoPE: frequencies of the H and W sections
};
struct VisArgs { uint32_t N, Np, nh, hd; float theta, scale; };
struct ExpertPtrs { uint64_t g, gs, u, us, d, ds; };

struct Lin {
  bool fp8 = false;
  int rows = 0, cols = 0;
  id<MTLBuffer> w = nil;
  size_t wOff = 0;
  id<MTLBuffer> s = nil;
  size_t sOff = 0;
  int scols = 0;
  size_t bytes() const { return (size_t)rows * cols * (fp8 ? 1 : 2); }
};
struct GRes { id<MTLBuffer> norm; Lin down, up, inject; bool hasInject = false; };
struct LinW { Lin qkv, z, b, a, out; id<MTLBuffer> convW, negA, dtb, normW; };
struct AttW { Lin q, k, v, o, idx; id<MTLBuffer> qn, kn, iqn, ikn; };
struct MoW {
  Lin router;
  std::vector<Lin> gate, up, down;
  Lin shGate, shUp, shDown, shG;
  id<MTLBuffer> table;
};
struct PleW {
  std::vector<const uint8_t*> shards;
  int64_t shardRows = 0;
  int rowDim = 0;
  float scale = 1;
  std::vector<int64_t> mult, sizes, offsets;
  Lin key, value;
  id<MTLBuffer> normKey, normQuery, normConv, convW;
};
struct LayW {
  GRes attnHC, mlpHC;
  bool full = false;
  LinW lin;
  AttW att;
  MoW moe;
  std::unique_ptr<PleW> ple;
};
struct VisBlock {
  Lin qkv, proj, fc1, fc2;
  id<MTLBuffer> n1w, n1b, n2w, n2b, qkvb, projb, fc1b, fc2b;
};
struct VisW {
  Lin patch, m1, m2;
  id<MTLBuffer> patchb, mnw, mnb, m1b, m2b;
  std::vector<float> pos;  // [n_pos][hidden] learned position grid (interpolated on the CPU per image)
  std::vector<VisBlock> blocks;
};

// Concurrent-dispatch encoder: every dispatch is preceded by a buffer barrier (serial semantics) except inside a
// group, where independent dispatches (e.g. q/k/v projections reading the same input) may overlap on the GPU.
struct Enc {
  id<MTLComputeCommandEncoder> e;
  const std::unordered_map<std::string, id<MTLComputePipelineState>>* psos;
  mutable bool inGroup = false, needBarrier = false;
  void group() const { inGroup = true; needBarrier = true; }
  void end() const { inGroup = false; }
  void sync() const {
    if (!inGroup || needBarrier) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; needBarrier = false; }
  }
  void buf(id<MTLBuffer> b, size_t off, int i) const { [e setBuffer:b offset:off atIndex:i]; }
  void u32(long v, int i) const { uint32_t x = (uint32_t)v; [e setBytes:&x length:4 atIndex:i]; }
  void f32(float v, int i) const { [e setBytes:&v length:4 atIndex:i]; }
  template <class T> void bytes(const T& v, int i) const { [e setBytes:&v length:sizeof(T) atIndex:i]; }
  id<MTLComputePipelineState> pso(const char* n) const {
    auto it = psos->find(n);
    FQ_CHECK(it != psos->end(), "missing kernel %s\n", n);
    return it->second;
  }
  void run(const char* n, long groups, long threads) const {
    sync();
    [e setComputePipelineState:pso(n)];
    [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  }
  void run2(const char* n, long gx, long gy, long threads) const {
    sync();
    [e setComputePipelineState:pso(n)];
    [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  }
  void elems(const char* n, long count) const { run(n, (count + 255) / 256, 256); }
};

class MetalModel : public Engine {
 public:
  MetalModel(const std::string& dir, const Options& opt);
  const Config& cfg() const override { return c_; }
  void reset() override;
  void recover() override;
  void forward(const int* ids, int T, std::vector<float>& logits, bool all_logits) override {
    run(ids, T, logits, all_logits, true);
  }
  bool has_mtp() const override { return mtpOn_; }
  bool has_vision() const override { return vis_ != nullptr; }
  bool encode_image(const float* patches, int gh, int gw, std::vector<float>& out) override;
  void set_image_store(const ImageStore* s) override { store_ = s; }
  int mtp_draft(const int* toks, int n, int* drafts = nullptr, int k = 1, float p_min = 0.f,
                int* n_drafts = nullptr) override;
  std::vector<float> probTmp_;
  void spec_forward(const int* ids, int T, std::vector<float>& logits) override;
  void spec_reject(int keep = 1) override;
  const std::vector<int>& tokens() const override { return hist_; }
  int snapshot_slots() const override { return opt_.snapshots; }
  int lanes() const override { return opt_.lanes; }
  int lane() const override { return lane_; }
  void set_lane(int l) override;
  const std::vector<int>& lane_tokens(int l) const override {
    static const std::vector<int> none;
    return l == lane_ ? hist_ : l >= 0 && l < (int)laneHist_.size() ? laneHist_[l] : none;
  }
  bool save_snapshot(int slot) override;
  bool restore_snapshot(int slot) override;
  int max_context() const override { return opt_.max_context; }
  MemInfo mem_info(bool residency = false) const override;
  void prefetch(const int* ids, int T, int n_before) override;

 private:
  id<MTLBuffer> fb(size_t nfloats) {
    allocd_ += std::max<size_t>(nfloats * 4, 16);
    return [dev_ newBufferWithLength:std::max<size_t>(nfloats * 4, 16) options:MTLResourceStorageModeShared];
  }
  // zero-filled on demand: anonymous virtual memory wrapped without copy, so pages are committed only where
  // written (attention caches sized for the full context and all lanes)
  id<MTLBuffer> lazyBuf(size_t bytes) {
    size_t pg = (size_t)getpagesize();
    bytes = (std::max<size_t>(bytes, 16) + pg - 1) / pg * pg;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    FQ_CHECK(p != MAP_FAILED, "mmap of %zu bytes failed\n", bytes);
    id<MTLBuffer> b = [dev_ newBufferWithBytesNoCopy:p length:bytes options:MTLResourceStorageModeShared
                                          deallocator:^(void* q, NSUInteger n) { munmap(q, n); }];
    FQ_CHECK(b, "newBufferWithBytesNoCopy failed (%zu bytes)\n", bytes);
    lazyBytes_ += bytes;
    return b;
  }
  size_t lazyBytes_ = 0;
  id<MTLBuffer> fbuf(const std::vector<float>& a) {
    allocd_ += std::max<size_t>(a.size() * 4, 4);
    return [dev_ newBufferWithBytes:a.data() length:std::max<size_t>(a.size() * 4, 4) options:MTLResourceStorageModeShared];
  }
  std::vector<float> floats(const std::string& name, float add = 0);
  std::vector<int64_t> int64s(const std::string& name);
  id<MTLBuffer> vec(const std::string& name, float add = 0) { return fbuf(floats(name, add)); }
  Lin lin(const std::string& name);
  GRes gres(const std::string& pre, bool combine);
  void loadLayer(LayW& w, const std::string& pre, bool full, bool withPle);
  void quantizeDense(DenseFP8 mode);
  size_t denseBytesPerToken() const;
  Enc begin(__strong id<MTLCommandBuffer>& cb);
  Enc encoderOn(id<MTLCommandBuffer> cb);  // a new encoder (with the weight residency) on an open command buffer

  void linear(const Enc& e, const Lin& L, id<MTLBuffer> x, size_t xOff, id<MTLBuffer> y, size_t yOff, int T);
  void rmsGroup(const Enc& e, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> out, int rows, int gsize, int groups,
                size_t xOff = 0);
  void run(const int* ids, int T, std::vector<float>& logits, bool all_logits, bool mtpFeed);
  // token as the model sees it: image tokens carry virtual ids (>= vocab) in hist_, see ImageStore
  int realTok(int id) const { return id >= c_.vocab ? c_.image_token : id; }
  // (T, H, W) rope positions for cache rows [pos0, pos0+T) from hist_, plus text continuation past them
  void fillRope(int pos0, int T);
  void loadVision();
  std::unique_ptr<VisW> vis_;
  const ImageStore* store_ = nullptr;
  id<MTLBuffer> ropeBuf_, bOvr, bOvrRows;
  size_t ropeOff() const { return (size_t)lane_ * (opt_.max_context + 16) * 12; }
  // embOff: byte offset in bEmb_ of the T staged embedding rows of the next tokens
  void mtpLayer(__strong id<MTLCommandBuffer>& cb, Enc& e, id<MTLBuffer> hbuf, int hrow0, int T, size_t embOff,
                int pos0);
  void applyRestore(const Enc& e);
  void gatedResidual(const Enc& e, const GRes& g, size_t Hoff, int T);
  void inject(const Enc& e, int T);
  void deltanet(const Enc& e, int l, int T);
  void attention(const Enc& e, int l, int T, int pos0);
  void sharedExpert(const Enc& e, const MoW& m, int T, bool withRouter);
  void moeDecode(__strong id<MTLCommandBuffer>& cb, Enc& e, const MoW& m, int T);
  void moePrefill(__strong id<MTLCommandBuffer>& cb, Enc& e, const MoW& m, int T);
  void ple(const Enc& e, int l, const PleW& p, int T);
  // n-gram table rows (T x (ngram_size-1)*heads_per_ngram) for positions [pos0, pos0+T) of tok[]; tok[i] for i < 0 is
  // treated as before the sequence start
  void pleRows(const PleW& p, const int* tok, int pos0, int T, int64_t* rows) const;
  const uint8_t* pleSrc(const PleW& p, int64_t row) const {
    return p.shards[row / p.shardRows] + (row % p.shardRows) * p.rowDim;
  }
  const PleW* pleW_ = nullptr;
  std::vector<int64_t> pleRowBuf_;
  // reads of the mmap'd n-gram tables (17.9 GB, mostly not resident): many in flight at once
  std::unique_ptr<IoPool> io_ = std::make_unique<IoPool>(getenv("FQ_PLE_IO") ? std::max(0, atoi(getenv("FQ_PLE_IO"))) : 32);

  Config c_;
  Options opt_;
  std::unique_ptr<SafeTensors> st_;
  id<MTLDevice> dev_;
  id<MTLCommandQueue> q_;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos_;
  // no-copy GPU views of the mmap'd shards, created only for shards holding GPU-used tensors (the 20 GB n-gram
  // table is read by the CPU only, so its shards are never made GPU-resident)
  std::vector<id<MTLBuffer>> fileBufs_, gpuBufs_, owned_;
  // after load: GPU views of only the live parts of each shard (compactWeights); [lo, hi) are file offsets
  struct Seg { size_t lo, hi; id<MTLBuffer> buf; };
  std::vector<std::vector<Seg>> segs_;
  template <class F> void forEachLin(F&& f);
  void compactWeights();
  // expert cache (--expert-cache GB): the weights of the routed experts are not mapped for the GPU; they live in a pool
  // of fixed-size slots, read from the shards (pread, bypassing the page cache) when the router picks an expert that is
  // not in the pool. Their block scales (768 bytes per expert) are all kept in memory.
  bool xc_ = false;
  bool xcPredict_ = !getenv("FQ_XC_NO_PREDICT");
  size_t xcStride_ = 0, xcRel_[3] = {}, xcLen_[3] = {}, xcSLen_[3] = {};  // gate, up, down weights / scales
  int xcSlots_ = 0, xcPerBuf_ = 0, xcFilled_ = 0;
  std::vector<id<MTLBuffer>> xcBufs_;
  id<MTLBuffer> xcScales_;
  struct ExpSrc { int file[3]; size_t off[3]; };
  std::vector<ExpSrc> xcSrc_;            // [layer * E + expert]
  std::vector<int> xcSlotOf_, xcOwner_;  // key -> slot (-1: not cached), slot -> key (-1: free)
  std::vector<uint64_t> xcTick_;         // slot -> stamp of the last MoE call that used it
  uint64_t xcStamp_ = 0;
  std::vector<int> xcFd_, xcMiss_, xcCand_;
  long xcHits_ = 0, xcLoads_ = 0;
  double xcLoadT_ = 0;
  // the expert weights copied once into one file of slot-sized records on a fast disk (--expert-cache-dir): one
  // aligned read per expert instead of reads scattered over the shards (that may sit on a slow external disk)
  int xcFileFd_ = -1;
  std::string xcFilePath_;
  void xcOpenFile(const std::string& dir);
  void xcRead(int key, int part, uint8_t* dst);  // part 0..2 of expert `key`
  void xcReadSrc(const ExpSrc& src, int part, uint8_t* dst);  // from the shards
  // prefill: the experts of the next MoE layer, read in the background while the GPU runs this one
  std::unique_ptr<IoPool> xcIo_;
  std::future<void> xcPf_;
  std::vector<int> xcPfKeys_;
  long xcPfLoads_ = 0;
  // assigns slots to `keys` (slotOf must be -2 for them): free slots first, then by recency (LRU, or MRU when mru);
  // slots with tick >= protect are not taken; the new slots get tick `st`
  void xcAssign(const std::vector<int>& keys, uint64_t protect, uint64_t st, bool mru);
  void xcPrefetch(int layer, uint64_t protect);
  void xcPrefetchIds(int layer, const int* ids, int n);
  int xcPredictEnc(const Enc& e, int T);
  void xcLaunch(uint64_t protect, bool mru);  // assign slots to xcPfKeys_ and read them in the background
  id<MTLBuffer> bLogitsP, bIdsP, bWtsP;     // predicted top-k of the next MoE layer (decode)
  long xcPredHit_ = 0;                      // lookups served by a predicted prefetch
  // pinned layers: all 256 experts kept (never evicted); once complete, the layer's MoE runs without the CPU round trip.
  // Chosen once from the decode misses per layer after a warm-up; as many as leave >= half a layer's experts per
  // other layer to the LRU part of the pool (FQ_XC_PIN=N overrides the count).
  static constexpr uint64_t kPinned = ~0ull;
  std::vector<uint8_t> xcPin_;
  std::vector<int> xcCnt_;        // layer -> experts resident
  std::vector<double> xcMissL_;   // layer -> decode misses during the warm-up
  long xcDecCalls_ = 0;
  int xcPinF_ = 0;
  bool xcPinChosen_ = false;
  void xcChoosePins();
  void xcAddFill(int max);        // append missing experts of incomplete pinned layers to xcPfKeys_
  bool xcSyncFree(int layer) {    // pinned and complete (and no read of it in flight)
    if (!xc_ || layer >= (int)xcPin_.size() || !xcPin_[layer] || xcCnt_[layer] < c_.n_experts) return false;
    xcWaitPrefetch();
    return true;
  }
  std::vector<uint8_t> xcPred_;             // slot -> filled by a prediction, not used yet
  void xcWaitPrefetch() {
    if (!xcPf_.valid()) return;
    double t0 = now_s();
    xcPf_.get();
    xcLoadT_ += now_s() - t0;
  }
  void initExpertCache(double gb, const std::string& dir);
  // makes the experts in ids[0..n) (values >= n_experts ignored) of MoE layer `layer` resident and points the layer's
  // expert table and Lins at their slots; call with no GPU work in flight
  void ensureExperts(int layer, const int* ids, int n);
  // After the GPU top-k of an MoE layer: the GPU signals xcEv_, the CPU (in wait()) loads the picked experts of the
  // layer (bIds, n entries) and signals back, and the GPU goes on, all inside one command buffer (no commit/wait
  // round trip per layer).
  id<MTLSharedEvent> xcEv_;
  uint64_t xcEvV_ = 0;
  struct XcReq { uint64_t sig, resume; int layer, n, pn; };  // pn: predicted next-layer picks in bIdsP
  std::deque<XcReq> xcReq_;
  void xcSync(__strong id<MTLCommandBuffer>& cb, Enc& e, int n, int pn = 0) {
    [e.e endEncoding];
    uint64_t sig = ++xcEvV_, res = ++xcEvV_;
    [cb encodeSignalEvent:xcEv_ value:sig];
    [cb encodeWaitForEvent:xcEv_ value:res];
    xcReq_.push_back({sig, res, moeLayer_, n, pn});
    e = encoderOn(cb);
  }
  // serve the expert requests of the committed command buffer cb (FIFO), until done or cb ends without reaching one
  double xcSpinT_ = 0, xcSrvT_ = 0;
  long xcNSync_ = 0;
  void xcServe(id<MTLCommandBuffer> cb) {
    while (!xcReq_.empty()) {
      XcReq r = xcReq_.front();
      double t0 = now_s();
      while (xcEv_.signaledValue < r.sig && cb.status < MTLCommandBufferStatusCompleted) {}
      if (xcEv_.signaledValue < r.sig) { xcReq_.clear(); return; }  // failed before reaching it
      double t1 = now_s();
      xcReq_.pop_front();
      ensureExperts(r.layer, (const int*)bIds.contents, r.n);
      xcEv_.signaledValue = r.resume;
      xcSpinT_ += t1 - t0; xcSrvT_ += now_s() - t1; xcNSync_++;
      // the next layer's router applied to this layer's input: start reading its likely picks, while the GPU runs
      // this layer's experts (it only evicts slots older than this layer's and points entries of other layers)
      if (r.pn) xcPrefetchIds(r.layer + 1, (const int*)bIdsP.contents, r.pn);
    }
  }
  void xcPoint(int layer, int e, int slot);
  std::vector<std::pair<int, std::pair<size_t, size_t>>> deadRanges_;  // requantized sources: (file, [lo, hi))
  size_t allocd_ = 0;  // bytes of all buffers this engine allocated (excludes the no-copy shard views)
  id<MTLBuffer> fileBuf(int file) {
    if (!fileBufs_[file]) {
      auto& f = st_->files()[file];
      fileBufs_[file] = [dev_ newBufferWithBytesNoCopy:f.base length:f.mapped options:MTLResourceStorageModeShared
                                            deallocator:nil];
      FQ_CHECK(fileBufs_[file], "newBufferWithBytesNoCopy failed for %s\n", f.path.c_str());
      gpuBufs_.push_back(fileBufs_[file]);
    }
    return fileBufs_[file];
  }
  std::vector<LayW> L_;
  // token embeddings: the BF16 table stays in the CPU mapping; the rows a pass needs are copied into bEmb_
  // (region 0: main chunk, max_chunk rows; region 1: MTP rows, kFusedT rows) and read through the identity bIota_
  const uint16_t* embedHost_ = nullptr;
  id<MTLBuffer> bEmb_, bIota_;
  size_t stageEmbed(const uint32_t* tok, int n, int region) {
    size_t hs = c_.hidden, row = hs * 2, base = region ? (size_t)opt_.max_chunk * row : 0;
    FQ_CHECK(n <= (region ? kFusedT : opt_.max_chunk), "stageEmbed: %d rows\n", n);
    auto dst = (uint8_t*)bEmb_.contents + base;
    for (int i = 0; i < n; i++) memcpy(dst + (size_t)i * row, embedHost_ + (size_t)tok[i] * hs, row);
    return base;
  }
  Lin lmHead_;
  GRes finalMix_;

  id<MTLBuffer> bH, bHn, bM, bA, bMixed, bY, bZ, bQKV, bDZ, bDB, bDA, bCore, bQG, bK, bV, bQ, bGate, bIQK, bIQ, bAttn,
      bSel, bCnt, bSC, bLogitsE, bIds, bWts, bMoeH, bSG, bSU, bSGate, bXe, bGe, bUe, bDe, bIdxE, bWE, bPosE, bTilesE, bMoeHG, bMoeD, bPleE, bPleKey,
      bPleVal, bPleQn, bPleGV, bPleGVN, bTok, bLogits;
  std::vector<id<MTLBuffer>> linConv_, linS_, kCache_, vCache_, ikCache_, kcCache_, pleConv_;
  std::vector<int> hist_;
  id<MTLBuffer> bR, bAttnPart;
  // MTP: head weights, main-model final H rows ([row 0] = H of the token before the chunk), rollback checkpoints
  bool mtpOn_ = false;
  Lin fcEmb_, fcHid_;
  id<MTLBuffer> normEmb_, normHid_, bHmIn, bMtpTok;
  GRes mtpMix_;
  std::vector<id<MTLBuffer>> linSck_, linConvCk_, pleConvCk_;
  uint32_t ck_ = 0xFFFFFFFFu;  // first checkpoint step for the recurrent states (spec_forward), none otherwise
  int ckDepth_ = 1;            // checkpoints per spec_forward (= max drafts): states after steps 0..T-2
  int pendingRestore_ = -1;    // checkpoint index to copy back into the live states at the next GPU pass
  id<MTLBuffer> bMtpH;         // chained drafting: MTP output state fed back as the next row's hidden input
  int hlastRow_ = 0, mtpRow_ = 0, mtpPos_ = 0, specT_ = 0;
  // prefix-cache snapshots: recurrent states of the main layers + the last final-H row (MTP) at hist.size()
  int lane_ = 0;
  std::vector<std::vector<int>> laneHist_;  // tokens cached in the other lanes
  // byte offsets of the current lane in the attention caches
  size_t kvOff() const { return (size_t)lane_ * opt_.max_context * c_.n_kv * c_.head_dim * 2; }
  size_t ikOff() const { return (size_t)lane_ * opt_.max_context * c_.idx_dim * 4; }
  size_t kcOff() const { return (size_t)lane_ * maxGroups_ * c_.idx_dim * 4; }
  struct Snap {
    std::vector<id<MTLBuffer>> linS, linConv, ple;
    id<MTLBuffer> H;
    std::vector<int> hist;
    int lane = 0;
    bool valid = false;
  };
  std::vector<Snap> snaps_;
  bool mtpEval_ = getenv("FQ_MTP_EVAL") != nullptr;
  bool timing_ = getenv("FQ_TIMING") != nullptr;
  // FQ_PLE_STAT=1: time spent gathering n-gram rows on the CPU (incl. page faults from the mmap'd tables)
  bool pleStat_ = getenv("FQ_PLE_STAT") != nullptr;
  double pleDecT_ = 0, plePreT_ = 0;
  long pleDecTok_ = 0, plePreTok_ = 0, pleDecFlt_ = 0, plePreFlt_ = 0;
  double tGpu_ = 0, tWall_ = 0, tEnc_ = 0, tLoad_ = 0;
  long nLoad_ = 0, nLoadRun_ = 0;
  long nRun_ = 0;
  int draftVocab_ = 0;
  int evalN_ = 0, evalJ0_ = 0;
  long evalHit_ = 0, evalTot_ = 0;
  static constexpr int kSplitT = 16, kMaxSplit = 32;
  // chunks up to this many tokens run the MoE through the batched per-(token, expert) kernels with GPU routing;
  // larger chunks group tokens by expert (CPU routing, one sync per layer, per-expert GEMMs)
  static constexpr int kMoeDecMax = 64;
  // multi-token fused hyper-connection kernels (per-token grid rows) up to this many tokens; speculative verify
  // chunks stay below 8 so every projection runs the per-token GEMV path (bit-identical to single-token decode)
  static constexpr int kFusedT = 8;
  // FQ_EXPERT_LOG=FILE: append the routing of every CPU-routed MoE call (with FQ_MOE_DEC_T=0 that is all of them):
  // per call int32 layer, int32 T, then T x top_k uint8 expert ids and T x top_k float32 weights
  FILE* expLog_ = getenv("FQ_EXPERT_LOG") ? fopen(getenv("FQ_EXPERT_LOG"), "ab") : nullptr;
  int moeLayer_ = 0;
  std::vector<int> logIds_;
  std::vector<float> logW_;
  int moeDecT_ = std::min(kMoeDecMax, getenv("FQ_MOE_DEC_T") ? atoi(getenv("FQ_MOE_DEC_T")) : kMoeDecMax);
  bool gqa_ = false;  // GQA-shared attention kernel (head_dim 256 or 128, <= 8 query heads per kv head)
  int hcPart_ = 0;
  std::string benchOnly_;
  int attnSkip_ = getenv("FQ_ATTN_SKIP") ? atoi(getenv("FQ_ATTN_SKIP")) : 0;  // timing only (FQ_ATTN_SKIP): 1 = skip qsa_score, 2 = skip qsa_select, 4 = skip attn_fwd
  static constexpr int kScoreRows = 1024;  // QSA score scratch rows (queries per score/select sub-batch)
  bool fuse_ = getenv("FQ_NOFUSE") == nullptr;
  static bool off(const char* k) {  // FQ_FUSE_OFF=hc,slot,dn,gqa: disable single fused paths (debug)
    const char* v = getenv("FQ_FUSE_OFF");
    return v && strstr(v, k);
  }
  bool sharedSlot_ = false;  // shared expert runs as routed slot K (needs FP8 shared weights, same inter size)
  // FQ_PROF=1: split decode into one command buffer per stage and accumulate GPU time per stage
  bool prof_ = getenv("FQ_PROF") != nullptr;
  bool gemmTc_ = false;
  bool moeGrouped_ = false;
  bool attnMma_ = !(getenv("FQ_ATTN_MMA") && atoi(getenv("FQ_ATTN_MMA")) == 0);  // simdgroup-matrix prefill attention
  bool dnChunk_ = !(getenv("FQ_DN_CHUNK") && atoi(getenv("FQ_DN_CHUNK")) == 0);  // chunked DeltaNet prefill
  int moePassRows_ = 0;  // rows of D per down-projection pass (grouped MoE prefill)
  static constexpr int kMoePassMin = 1024;  // MoE prefill as 3 grouped tensor-op dispatches (FQ_MOE_GROUPED=0: per-expert GEMMs)  // tensor-op prefill GEMM available and not disabled (FQ_GEMM_TC=0)
  // FQ_PROF=prefill: wall time per stage of prefill chunks (T > kFusedT), incl. CPU work and inner syncs; per token
  bool profPre_ = prof_ && std::string(getenv("FQ_PROF")) == "prefill";
  std::map<std::string, double> profT_;
  int profN_ = 0;
  double profLast_ = 0;
  // wait for a command buffer; a failure (e.g. the GPU could not make its memory resident) throws GpuError.
  // FQ_FAIL_GPU=N[,M...] (debug) fails the N-th (M-th, ...) command buffer waited for, to test the recovery path.
  std::vector<long> failAt_ = [] {
    std::vector<long> v;
    if (const char* f = getenv("FQ_FAIL_GPU"))
      for (const char* p = f; *p;) {
        v.push_back(strtol(p, (char**)&p, 10));
        if (*p == ',') p++; else break;
      }
    return v;
  }();
  long nWait_ = 0;
  void wait(id<MTLCommandBuffer> cb) {
    if (!xcReq_.empty()) xcServe(cb);
    [cb waitUntilCompleted];
    nWait_++;
    bool inject = std::find(failAt_.begin(), failAt_.end(), nWait_) != failAt_.end();
    if (cb.error || inject)
      throw GpuError(inject ? "injected failure (FQ_FAIL_GPU)" : cb.error.localizedDescription.UTF8String);
  }
  void split(__strong id<MTLCommandBuffer>& cb, Enc& e, const char* name) {
    [e.e endEncoding];
    [cb commit];
    wait(cb);
    if (profPre_) {
      double t = now_s();
      profT_[name] += t - profLast_;
      profLast_ = t;
    } else {
      profT_[name] += cb.GPUEndTime - cb.GPUStartTime;
    }
    e = begin(cb);
  }
 public:
  // FQ_BENCH_LAYERS=N: GPU time of N decode layers (cycling the model's layers) in one command buffer.
  void benchLayers(int N) {
    const Config& c = c_;
    double best = 1e9;
    for (int rep = 0; rep < 6; rep++) {
      id<MTLCommandBuffer> cb;
      Enc e = begin(cb);
      int pos0 = (int)hist_.size() - 1;
      for (int i = 0; i < N; i++) {
        int l = i % c.n_layers;
        const LayW& L = L_[l];
        const std::string& only = benchOnly_;
        bool all = only.empty();
        if (all || only == "hc") gatedResidual(e, L.attnHC, 0, 1);
        if (all || only == "mix") { if (L.full) attention(e, l, 1, pos0); else deltanet(e, l, 1); }
        if (only == "dn") { if (!L.full) deltanet(e, l, 1); }
        if (only == "dnproj" && !L.full) {
          const LinW& w = L.lin;
          e.group();
          linear(e, w.qkv, bMixed, 0, bQKV, 0, 1); linear(e, w.z, bMixed, 0, bDZ, 0, 1);
          linear(e, w.b, bMixed, 0, bDB, 0, 1); linear(e, w.a, bMixed, 0, bDA, 0, 1);
          e.end();
          linear(e, w.out, bCore, 0, bY, 0, 1);
        }
        if (only == "hcdown" || only == "hcup") {
          hcPart_ = only == "hcdown" ? 1 : 2;
          gatedResidual(e, L.attnHC, 0, 1); gatedResidual(e, L.mlpHC, 0, 1);
          hcPart_ = 0;
        }
        if (only == "moeexp") {
          MoeArgs a{(uint32_t)c.hidden, (uint32_t)c.moe_inter, (uint32_t)c.top_k + 1, (uint32_t)L.moe.gate[0].scols,
                    (uint32_t)L.moe.down[0].scols, 0, 1};
          e.buf(L.moe.table, 0, 0); e.buf(bIds, 0, 1); e.buf(bMixed, 0, 2); e.buf(bMoeH, 0, 3); e.bytes(a, 4);
          e.run("moe_gate_up", (a.K * c.moe_inter + 7) / 8, 256);
          e.buf(L.moe.table, 0, 0); e.buf(bIds, 0, 1); e.buf(bWts, 0, 2); e.buf(bMoeH, 0, 3); e.buf(bY, 0, 4); e.bytes(a, 5);
          e.run("moe_down", (c.hidden + 7) / 8, 256);
        }
        if (only == "moegu") {
          MoeArgs a{(uint32_t)c.hidden, (uint32_t)c.moe_inter, (uint32_t)c.top_k + 1, (uint32_t)L.moe.gate[0].scols,
                    (uint32_t)L.moe.down[0].scols, 0, 1};
          e.buf(L.moe.table, 0, 0); e.buf(bIds, 0, 1); e.buf(bMixed, 0, 2); e.buf(bMoeH, 0, 3); e.bytes(a, 4);
          e.run("moe_gate_up", (a.K * c.moe_inter + 7) / 8, 256);
        }
        if (only == "router") { linear(e, L.moe.router, bMixed, 0, bLogitsE, 0, 1); }
        if (only.rfind("attn", 0) == 0 && L.full) {
          attnSkip_ = only.size() > 4 ? atoi(only.c_str() + 4) : 0;
          attention(e, l, 1, pos0);
          attnSkip_ = 0;
        }
        if (only == "lm") linear(e, lmHead_, bMixed, 0, bLogits, 0, 1);
        if (all || only == "inj") inject(e, 1);
        if (all || only == "hc") gatedResidual(e, L.mlpHC, 0, 1);
        if (all || only == "moe") { moeLayer_ = l; moeDecode(cb, e, L.moe, 1); }
        if (all || only == "inj") inject(e, 1);
      }
      [e.e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (rep > 0) best = std::min(best, cb.GPUEndTime - cb.GPUStartTime);
    }
    fprintf(stderr, "[bench] %-8s %d decode layers: %.3f ms total, %.1f us/layer (min of 5)\n", benchOnly_.c_str(), N, best * 1e3, best / N * 1e6);
  }
  ~MetalModel() override {
    if (xcPf_.valid()) xcPf_.wait();
    if (xcFileFd_ >= 0) close(xcFileFd_);
    for (int fd : xcFd_) close(fd);
    io_.reset();  // background prefetch reads the mmap'd tables
    if (const char* b = getenv("FQ_BENCH_LAYERS")) {
      std::string list = getenv("FQ_BENCH_ONLY") ? getenv("FQ_BENCH_ONLY") : "";
      size_t p = 0;
      do {
        size_t q = list.find(',', p);
        benchOnly_ = list.substr(p, q == std::string::npos ? std::string::npos : q - p);
        benchLayers(atoi(b));
        p = q == std::string::npos ? q : q + 1;
      } while (p != std::string::npos);
    }
    if (timing_ && xcNSync_)
      fprintf(stderr, "[timing] expert syncs: %ld, CPU waiting for the GPU %.2f s, serving %.3f s | prefetched %ld, "
              "of which used %ld | %d layers pinned\n", xcNSync_, xcSpinT_, xcSrvT_, xcPfLoads_, xcPredHit_, xcPinF_);
    if (nRun_)
      fprintf(stderr, "[timing] decode forward: wall %.2f ms, encode %.2f ms, GPU %.2f ms, expert loads %.2f ms (%.2f/forward, %.1f%% of forwards)\n",
              tWall_ / nRun_ * 1e3, tEnc_ / nRun_ * 1e3, tGpu_ / nRun_ * 1e3, tLoad_ / nRun_ * 1e3,
              (double)nLoad_ / nRun_, 100.0 * nLoadRun_ / nRun_);
    if (pleStat_ && (pleDecTok_ || plePreTok_))
      fprintf(stderr, "[ple] n-gram gather: prefill %ld tok %.2f s (%.1f us/tok, %ld major faults) | decode %ld tok %.3f s "
              "(%.1f us/tok, %ld major faults)\n", plePreTok_, plePreT_, plePreT_ / std::max(1L, plePreTok_) * 1e6, plePreFlt_,
              pleDecTok_, pleDecT_, pleDecT_ / std::max(1L, pleDecTok_) * 1e6, pleDecFlt_);
    if (evalTot_)
      fprintf(stderr, "[mtp-eval] draft top-1 = next-next token: %.1f%% (%ld/%ld)\n", 100.0 * evalHit_ / evalTot_, evalHit_,
              evalTot_);
    if (prof_ && profN_) {
      double tot = 0;
      for (auto& [k, v] : profT_) tot += v;
      for (auto& [k, v] : profT_) fprintf(stderr, "[prof] %-10s %7.3f ms/token  %5.1f%%\n", k.c_str(), v / profN_ * 1e3, 100 * v / tot);
      if (profPre_) fprintf(stderr, "[prof] (prefill wall time, %d tokens, %.1f tok/s)\n", profN_, profN_ / tot);
      fprintf(stderr, "[prof] total      %7.3f ms/token\n", tot / profN_ * 1e3);
    }
  }
  int maxSel_ = 0, maxGroups_ = 0, logitRows_ = 1;
};

MetalModel::MetalModel(const std::string& dir, const Options& opt) : opt_(opt) {
  double t0 = now_s();
  c_ = Config::load(dir);
  dev_ = MTLCreateSystemDefaultDevice();
  FQ_CHECK(dev_, "no Metal device\n");
  q_ = [dev_ newCommandQueue];
  NSError* err = nil;
  NSString* src = [NSString stringWithUTF8String:kMetalSource];
  MTLCompileOptions* co = [MTLCompileOptions new];
  co.mathMode = MTLMathModeFast;
  // Metal 4 for the tensor-op prefill GEMM (gemm_tc); older OS / GPUs fall back to 3.1 and gemm_w
  co.languageVersion = getenv("FQ_METAL3") ? MTLLanguageVersion3_1 : MTLLanguageVersion4_0;
  id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:co error:&err];
  if (!lib) {
    fprintf(stderr, "[fq-metal] Metal 4 compile failed, using simdgroup GEMM: %s\n", err.localizedDescription.UTF8String);
    co.languageVersion = MTLLanguageVersion3_1;
    lib = [dev_ newLibraryWithSource:src options:co error:&err];
  }
  FQ_CHECK(lib, "Metal compile failed: %s\n", err.localizedDescription.UTF8String);
  for (NSString* n in lib.functionNames) {
    id<MTLFunction> f = [lib newFunctionWithName:n];
    id<MTLComputePipelineState> p = [dev_ newComputePipelineStateWithFunction:f error:&err];
    FQ_CHECK(p, "pipeline %s: %s\n", n.UTF8String, err.localizedDescription.UTF8String);
    psos_[n.UTF8String] = p;
  }
  gemmTc_ = psos_.count("gemm_tc") && !(getenv("FQ_GEMM_TC") && atoi(getenv("FQ_GEMM_TC")) == 0);
  // FP8 re-quantiser must round exactly like the CPU (ties-to-even on exact products) -> IEEE math.
  MTLCompileOptions* so = [MTLCompileOptions new];
  so.mathMode = MTLMathModeSafe;
  so.languageVersion = MTLLanguageVersion3_1;
  id<MTLLibrary> safeLib = [dev_ newLibraryWithSource:src options:so error:&err];
  FQ_CHECK(safeLib, "Metal compile (safe) failed\n");
  psos_["quant_fp8_block"] = [dev_ newComputePipelineStateWithFunction:[safeLib newFunctionWithName:@"quant_fp8_block"]
                                                                 error:&err];

  st_ = std::make_unique<SafeTensors>(dir);
  fileBufs_.assign(st_->files().size(), nil);
  const std::string P = "model.language_model.";
  {
    auto& t = st_->get(P + "embed_tokens.weight");
    FQ_CHECK(t.dtype == DType::BF16 && t.shape.size() == 2 && t.shape[1] == c_.hidden, "embed_tokens: unsupported\n");
    embedHost_ = (const uint16_t*)t.data;
  }
  lmHead_ = lin("lm_head");
  finalMix_ = gres(P + "hyper_connection_mixer.", false);
  L_.resize(c_.n_layers);
  for (int l = 0; l < c_.n_layers; l++) {
    bool hasPle = false;
    for (int id : c_.ple_layer_ids) hasPle |= id == l + 1;
    loadLayer(L_[l], P + "layers." + std::to_string(l) + ".", c_.is_full[l], hasPle);
  }
  // MTP head (multi-token prediction): fc_embedding/fc_hidden + one full-attention MoE layer + its own mixer
  mtpOn_ = opt.mtp && st_->has("mtp.fc_embedding.weight");
  if (opt.mtp && !mtpOn_) fprintf(stderr, "[fq-metal] --mtp: checkpoint has no MTP weights, disabled\n");
  if (mtpOn_ && !(fuse_ && c_.lin_dk == 128 && c_.lin_dv == 128)) {
    fprintf(stderr, "[fq-metal] --mtp needs the fused DeltaNet path, disabled\n");
    mtpOn_ = false;
  }
  ckDepth_ = std::max(1, std::min(6, opt.mtp_depth));
  if (mtpOn_) {
    L_.resize(c_.n_layers + 1);
    loadLayer(L_[c_.n_layers], "mtp.layers.0.", true, false);
    fcEmb_ = lin("mtp.fc_embedding");
    fcHid_ = lin("mtp.fc_hidden");
    normEmb_ = vec("mtp.pre_fc_norm_embedding.weight", 1);  // (1+w), per-stream group norm for the hidden
    normHid_ = vec("mtp.pre_fc_norm_hidden.weight", 1);
    mtpMix_ = gres("mtp.hyper_connection_mixer.", false);
    draftVocab_ = c_.vocab;
  }
  // scratch
  const Config& c = c_;
  FQ_CHECK(c.idx_heads <= 4 && c.idx_heads * c.idx_dim <= 512 && c.idx_dim % 4 == 0, "qsa_score: unsupported indexer shape\n");
  FQ_CHECK(c.head_dim <= 256 && c.head_dim % 32 == 0, "attn_fwd: head_dim must be <= 256\n");
  size_t T = opt.max_chunk, hs = c.hidden, W = (size_t)c.hc * c.hidden;
  size_t C = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv, vd = c.lin_nv * c.lin_dv;
  maxSel_ = c.idx_budget + c.idx_ratio - 1;
  maxGroups_ = opt.max_context / c.idx_ratio + 1;
  size_t logitMB = getenv("FQ_LOGIT_MB") ? (size_t)atoi(getenv("FQ_LOGIT_MB")) : 64;  // all-logits rows (64 MB cap)
  logitRows_ = (int)std::max<size_t>(1, std::min<size_t>(T, (logitMB << 20) / ((size_t)c.vocab * 4)));
  bH = fb(T * W); bHn = fb(T * W); bM = fb(T * W); bA = fb(T * std::max(c.hc_lowrank, 16)); bMixed = fb(T * hs);
  bY = fb(T * hs); bZ = fb(T * c.hc);
  bQKV = fb((T + 32) * C);  // + padding rows read by the chunked DeltaNet kernels
  bDZ = fb(T * vd); bDB = fb(T * c.lin_nv); bDA = fb(T * c.lin_nv); bCore = fb(T * vd);
  bQG = fb(T * c.n_heads * 2 * c.head_dim); bK = fb(T * c.n_kv * c.head_dim); bV = fb(T * c.n_kv * c.head_dim);
  bQ = fb(T * c.n_heads * c.head_dim); bGate = fb(T * c.n_heads * c.head_dim);
  bIQK = fb(T * (c.idx_heads + 1) * c.idx_dim); bIQ = fb(T * c.idx_heads * c.idx_dim);
  bAttn = fb(T * c.n_heads * c.head_dim);
  bSel = fb(T * maxSel_); bCnt = fb(T); bSC = fb(std::min<size_t>(T, kScoreRows) * maxGroups_);
  bLogitsE = fb(T * c.n_experts); bLogitsP = fb((size_t)kMoeDecMax * c.n_experts); bIdsP = fb(kMoeDecMax * (c.top_k + 1)); bWtsP = fb(kMoeDecMax * (c.top_k + 1)); bIds = fb(kMoeDecMax * (c.top_k + 1)); bWts = fb(kMoeDecMax * (c.top_k + 1)); bR = fb(kFusedT * c.hc); bAttnPart = fb((size_t)kSplitT * c.n_heads * kMaxSplit * (c.head_dim + 2)); bMoeH = fb((size_t)kMoeDecMax * (c.top_k + 1) * c.moe_inter);
  bSG = fb(T * c.shared_inter); bSU = fb(T * c.shared_inter); bSGate = fb(T);
  bXe = fb(T * hs); bGe = fb(T * c.moe_inter); bUe = fb(T * c.moe_inter); bDe = fb(T * hs);
  bIdxE = fb(T * c.top_k); bWE = fb(T * c.top_k);
  bPleE = fb(T * c.ple_embed_dim); bPleKey = fb(T * W); bPleVal = fb(T * hs); bPleQn = fb(T * W);
  bPleGV = fb(T * W); bPleGVN = fb(T * W);
  // grouped MoE prefill (tensor ops): expert-sorted rows of the whole chunk. H and D reuse the PLE scratch buffers
  // (idle outside the PLE stage); D holds as many rows as fit, the down projection runs in that many passes.
  moeGrouped_ = gemmTc_ && T > kMoeDecMax && c.moe_inter % 64 == 0 && hs % 64 == 0 &&
                !(getenv("FQ_MOE_GROUPED") && atoi(getenv("FQ_MOE_GROUPED")) == 0);
  if (moeGrouped_) {
    size_t rows = (size_t)T * c.top_k;
    bPosE = fb(rows); bTilesE = fb((rows / 32 + c.n_experts + 1) * 4);
    bMoeHG = bPleGV.length >= rows * c.moe_inter * 4 ? bPleGV : fb(rows * c.moe_inter);
    bMoeD = bPleGVN.length >= (size_t)kMoePassMin * hs * 4 ? bPleGVN : fb(rows * hs);
    moePassRows_ = (int)std::min<size_t>(rows, bMoeD.length / ((size_t)hs * 4)) / 32 * 32;
  }
  bTok = fb(T);
  bEmb_ = [dev_ newBufferWithLength:(T + kFusedT) * hs * 2 options:MTLResourceStorageModeShared];
  allocd_ += bEmb_.length;
  {
    std::vector<uint32_t> iota(std::max<size_t>(T, kFusedT));
    for (size_t i = 0; i < iota.size(); i++) iota[i] = (uint32_t)i;
    bIota_ = [dev_ newBufferWithBytes:iota.data() length:iota.size() * 4 options:MTLResourceStorageModeShared];
    allocd_ += bIota_.length;
  }
  bLogits = fb((size_t)(logitRows_ + 1) * c.vocab);
  int NL = (int)L_.size();  // + MTP layer (full attention) when enabled
  for (auto* v : {&linConv_, &linS_, &kCache_, &vCache_, &ikCache_, &kcCache_, &pleConv_, &linSck_, &linConvCk_,
                  &pleConvCk_})
    v->resize(NL);
  if (mtpOn_) { bHmIn = fb((T + 1) * W); bMtpTok = fb(16); bMtpH = fb(W); }
  for (int l = 0; l < NL; l++) {
    if (!L_[l].full) {
      linConv_[l] = fb((c.conv_k - 1) * C);
      linS_[l] = fb((size_t)c.lin_nv * c.lin_dk * c.lin_dv);
      if (mtpOn_) {
        linConvCk_[l] = fb((size_t)ckDepth_ * (c.conv_k - 1) * C);
        linSck_[l] = fb((size_t)ckDepth_ * c.lin_nv * c.lin_dk * c.lin_dv);
      }
    } else {
      size_t kv = (size_t)opt.lanes * opt.max_context * c.n_kv * c.head_dim * 2;  // f16
      kCache_[l] = lazyBuf(kv);
      vCache_[l] = lazyBuf(kv);
      ikCache_[l] = lazyBuf((size_t)opt.lanes * opt.max_context * c.idx_dim * 4);
      kcCache_[l] = fb((size_t)opt.lanes * maxGroups_ * c.idx_dim);
    }
    if (L_[l].ple) pleConv_[l] = fb((size_t)(c.ple_conv_k - 1) * c.ngram_size * W);
    if (L_[l].ple && mtpOn_) pleConvCk_[l] = fb((size_t)ckDepth_ * (c.ple_conv_k - 1) * c.ngram_size * W);
  }
  ropeBuf_ = lazyBuf((size_t)opt.lanes * (opt.max_context + 16) * 12);
  if (opt.vision && c_.vis.depth > 0 && st_->has("model.visual.patch_embed.proj.weight")) loadVision();
  if (opt.dense_fp8 != DenseFP8::None) quantizeDense(opt.dense_fp8);
  if (opt.expert_cache_gb > 0) initExpertCache(opt.expert_cache_gb, opt.expert_cache_dir);
  compactWeights();
  gqa_ = fuse_ && !off("gqa") && (c.head_dim == 256 || c.head_dim == 128) && c.n_heads % c.n_kv == 0 && c.n_heads / c.n_kv <= 8;
  sharedSlot_ = fuse_ && !off("slot");
  for (auto& L : L_) {
    auto& m = L.moe;
    sharedSlot_ = sharedSlot_ && m.shGate.fp8 && m.shUp.fp8 && m.shDown.fp8 && m.shGate.rows == c.moe_inter &&
                  m.shGate.scols == m.gate[0].scols && m.shDown.scols == m.down[0].scols;
  }
  if (sharedSlot_)
    for (auto& L : L_) {
      auto& m = L.moe;
      auto addr = [](id<MTLBuffer> b, size_t o) { return (uint64_t)b.gpuAddress + o; };
      ((ExpertPtrs*)m.table.contents)[c.n_experts] = {addr(m.shGate.w, m.shGate.wOff), addr(m.shGate.s, m.shGate.sOff),
                                                      addr(m.shUp.w, m.shUp.wOff), addr(m.shUp.s, m.shUp.sOff),
                                                      addr(m.shDown.w, m.shDown.wOff), addr(m.shDown.s, m.shDown.sOff)};
    }
  reset();
  {
    size_t gb = 0;
    for (id<MTLBuffer> b : gpuBufs_) gb += b.length;
    if (opt.verbose)
      fprintf(stderr, "[fq-metal] %s | loaded %d layers in %.2fs | dense bytes/token %.2f GB | GPU-mapped weights %.1f GB (%zu views of %zu shards) | prefill GEMM %s\n",
              dev_.name.UTF8String, (int)L_.size(), now_s() - t0, denseBytesPerToken() / 1e9, gb / 1e9, gpuBufs_.size(),
              std::count_if(segs_.begin(), segs_.end(), [](auto& v) { return !v.empty(); }), gemmTc_ ? "tensor ops" : "simdgroup");
  }
}

std::vector<float> MetalModel::floats(const std::string& name, float add) {
  auto& t = st_->get(name);
  std::vector<float> out(t.numel());
  switch (t.dtype) {
    case DType::BF16: {
      auto p = (const uint16_t*)t.data;
      for (size_t i = 0; i < out.size(); i++) out[i] = bf16_to_f32(p[i]) + add;
      break;
    }
    case DType::F32: {
      auto p = (const float*)t.data;
      for (size_t i = 0; i < out.size(); i++) out[i] = p[i] + add;
      break;
    }
    case DType::F16: {
      auto p = (const uint16_t*)t.data;
      for (size_t i = 0; i < out.size(); i++) out[i] = f16_bits_to_f32(p[i]) + add;
      break;
    }
    default: FQ_CHECK(false, "floats(): unsupported dtype for %s\n", name.c_str());
  }
  return out;
}

std::vector<int64_t> MetalModel::int64s(const std::string& name) {
  auto& t = st_->get(name);
  FQ_CHECK(t.dtype == DType::I64, "%s not I64\n", name.c_str());
  auto p = (const int64_t*)t.data;
  return std::vector<int64_t>(p, p + t.numel());
}

Lin MetalModel::lin(const std::string& name) {
  auto& t = st_->get(name + ".weight");
  FQ_CHECK(t.file_offset % 8 == 0, "tensor %s not 8-byte aligned\n", name.c_str());
  Lin L;
  L.rows = (int)t.shape[0];
  L.cols = (int)t.shape[1];
  L.w = fileBuf(t.file);
  L.wOff = t.file_offset;
  if (t.dtype == DType::BF16) return L;
  FQ_CHECK(t.dtype == DType::F8_E4M3, "unsupported dtype %s\n", name.c_str());
  auto& s = st_->get(name + ".weight_scale_inv");
  L.fp8 = true;
  L.s = fileBuf(s.file);
  L.sOff = s.file_offset;
  L.scols = (int)s.shape[1];
  return L;
}

GRes MetalModel::gres(const std::string& pre, bool combine) {
  GRes g;
  g.norm = vec(pre + "hc_norm.weight", 1);
  g.down = lin(pre + "input_mix_weight_down");
  g.up = lin(pre + "input_mix_weight_up");
  if (combine) { g.inject = lin(pre + "block_inject_weight"); g.hasInject = true; }
  return g;
}

size_t MetalModel::denseBytesPerToken() const {
  size_t b = lmHead_.bytes() + finalMix_.down.bytes() + finalMix_.up.bytes();
  for (int l = 0; l < c_.n_layers; l++) {
    const LayW& L = L_[l];
    for (const GRes* g : {&L.attnHC, &L.mlpHC}) b += g->down.bytes() + g->up.bytes() + g->inject.bytes();
    if (L.full) b += L.att.q.bytes() + L.att.k.bytes() + L.att.v.bytes() + L.att.o.bytes() + L.att.idx.bytes();
    else b += L.lin.qkv.bytes() + L.lin.z.bytes() + L.lin.out.bytes() + L.lin.a.bytes() + L.lin.b.bytes();
    b += L.moe.router.bytes() + L.moe.shGate.bytes() + L.moe.shUp.bytes() + L.moe.shDown.bytes();
    b += c_.top_k * (L.moe.gate[0].bytes() + L.moe.up[0].bytes() + L.moe.down[0].bytes());
  }
  return b;
}

void MetalModel::loadLayer(LayW& w, const std::string& pre, bool full, bool withPle) {
  w.full = full;
  if (!w.full) {
    std::string a = pre + "linear_attn.";
    auto negA = floats(a + "A_log");
    for (auto& v : negA) v = -std::exp(v);
    w.lin = LinW{lin(a + "in_proj_qkv"), lin(a + "in_proj_z"), lin(a + "in_proj_b"), lin(a + "in_proj_a"),
                 lin(a + "out_proj"), vec(a + "conv1d.weight"), fbuf(negA), vec(a + "dt_bias"),
                 vec(a + "norm.weight")};
  } else {
    std::string a = pre + "self_attn.";
    w.att = AttW{lin(a + "q_proj"), lin(a + "k_proj"), lin(a + "v_proj"), lin(a + "o_proj"),
                 lin(a + "indexer.index_qk_proj"), vec(a + "q_norm.weight", 1), vec(a + "k_norm.weight", 1),
                 vec(a + "indexer.q_layernorm.weight", 1), vec(a + "indexer.k_layernorm.weight", 1)};
  }
  std::string m = pre + "mlp.";
  std::vector<ExpertPtrs> ptrs;
  for (int e = 0; e < c_.n_experts; e++) {
    std::string ep = m + "experts." + std::to_string(e) + ".";
    Lin g = lin(ep + "gate_proj"), u = lin(ep + "up_proj"), d = lin(ep + "down_proj");
    FQ_CHECK(g.fp8 && u.fp8 && d.fp8, "experts expected FP8\n");
    auto addr = [](id<MTLBuffer> b, size_t o) { return (uint64_t)b.gpuAddress + o; };
    ptrs.push_back({addr(g.w, g.wOff), addr(g.s, g.sOff), addr(u.w, u.wOff), addr(u.s, u.sOff), addr(d.w, d.wOff),
                    addr(d.s, d.sOff)});
    w.moe.gate.push_back(g);
    w.moe.up.push_back(u);
    w.moe.down.push_back(d);
  }
  ptrs.push_back(ExpertPtrs{});  // slot E: shared expert (filled after optional FP8 re-quantisation)
  w.moe.table = [dev_ newBufferWithBytes:ptrs.data() length:ptrs.size() * sizeof(ExpertPtrs)
                                 options:MTLResourceStorageModeShared];
  w.moe.router = lin(m + "gate");
  w.moe.shGate = lin(m + "shared_expert.gate_proj");
  w.moe.shUp = lin(m + "shared_expert.up_proj");
  w.moe.shDown = lin(m + "shared_expert.down_proj");
  w.moe.shG = lin(m + "shared_expert_gate");
  if (withPle) {
    auto p = std::make_unique<PleW>();
    std::string e = pre + "ple.";
    for (int i = 0;; i++) {
      std::string n = e + "ple_embedding.ngram_embedding.shard_" + std::to_string(i) + ".weight";
      if (!st_->has(n)) break;
      auto& t = st_->get(n);
      p->shards.push_back(t.data);
      if (i == 0) { p->shardRows = t.shape[0]; p->rowDim = (int)t.shape[1]; }
    }
    p->scale = floats(e + "ple_embedding.ngram_embedding.weight_scale")[0];
    p->mult = int64s(e + "ple_embedding.layer_multipliers");
    p->sizes = int64s(e + "ple_embedding.ngram_heads_vocab_sizes");
    p->offsets = int64s(e + "ple_embedding.ngram_heads_offsets");
    p->key = lin(e + "key_proj");
    p->value = lin(e + "value_proj");
    p->normKey = vec(e + "norm_key.weight", 1);
    p->normQuery = vec(e + "norm_query.weight", 1);
    p->normConv = vec(e + "norm_conv.weight", 1);
    p->convW = vec(e + "conv1d.weight");
    if (!pleW_) pleW_ = p.get();
    w.ple = std::move(p);
  }
  w.attnHC = gres(pre + "attn_hyper_connection.", true);
  w.mlpHC = gres(pre + "mlp_hyper_connection.", true);

}

Enc MetalModel::begin(__strong id<MTLCommandBuffer>& cb) {
  cb = [q_ commandBuffer];
  return encoderOn(cb);
}

Enc MetalModel::encoderOn(id<MTLCommandBuffer> cb) {
  static const bool serial = getenv("FQ_SERIAL") != nullptr;
  Enc e{serial ? [cb computeCommandEncoder] : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent],
        &psos_};
  [e.e useResources:gpuBufs_.data() count:gpuBufs_.size() usage:MTLResourceUsageRead];
  // re-quantised weights are reached through the expert pointer table too (shared-expert slot): make them resident
  if (!owned_.empty()) [e.e useResources:owned_.data() count:owned_.size() usage:MTLResourceUsageRead];
  if (!xcBufs_.empty()) [e.e useResources:xcBufs_.data() count:xcBufs_.size() usage:MTLResourceUsageRead];
  return e;
}

void MetalModel::quantizeDense(DenseFP8 mode) {
  id<MTLCommandBuffer> cb;
  Enc e = begin(cb);
  auto q = [&](Lin& L) {
    if (L.fp8) return;
    for (size_t f = 0; f < fileBufs_.size(); f++)
      if (fileBufs_[f] == L.w) deadRanges_.push_back({(int)f, {L.wOff, L.wOff + L.bytes()}});
    int br = (L.rows + 127) / 128, bc = (L.cols + 127) / 128;
    id<MTLBuffer> qb = [dev_ newBufferWithLength:(size_t)L.rows * L.cols options:MTLResourceStorageModeShared];
    allocd_ += qb.length;
    id<MTLBuffer> sb = fb((size_t)br * bc);
    owned_.push_back(qb);
    owned_.push_back(sb);
    e.buf(L.w, L.wOff, 0); e.buf(qb, 0, 1); e.buf(sb, 0, 2); e.u32(L.rows, 3); e.u32(L.cols, 4);
    e.run2("quant_fp8_block", bc, br, 256);
    L.fp8 = true; L.w = qb; L.wOff = 0; L.s = sb; L.sOff = 0; L.scols = bc;
  };
  q(lmHead_);
  for (auto& L : L_) {
    if (L.full) { q(L.att.q); q(L.att.k); q(L.att.v); q(L.att.o); }
    else { q(L.lin.qkv); q(L.lin.z); q(L.lin.out); }
    q(L.moe.shGate); q(L.moe.shUp); q(L.moe.shDown);
    if (L.ple) { q(L.ple->key); q(L.ple->value); }
    if (mode == DenseFP8::All) {
      q(L.attnHC.down); q(L.attnHC.up); q(L.mlpHC.down); q(L.mlpHC.up);
      if (L.full) q(L.att.idx);
    }
  }
  if (mode == DenseFP8::All) { q(finalMix_.down); q(finalMix_.up); }
  if (mtpOn_) {
    q(fcEmb_); q(fcHid_);
    if (mode == DenseFP8::All) { q(mtpMix_.down); q(mtpMix_.up); }
  }
  [e.e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
}

template <class F>
void MetalModel::forEachLin(F&& f) {
  auto g = [&](GRes& r) { f(r.down); f(r.up); f(r.inject); };
  f(lmHead_);
  g(finalMix_);
  for (auto& L : L_) {
    for (Lin* x : {&L.lin.qkv, &L.lin.z, &L.lin.b, &L.lin.a, &L.lin.out, &L.att.q, &L.att.k, &L.att.v, &L.att.o,
                   &L.att.idx, &L.moe.router, &L.moe.shGate, &L.moe.shUp, &L.moe.shDown, &L.moe.shG})
      f(*x);
    for (auto* v : {&L.moe.gate, &L.moe.up, &L.moe.down})
      for (Lin& x : *v) f(x);
    if (L.ple) { f(L.ple->key); f(L.ple->value); }
    g(L.attnHC);
    g(L.mlpHC);
  }
  if (mtpOn_) { f(fcEmb_); f(fcHid_); g(mtpMix_); }
  if (vis_) {
    f(vis_->patch); f(vis_->m1); f(vis_->m2);
    for (auto& B : vis_->blocks) for (Lin* x : {&B.qkv, &B.proj, &B.fc1, &B.fc2}) f(*x);
  }
}

// The shards were wrapped whole while loading. A command buffer makes every buffer it uses resident, so the
// BF16 sources of the re-quantized projections (~3.6 GB, never read again) would stay in memory with the experts.
// Rewrap only the tensors the GPU still reads, as page-aligned segments of the same mappings, repoint the weights
// (and the expert pointer tables) at them, and let the kernel drop the dead pages.
void MetalModel::compactWeights() {
  const auto& files = st_->files();
  segs_.assign(files.size(), {});
  if (getenv("FQ_NO_COMPACT")) {
    for (size_t i = 0; i < files.size(); i++)
      if (fileBufs_[i]) segs_[i].push_back({0, files[i].mapped, fileBufs_[i]});
    return;
  }
  std::map<std::pair<int, size_t>, size_t> nbytes;  // (file, offset) -> tensor bytes
  for (auto& kv : st_->all()) nbytes[{kv.second.file, kv.second.file_offset}] = kv.second.nbytes;
  auto fileOf = [&](id<MTLBuffer> b) {
    if (b)
      for (size_t i = 0; i < fileBufs_.size(); i++)
        if (fileBufs_[i] == b) return (int)i;
    return -1;
  };
  std::vector<std::vector<std::pair<size_t, size_t>>> live(files.size());
  auto use = [&](id<MTLBuffer> b, size_t off) {
    int f = fileOf(b);
    if (f < 0) return;
    auto it = nbytes.find({f, off});
    FQ_CHECK(it != nbytes.end(), "compactWeights: no tensor at file %d offset %zu\n", f, off);
    live[f].push_back({off, off + it->second});
  };
  forEachLin([&](Lin& L) { use(L.w, L.wOff); use(L.s, L.sOff); });
  const size_t pg = (size_t)getpagesize();
  auto up = [&](size_t x) { return (x + pg - 1) / pg * pg; };
  size_t total = 0;
  for (size_t i = 0; i < files.size(); i++) {
    auto& v = live[i];
    std::sort(v.begin(), v.end());
    for (size_t k = 0; k < v.size();) {
      size_t lo = v[k].first / pg * pg, hi = v[k].second;
      // tensors whose pages touch share a segment; a dead tensor between two live ones splits them
      for (k++; k < v.size() && v[k].first / pg * pg <= up(hi); k++) hi = std::max(hi, v[k].second);
      hi = std::min(files[i].mapped, up(hi));
      id<MTLBuffer> b = [dev_ newBufferWithBytesNoCopy:files[i].base + lo length:hi - lo
                                               options:MTLResourceStorageModeShared deallocator:nil];
      FQ_CHECK(b, "newBufferWithBytesNoCopy failed (%s +%zu, %zu bytes)\n", files[i].path.c_str(), lo, hi - lo);
      segs_[i].push_back({lo, hi, b});
      total += hi - lo;
    }
  }
  auto remap = [&](__strong id<MTLBuffer>& b, size_t& off) {
    int f = fileOf(b);
    if (f < 0) return;
    for (const Seg& sg : segs_[f])
      if (off >= sg.lo && off < sg.hi) { b = sg.buf; off -= sg.lo; return; }
    FQ_CHECK(false, "compactWeights: offset %zu of file %d not in a segment\n", off, f);
  };
  forEachLin([&](Lin& L) { remap(L.w, L.wOff); remap(L.s, L.sOff); });
  auto addr = [](id<MTLBuffer> b, size_t o) { return (uint64_t)b.gpuAddress + o; };
  for (auto& L : L_) {
    if (xc_) break;  // the expert cache points the tables at its slots
    auto* t = (ExpertPtrs*)L.moe.table.contents;
    for (int e = 0; e < c_.n_experts; e++) {
      const Lin &g = L.moe.gate[e], &u = L.moe.up[e], &d = L.moe.down[e];
      t[e] = {addr(g.w, g.wOff), addr(g.s, g.sOff), addr(u.w, u.wOff), addr(u.s, u.sOff), addr(d.w, d.wOff),
              addr(d.s, d.sOff)};
    }
  }
  // dead pages: the re-quantized sources (whole pages only; a page shared with a live tensor stays)
  size_t freed = 0;
  for (auto& d : deadRanges_) {
    size_t lo = (d.second.first + pg - 1) / pg * pg, hi = d.second.second / pg * pg;
    if (hi > lo && madvise(files[d.first].base + lo, hi - lo, MADV_DONTNEED) == 0) freed += hi - lo;
  }
  size_t before = 0;
  for (id<MTLBuffer> b : gpuBufs_) before += b.length;
  gpuBufs_.clear();
  for (auto& v : segs_) for (auto& sg : v) gpuBufs_.push_back(sg.buf);
  fileBufs_.assign(files.size(), nil);
  if (opt_.verbose)
    fprintf(stderr, "[fq-metal] GPU weight views: %.2f GB -> %.2f GB in %zu segments (%.2f GB of re-quantized "
            "sources released)\n", before / 1e9, total / 1e9, gpuBufs_.size(), freed / 1e9);
}

void MetalModel::initExpertCache(double gb, const std::string& dir) {
  const int E = c_.n_experts, NL = (int)L_.size();
  const auto& files = st_->files();
  std::map<std::pair<int, size_t>, size_t> nbytes;
  for (auto& kv : st_->all()) nbytes[{kv.second.file, kv.second.file_offset}] = kv.second.nbytes;
  auto fileOf = [&](id<MTLBuffer> b) {
    for (size_t i = 0; i < fileBufs_.size(); i++)
      if (b && fileBufs_[i] == b) return (int)i;
    return -1;
  };
  auto len = [&](id<MTLBuffer> b, size_t off, int* file) {
    int f = fileOf(b);
    FQ_CHECK(f >= 0, "expert cache: expert tensor not in a shard\n");
    auto it = nbytes.find({f, off});
    FQ_CHECK(it != nbytes.end(), "expert cache: no tensor at file %d offset %zu\n", f, off);
    *file = f;
    return it->second;
  };
  {
    int f;
    for (int i = 0; i < 3; i++) {
      Lin& x = i == 0 ? L_[0].moe.gate[0] : i == 1 ? L_[0].moe.up[0] : L_[0].moe.down[0];
      xcLen_[i] = len(x.w, x.wOff, &f);
      xcSLen_[i] = len(x.s, x.sOff, &f);
    }
  }
  const size_t sper = xcSLen_[0] + xcSLen_[1] + xcSLen_[2];
  xcScales_ = [dev_ newBufferWithLength:(size_t)NL * E * sper options:MTLResourceStorageModeShared];
  owned_.push_back(xcScales_);
  xcSrc_.resize((size_t)NL * E);
  for (int l = 0; l < NL; l++)
    for (int e = 0; e < E; e++) {
      Lin* q[3] = {&L_[l].moe.gate[e], &L_[l].moe.up[e], &L_[l].moe.down[e]};
      ExpSrc& src = xcSrc_[(size_t)l * E + e];
      size_t so = ((size_t)l * E + e) * sper;
      for (int i = 0; i < 3; i++) {
        int f;
        FQ_CHECK(len(q[i]->w, q[i]->wOff, &f) == xcLen_[i] && len(q[i]->s, q[i]->sOff, &f) == xcSLen_[i],
                 "expert cache: experts differ in size\n");
        src.off[i] = q[i]->wOff;
        len(q[i]->w, q[i]->wOff, &src.file[i]);
        memcpy((uint8_t*)xcScales_.contents + so, (const uint8_t*)files[f].base + q[i]->sOff, xcSLen_[i]);
        q[i]->w = nil;
        q[i]->wOff = 0;
        q[i]->s = xcScales_;
        q[i]->sOff = so;
        so += xcSLen_[i];
      }
    }
  xcRel_[0] = 0;
  xcRel_[1] = xcLen_[0];
  xcRel_[2] = xcLen_[0] + xcLen_[1];
  const size_t pg = (size_t)getpagesize();
  xcStride_ = (xcRel_[2] + xcLen_[2] + pg - 1) / pg * pg;
  xcSlots_ = (int)std::min<double>((double)NL * E, gb * 1e9 / xcStride_);
  FQ_CHECK(xcSlots_ >= E, "--expert-cache %.1f GB holds %d experts; one layer needs up to %d (%.2f GB)\n", gb,
           xcSlots_, E, (double)E * xcStride_ / 1e9);
  // slots in ~1 GB buffers of anonymous memory, committed only as slots are filled
  xcPerBuf_ = std::max<int>(1, (int)(((size_t)1 << 30) / xcStride_));
  for (int s0 = 0; s0 < xcSlots_; s0 += xcPerBuf_) {
    size_t bytes = (size_t)std::min(xcPerBuf_, xcSlots_ - s0) * xcStride_;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    FQ_CHECK(p != MAP_FAILED, "expert cache: mmap of %zu bytes failed\n", bytes);
    id<MTLBuffer> b = [dev_ newBufferWithBytesNoCopy:p length:bytes options:MTLResourceStorageModeShared
                                         deallocator:^(void* q, NSUInteger n) { munmap(q, n); }];
    FQ_CHECK(b, "expert cache: newBufferWithBytesNoCopy failed\n");
    xcBufs_.push_back(b);
  }
  for (auto& f : files) {
    int fd = open(f.path.c_str(), O_RDONLY);
    FQ_CHECK(fd >= 0, "cannot open %s\n", f.path.c_str());
    fcntl(fd, F_NOCACHE, 1);
    xcFd_.push_back(fd);
  }
  xcIo_ = std::make_unique<IoPool>(16);
  xcOpenFile(dir);
  xcSlotOf_.assign((size_t)NL * E, -1);
  xcOwner_.assign(xcSlots_, -1);
  xcTick_.assign(xcSlots_, 0);
  xcPred_.assign(xcSlots_, 0);
  xcPin_.assign(NL, 0);
  xcCnt_.assign(NL, 0);
  xcMissL_.assign(NL, 0);
  for (auto& L : L_) memset(L.moe.table.contents, 0, (size_t)E * sizeof(ExpertPtrs));
  xcEv_ = [dev_ newSharedEvent];
  xc_ = true;
  if (getenv("FQ_XC_PRELOAD")) {  // testing: fill the pool layer by layer at load
    std::vector<int> all(E);
    for (int e = 0; e < E; e++) all[e] = e;
    for (int l = 0; l < NL && (l + 1) * E <= xcSlots_; l++) ensureExperts(l, all.data(), E);
    xcHits_ = xcLoads_ = 0;
    xcLoadT_ = 0;
  }
  if (opt_.verbose)
    fprintf(stderr, "[fq-metal] expert cache: %d of %d experts (%.1f GB of %.1f GB), %.2f MB each, read from %s\n",
            xcSlots_, NL * E, (double)xcSlots_ * xcStride_ / 1e9, (double)NL * E * xcStride_ / 1e9, xcStride_ / 1e6,
            xcFileFd_ >= 0 ? xcFilePath_.c_str() : "the model shards");
}

void MetalModel::xcPoint(int layer, int e, int slot) {
  MoW& m = L_[layer].moe;
  id<MTLBuffer> b = xcBufs_[slot / xcPerBuf_];
  size_t base = (size_t)(slot % xcPerBuf_) * xcStride_;
  Lin* q[3] = {&m.gate[e], &m.up[e], &m.down[e]};
  uint64_t a[3], sa[3];
  for (int i = 0; i < 3; i++) {
    q[i]->w = b;
    q[i]->wOff = base + xcRel_[i];
    a[i] = (uint64_t)b.gpuAddress + q[i]->wOff;
    sa[i] = (uint64_t)xcScales_.gpuAddress + q[i]->sOff;
  }
  ((ExpertPtrs*)m.table.contents)[e] = {a[0], sa[0], a[1], sa[1], a[2], sa[2]};
}

void MetalModel::xcRead(int key, int part, uint8_t* dst) {
  if (xcFileFd_ < 0) return xcReadSrc(xcSrc_[key], part, dst);
  int fd = xcFileFd_;
  size_t len = xcLen_[part], off = (size_t)key * xcStride_ + xcRel_[part];
  while (len) {
    ssize_t r = pread(fd, dst, len, (off_t)off);
    FQ_CHECK(r > 0, "expert cache: read of %s failed\n", xcFilePath_.c_str());
    dst += r; off += r; len -= r;
  }
}

void MetalModel::xcReadSrc(const ExpSrc& src, int part, uint8_t* dst) {
  int fd = xcFd_[src.file[part]];
  size_t len = xcLen_[part], off = src.off[part];
  while (len) {
    ssize_t r = pread(fd, dst, len, (off_t)off);
    FQ_CHECK(r > 0, "expert cache: read of shard %d failed\n", src.file[part]);
    dst += r; off += r; len -= r;
  }
}

void MetalModel::xcAssign(const std::vector<int>& keys, uint64_t protect, uint64_t st, bool mru) {
  xcCand_.clear();
  for (int s = 0; s < xcSlots_; s++)
    if (xcTick_[s] < protect) xcCand_.push_back(s);
  const size_t m = keys.size();
  FQ_CHECK(xcCand_.size() >= m, "expert cache: %zu experts needed at once, pool has %d slots\n", m, xcSlots_);
  auto first = [&](int a, int b) {
    bool fa = xcOwner_[a] < 0, fb = xcOwner_[b] < 0;  // free slots first
    if (fa != fb) return fa;
    return mru ? xcTick_[a] > xcTick_[b] : xcTick_[a] < xcTick_[b];
  };
  std::nth_element(xcCand_.begin(), xcCand_.begin() + (m - 1), xcCand_.end(), first);
  const int E = c_.n_experts;
  for (size_t j = 0; j < m; j++) {
    int s = xcCand_[j];
    if (xcOwner_[s] >= 0) { xcSlotOf_[xcOwner_[s]] = -1; xcCnt_[xcOwner_[s] / E]--; }
    else xcFilled_++;
    xcOwner_[s] = keys[j];
    xcSlotOf_[keys[j]] = s;
    xcCnt_[keys[j] / E]++;
    xcTick_[s] = xcPin_[keys[j] / E] ? kPinned : st;
  }
}

void MetalModel::ensureExperts(int layer, const int* ids, int n) {
  if (!xc_) return;
  xcWaitPrefetch();
  const int E = c_.n_experts;
  const uint64_t st = ++xcStamp_;
  xcMiss_.clear();
  for (int i = 0; i < n; i++) {
    int e = ids[i];
    if (e < 0 || e >= E) continue;
    int key = layer * E + e, s = xcSlotOf_[key];
    if (s >= 0) {
      if (xcTick_[s] != st) { if (xcTick_[s] != kPinned) xcTick_[s] = st; xcHits_++; }
      if (xcPred_[s]) { xcPred_[s] = 0; xcPredHit_++; }
    } else if (s == -1) {
      xcSlotOf_[key] = -2;  // pending in this call
      xcMiss_.push_back(key);
    }
  }
  // victims: least recently used for decode-sized calls; most recently used for big (prefill) calls, whose
  // layer-after-layer sweep over all experts would otherwise evict everything (LRU on a cyclic pattern larger than
  // the pool misses every time)
  const bool bulk = n > 64;
  if (!xcMiss_.empty()) {
    xcAssign(xcMiss_, st, st, bulk);
    for (int key : xcMiss_) xcPred_[xcSlotOf_[key]] = 0;
    double t0 = now_s();
    // one task per weight tensor (1 MB each): the reads of one expert run in parallel (SSD queue depth); own pool,
    // not io_, whose threads may be blocked in n-gram table reads
    xcIo_->parallel_for((int)xcMiss_.size() * 3, [&](int jt) {
      int key = xcMiss_[jt / 3], i = jt % 3, s = xcSlotOf_[key];
      xcRead(key, i, (uint8_t*)xcBufs_[s / xcPerBuf_].contents + (size_t)(s % xcPerBuf_) * xcStride_ + xcRel_[i]);
    });
    xcLoadT_ += now_s() - t0;
    xcLoads_ += (long)xcMiss_.size();
    for (int key : xcMiss_) xcPoint(key / E, key % E, xcSlotOf_[key]);
  }
  // prefill-sized call: nearly every expert of the next layer will be needed too
  if (!bulk && !xcPinChosen_) {
    xcMissL_[layer] += (double)xcMiss_.size();
    if (++xcDecCalls_ >= 4096) xcChoosePins();
  }
  if (bulk && n * 4 >= E && layer + 1 < (int)L_.size()) xcPrefetch(layer + 1, st);
}

void MetalModel::xcPrefetch(int layer, uint64_t protect) {
  const int E = c_.n_experts;
  xcWaitPrefetch();  // the reader iterates xcPfKeys_
  xcPfKeys_.clear();
  if (xcPin_[layer] && xcCnt_[layer] >= E) return;
  for (int e = 0; e < E; e++) {
    int key = layer * E + e;
    if (xcSlotOf_[key] == -1) { xcSlotOf_[key] = -2; xcPfKeys_.push_back(key); }
  }
  // the slots of the layer the GPU is about to run (tick >= protect) stay; most recently used of the rest go
  xcLaunch(protect, true);
}

void MetalModel::xcPrefetchIds(int layer, const int* ids, int n) {
  const int E = c_.n_experts;
  xcWaitPrefetch();  // a bulk ensureExperts may have just started reading the whole layer; the reader iterates xcPfKeys_
  xcPfKeys_.clear();
  for (int i = 0; i < n; i++) {
    int e = ids[i];
    if (e < 0 || e >= E) continue;
    int key = layer * E + e;
    if (xcSlotOf_[key] == -1) { xcSlotOf_[key] = -2; xcPfKeys_.push_back(key); }
  }
  xcAddFill(12);
  // protect the layer that was just served (its stamp is the current one): the GPU runs it next
  xcLaunch(xcStamp_, false);
}

void MetalModel::xcAddFill(int max) {
  if (!xcPinF_) return;
  const int E = c_.n_experts;
  for (int l = 0; l < (int)xcPin_.size() && max > 0; l++) {
    if (!xcPin_[l] || xcCnt_[l] >= E) continue;
    for (int e = 0; e < E && max > 0; e++) {
      int key = l * E + e;
      if (xcSlotOf_[key] == -1) { xcSlotOf_[key] = -2; xcPfKeys_.push_back(key); max--; }
    }
  }
}

void MetalModel::xcChoosePins() {
  xcPinChosen_ = true;
  const int E = c_.n_experts, NL = (int)L_.size();
  int F = (int)std::floor((xcSlots_ - 0.5 * NL * E) / (0.5 * E));
  if (const char* v = getenv("FQ_XC_PIN")) F = atoi(v);
  F = std::max(0, std::min(F, NL - 1));
  if (F * E > xcSlots_ - 2 * E) F = std::max(0, xcSlots_ / E - 2);
  std::vector<int> order(NL);
  for (int l = 0; l < NL; l++) order[l] = l;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return xcMissL_[a] > xcMissL_[b]; });
  for (int i = 0; i < F; i++) xcPin_[order[i]] = 1;
  for (int s = 0; s < xcSlots_; s++)
    if (xcOwner_[s] >= 0 && xcPin_[xcOwner_[s] / E]) xcTick_[s] = kPinned;
  xcPinF_ = F;
  if (opt_.verbose && F) {
    std::string ls;
    for (int i = 0; i < F; i++) ls += (i ? "," : "") + std::to_string(order[i]);
    fprintf(stderr, "[fq-metal] expert cache: pinning %d layers (%s), filled in the background\n", F, ls.c_str());
  }
}

void MetalModel::xcLaunch(uint64_t protect, bool mru) {
  if (xcPfKeys_.empty()) return;
  const int E = c_.n_experts;
  xcAssign(xcPfKeys_, protect, ++xcStamp_, mru);
  for (int key : xcPfKeys_) {
    xcPoint(key / E, key % E, xcSlotOf_[key]);  // read by the GPU only after the wait
    xcPred_[xcSlotOf_[key]] = !mru;
  }
  xcPfLoads_ += (long)xcPfKeys_.size();
  xcLoads_ += (long)xcPfKeys_.size();
  xcPf_ = std::async(std::launch::async, [this] {
    xcIo_->parallel_for((int)xcPfKeys_.size() * 3, [&](int jt) {
      int key = xcPfKeys_[jt / 3], i = jt % 3, s = xcSlotOf_[key];
      xcRead(key, i, (uint8_t*)xcBufs_[s / xcPerBuf_].contents + (size_t)(s % xcPerBuf_) * xcStride_ + xcRel_[i]);
    });
  });
}

void MetalModel::xcOpenFile(const std::string& dirOpt) {
  const int E = c_.n_experts;
  // the file covers the main layers and the MTP layer (index n_layers) whether or not this run loads the MTP head,
  // so runs with and without it share the file; sources found by tensor name
  const bool mtp = st_->has("mtp.layers.0.mlp.experts.0.gate_proj.weight");
  const int NF = c_.n_layers + (mtp ? 1 : 0);
  FQ_CHECK(NF >= (int)L_.size(), "expert cache: unexpected layer count\n");
  std::vector<ExpSrc> src((size_t)NF * E);
  static const char* part[3] = {"gate_proj", "up_proj", "down_proj"};
  for (int l = 0; l < NF; l++)
    for (int e = 0; e < E; e++)
      for (int i = 0; i < 3; i++) {
        std::string n = (l < c_.n_layers ? "model.language_model.layers." + std::to_string(l) : std::string("mtp.layers.0")) +
                        ".mlp.experts." + std::to_string(e) + "." + part[i] + ".weight";
        auto& t = st_->get(n);
        FQ_CHECK(t.nbytes == xcLen_[i], "expert cache: %s has an unexpected size\n", n.c_str());
        src[(size_t)l * E + e].file[i] = t.file;
        src[(size_t)l * E + e].off[i] = t.file_offset;
      }
  std::string dir = dirOpt;
  if (dir == "none") return;
  if (dir.empty()) {
    const char* home = getenv("HOME");
    if (!home) return;
    dir = std::string(home) + "/Library/Caches/fastqwen";
  }
  mkdir(dir.c_str(), 0755);
  // name: hash of the expert layout and the shards (path, size, mtime)
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](const void* p, size_t n) {
    for (size_t i = 0; i < n; i++) { h ^= ((const uint8_t*)p)[i]; h *= 1099511628211ull; }
  };
  for (auto& f : st_->files()) {
    struct stat sb;
    stat(f.path.c_str(), &sb);
    mix(f.path.data(), f.path.size());
    mix(&sb.st_size, sizeof sb.st_size);
    mix(&sb.st_mtimespec.tv_sec, sizeof sb.st_mtimespec.tv_sec);
  }
  int64_t dims[] = {NF, E, (int64_t)xcStride_, (int64_t)xcRel_[1], (int64_t)xcRel_[2], (int64_t)xcLen_[2]};
  mix(dims, sizeof dims);
  for (auto& x : src) mix(&x, sizeof x);
  char name[64];
  snprintf(name, sizeof name, "/experts-%016llx.bin", (unsigned long long)h);
  std::string path = dir + name;
  const size_t need = (size_t)NF * E * xcStride_;
  struct stat sb;
  if (stat(path.c_str(), &sb) != 0 || (size_t)sb.st_size != need) {
    struct statfs fs;
    if (statfs(dir.c_str(), &fs) != 0 || (double)fs.f_bavail * fs.f_bsize < need + 4e9) {
      fprintf(stderr, "[fq-metal] expert cache: not enough free space in %s for the %.1f GB expert file; reading "
              "experts from the model shards\n", dir.c_str(), need / 1e9);
      return;
    }
    fprintf(stderr, "[fq-metal] expert cache: writing the expert weights to %s (%.1f GB, once)...\n", path.c_str(),
            need / 1e9);
    double t0 = now_s();
    std::string tmp = path + ".tmp";
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    FQ_CHECK(fd >= 0, "cannot create %s\n", tmp.c_str());
    fcntl(fd, F_NOCACHE, 1);
    FQ_CHECK(ftruncate(fd, (off_t)need) == 0, "cannot size %s\n", tmp.c_str());
    std::atomic<int> done{0};
    const int total = NF * E;
    io_->parallel_for(total, [&](int key) {
      uint8_t* b = nullptr;
      FQ_CHECK(posix_memalign((void**)&b, 16384, xcStride_) == 0, "out of memory\n");
      memset(b, 0, xcStride_);
      for (int i = 0; i < 3; i++) xcReadSrc(src[key], i, b + xcRel_[i]);
      size_t left = xcStride_, off = (size_t)key * xcStride_;
      for (uint8_t* p = b; left;) {
        ssize_t w = pwrite(fd, p, left, (off_t)off);
        FQ_CHECK(w > 0, "write to %s failed\n", tmp.c_str());
        p += w; off += w; left -= w;
      }
      free(b);
      int d = ++done;
      if (d % (total / 10) == 0) fprintf(stderr, "[fq-metal] expert cache: %d%%\n", (int)(100.0 * d / total + 0.5));
    });
    FQ_CHECK(fsync(fd) == 0 && close(fd) == 0, "cannot write %s\n", tmp.c_str());
    FQ_CHECK(rename(tmp.c_str(), path.c_str()) == 0, "cannot rename %s\n", tmp.c_str());
    fprintf(stderr, "[fq-metal] expert cache: file written in %.1fs\n", now_s() - t0);
  }
  xcFileFd_ = open(path.c_str(), O_RDONLY);
  FQ_CHECK(xcFileFd_ >= 0, "cannot open %s\n", path.c_str());
  fcntl(xcFileFd_, F_NOCACHE, 1);
  xcFilePath_ = path;
}

MemInfo MetalModel::mem_info(bool residency) const {
  MemInfo m;
  size_t files = 0;
  for (auto& f : st_->files()) files += f.mapped;
  if (residency) {
    size_t pg = (size_t)getpagesize();
    std::vector<char> vec;
    // sampled: blocks of 256 pages out of every 4096 (1/16 of the pages), extrapolated
    const size_t blk = 256, stride = 4096;
    vec.resize(blk);
    auto resident = [&](const uint8_t* base, size_t bytes) {
      size_t np = (bytes + pg - 1) / pg, seen = 0, res = 0;
      for (size_t p0 = 0; p0 < np; p0 += stride) {
        size_t n = std::min(blk, np - p0);
        size_t len = std::min(n * pg, bytes - p0 * pg);
        if (mincore((char*)base + p0 * pg, len, vec.data()) != 0) continue;
        for (size_t k = 0; k < n; k++) res += vec[k] & 1;
        seen += n;
      }
      return seen ? (size_t)((double)res / seen * bytes) : 0;
    };
    size_t all = 0;
    for (size_t i = 0; i < st_->files().size(); i++) {
      auto& f = st_->files()[i];
      all += resident(f.base, f.mapped);
      for (const Seg& sg : segs_[i]) m.weights_gpu_resident += resident(f.base + sg.lo, sg.hi - sg.lo);
    }
    m.weights_cpu_resident = all > m.weights_gpu_resident ? all - m.weights_gpu_resident : 0;
  }
  for (id<MTLBuffer> b : gpuBufs_) m.weights_gpu += b.length;
  m.weights_cpu = files > m.weights_gpu ? files - m.weights_gpu : 0;
  for (id<MTLBuffer> b : owned_) m.weights_requant += b.length;
  auto sum = [](const std::vector<id<MTLBuffer>>& v) {
    size_t n = 0;
    for (id<MTLBuffer> b : v) if (b) n += b.length;
    return n;
  };
  m.kv_capacity = sum(kCache_) + sum(vCache_) + sum(ikCache_) + sum(kcCache_);
  m.ctx_used = (int)hist_.size();
  m.ctx_max = opt_.max_context;
  size_t cached = 0;  // positions written in all lanes
  for (int l = 0; l < opt_.lanes; l++) cached += lane_tokens(l).size();
  m.kv_used = (size_t)((double)m.kv_capacity * cached / std::max(1, m.ctx_max * opt_.lanes));
  m.state = sum(linS_) + sum(linConv_) + sum(pleConv_) + sum(linSck_) + sum(linConvCk_) + sum(pleConvCk_) +
            0;
  for (const Snap& sn : snaps_) m.state += sum(sn.linS) + sum(sn.linConv) + sum(sn.ple) + (sn.H ? sn.H.length : 0);
  size_t known = m.weights_requant + (m.kv_capacity - lazyBytes_) + m.state;  // lazy KV buffers are not in allocd_
  m.other = allocd_ > known ? allocd_ - known : 0;
  if (xc_) {
    m.expert_cache = (size_t)xcFilled_ * xcStride_;
    m.expert_cache_cap = (size_t)xcSlots_ * xcStride_;
    m.expert_hits = xcHits_;
    m.expert_loads = xcLoads_;
    m.expert_load_s = xcLoadT_;
  }
  m.gpu_allocated = dev_.currentAllocatedSize;
  m.gpu_budget = dev_.recommendedMaxWorkingSetSize;
  return m;
}

bool MetalModel::save_snapshot(int slot) {
  // all command buffers are complete when forward()/spec_* return, so plain copies of the shared buffers suffice
  const Config& c = c_;
  if (slot < 0 || slot >= opt_.snapshots) return false;
  if (pendingRestore_ >= 0) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb;
      Enc e = begin(cb);
      applyRestore(e);
      [e.e endEncoding];
      [cb commit];
      wait(cb);
    }
  }
  int NL = c.n_layers;
  if (snaps_.size() < (size_t)opt_.snapshots) snaps_.resize(opt_.snapshots);
  Snap& sn = snaps_[slot];
  size_t W = (size_t)c.hc * c.hidden * 4;
  // only valid right after a feeding forward: the pending MTP row is the last position, H in row hlastRow_
  if (mtpOn_ && (hist_.empty() || mtpPos_ != (int)hist_.size() - 1)) return sn.valid = false;
  if (sn.linS.empty()) {  // allocated on first use
    sn.linS.resize(NL); sn.linConv.resize(NL); sn.ple.resize(NL);
    for (int l = 0; l < NL; l++) {
      if (linS_[l]) { sn.linS[l] = fb(linS_[l].length / 4); sn.linConv[l] = fb(linConv_[l].length / 4); }
      if (pleConv_[l]) sn.ple[l] = fb(pleConv_[l].length / 4);
    }
    sn.H = fb((size_t)c.hc * c.hidden);
  }
  for (int l = 0; l < NL; l++) {
    if (linS_[l]) {
      memcpy(sn.linS[l].contents, linS_[l].contents, linS_[l].length);
      memcpy(sn.linConv[l].contents, linConv_[l].contents, linConv_[l].length);
    }
    if (pleConv_[l]) memcpy(sn.ple[l].contents, pleConv_[l].contents, pleConv_[l].length);
  }
  if (mtpOn_) memcpy(sn.H.contents, (char*)bHmIn.contents + (size_t)hlastRow_ * W, W);
  sn.hist = hist_;
  sn.lane = lane_;
  return sn.valid = true;
}

bool MetalModel::restore_snapshot(int slot) {
  if (slot < 0 || slot >= (int)snaps_.size() || !snaps_[slot].valid) return false;
  const Snap& sn = snaps_[slot];
  const Config& c = c_;
  set_lane(sn.lane);
  for (int l = 0; l < c.n_layers; l++) {
    if (linS_[l]) {
      memcpy(linS_[l].contents, sn.linS[l].contents, linS_[l].length);
      memcpy(linConv_[l].contents, sn.linConv[l].contents, linConv_[l].length);
    }
    if (pleConv_[l]) memcpy(pleConv_[l].contents, sn.ple[l].contents, pleConv_[l].length);
  }
  hist_ = sn.hist;
  specT_ = 0;
  pendingRestore_ = -1;
  if (mtpOn_) {
    size_t W = (size_t)c.hc * c.hidden * 4;
    memcpy((char*)bHmIn.contents + W, sn.H.contents, W);
    hlastRow_ = mtpRow_ = 1;
    mtpPos_ = (int)hist_.size() - 1;
  }
  return true;
}

void MetalModel::set_lane(int l) {
  if (l == lane_ || l < 0 || l >= opt_.lanes) return;
  if (laneHist_.size() < (size_t)opt_.lanes) laneHist_.resize(opt_.lanes);
  laneHist_[lane_] = std::move(hist_);
  hist_ = std::move(laneHist_[l]);
  laneHist_[l].clear();
  lane_ = l;
  pendingRestore_ = -1;
  specT_ = 0;
}

void MetalModel::recover() {
  for (auto& sn : snaps_) sn.valid = false;
  for (auto& h : laneHist_) h.clear();
  reset();
}

void MetalModel::reset() {
  pendingRestore_ = -1;
  hist_.clear();
  hlastRow_ = mtpRow_ = mtpPos_ = specT_ = 0;
  for (auto* v : {&linConv_, &linS_, &pleConv_})
    for (auto& b : *v)
      if (b) memset(b.contents, 0, b.length);
}

// ------------------------------------------------------------------ building blocks
void MetalModel::linear(const Enc& e, const Lin& L, id<MTLBuffer> x, size_t xOff, id<MTLBuffer> y, size_t yOff,
                        int T) {
  if (T >= 8) {
    e.buf(x, xOff, 0); e.buf(L.w, L.wOff, 1); e.buf(y, yOff, 2);
    e.bytes(GemmArgs{(uint32_t)T, (uint32_t)L.rows, (uint32_t)L.cols, (uint32_t)L.scols, L.fp8 ? 1u : 0u}, 3);
    e.buf(L.s ? L.s : L.w, L.s ? L.sOff : 0, 4);
    // tensor ops: output rows must be 128-byte strided (R % 32), 8-byte weight loads (K % 8), float4 X loads
    bool tc = gemmTc_ && L.rows % 32 == 0 && L.cols % 8 == 0 && xOff % 16 == 0 && yOff % 16 == 0 && L.wOff % 8 == 0;
    e.run2(tc ? "gemm_tc" : "gemm_w", (L.rows + 63) / 64, (T + 31) / 32, 128);
    return;
  }
  for (int t = 0; t < T; t += 4) {
    int n = std::min(4, T - t);
    e.buf(L.w, L.wOff, 0); e.buf(x, xOff + (size_t)t * L.cols * 4, 1); e.buf(y, yOff + (size_t)t * L.rows * 4, 2);
    e.bytes(GemvArgs{(uint32_t)L.rows, (uint32_t)L.cols, (uint32_t)L.scols, (uint32_t)n, (uint32_t)L.rows,
                     (uint32_t)L.cols}, 3);
    bool sk = L.rows < 2048 && L.cols >= 1024;  // few rows: split K across a whole threadgroup per row
    if (L.fp8) e.buf(L.s, L.sOff, 4);
    if (sk) e.run(L.fp8 ? "gemv_fp8_sk" : "gemv_bf16_sk", L.rows, 256);
    else e.run(L.fp8 ? "gemv_fp8" : "gemv_bf16", (L.rows + 7) / 8, 256);
  }
}

void MetalModel::rmsGroup(const Enc& e, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> out, int rows, int gsize,
                          int groups, size_t xOff) {
  e.buf(x, xOff, 0); e.buf(w, 0, 1); e.buf(out, 0, 2); e.u32(gsize, 3); e.u32(groups, 4); e.f32(c_.eps, 5);
  e.run("rms_group", rows, 256);
}

void MetalModel::gatedResidual(const Enc& e, const GRes& g, size_t Hoff, int T) {
  int hs = c_.hidden, hc = c_.hc;
  if (T <= kFusedT && fuse_ && !off("hc")) {  // 2 dispatches (grid y = token): norm+down+inject+silu, then up+sigmoid+mix
    const Lin& I = g.hasInject ? g.inject : g.down;
    HcArgs a{(uint32_t)hs, (uint32_t)hc, c_.eps, (uint32_t)g.down.rows, g.hasInject ? (uint32_t)g.inject.rows : 0u,
             g.down.fp8, (uint32_t)g.down.scols, I.fp8, (uint32_t)I.scols, (uint32_t)(hs * hc)};
    e.buf(bH, Hoff, 0); e.buf(g.norm, 0, 1); e.buf(g.down.w, g.down.wOff, 2);
    e.buf(g.down.s ? g.down.s : g.down.w, g.down.s ? g.down.sOff : 0, 3); e.buf(I.w, I.wOff, 4);
    e.buf(I.s ? I.s : I.w, I.s ? I.sOff : 0, 5); e.buf(bA, 0, 6); e.buf(bZ, 0, 7); e.buf(bR, 0, 8); e.bytes(a, 9);
    if (hcPart_ != 2) e.run2("hc_down", a.nd + a.ni, T, 256);
    HcUpArgs u{(uint32_t)hs, (uint32_t)hc, (uint32_t)g.up.cols, g.up.fp8, (uint32_t)g.up.scols};
    e.buf(bH, Hoff, 0); e.buf(g.norm, 0, 1); e.buf(g.up.w, g.up.wOff, 2);
    e.buf(g.up.s ? g.up.s : g.up.w, g.up.s ? g.up.sOff : 0, 3); e.buf(bA, 0, 4); e.buf(bR, 0, 5);
    e.buf(bMixed, 0, 6); e.bytes(u, 7);
    if (hcPart_ != 1) e.run2("hc_up_mix", (hs + 7) / 8, T, 256);
    return;
  }
  e.buf(bH, Hoff, 0); e.buf(g.norm, 0, 1); e.buf(bHn, 0, 2); e.u32(hs, 3); e.u32(hc, 4); e.f32(c_.eps, 5);
  e.run("rms_group", T * hc, 256);
  e.group();
  linear(e, g.down, bHn, 0, bA, 0, T);
  if (g.hasInject) linear(e, g.inject, bHn, 0, bZ, 0, T);
  e.end();
  e.buf(bA, 0, 0); e.f32(1.0f / hc, 1); e.u32(T * g.down.rows, 2); e.elems("silu_scale", T * g.down.rows);
  linear(e, g.up, bA, 0, bM, 0, T);
  e.buf(bM, 0, 0); e.buf(bHn, 0, 1); e.buf(bMixed, 0, 2); e.u32(hs, 3); e.u32(hc, 4); e.u32(T * hs, 5);
  e.elems("hc_mix", T * hs);
}

void MetalModel::inject(const Enc& e, int T) {
  long n = (long)T * c_.hc * c_.hidden;
  e.buf(bH, 0, 0); e.buf(bY, 0, 1); e.buf(bZ, 0, 2); e.u32(c_.hidden, 3); e.u32(c_.hc, 4); e.u32(n, 5);
  e.elems("hc_inject", n);
}

void MetalModel::deltanet(const Enc& e, int l, int T) {
  const LinW& w = L_[l].lin;
  const Config& c = c_;
  int C = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv, vd = c.lin_nv * c.lin_dv;
  e.group();
  linear(e, w.qkv, bMixed, 0, bQKV, 0, T);
  linear(e, w.z, bMixed, 0, bDZ, 0, T);
  linear(e, w.b, bMixed, 0, bDB, 0, T);
  linear(e, w.a, bMixed, 0, bDA, 0, T);
  e.end();
  bool ck = ck_ < (uint32_t)T && linSck_[l];
  e.buf(bQKV, 0, 0); e.buf(linConv_[l], 0, 1); e.buf(w.convW, 0, 2); e.u32(T, 3); e.u32(C, 4); e.u32(c.conv_k, 5);
  e.buf(ck ? linConvCk_[l] : linConv_[l], 0, 6); e.u32(ck ? ck_ : 0xFFFFFFFFu, 7);
  e.elems("dn_conv", C);
  bool reg = fuse_ && !off("dn") && c.lin_dk == 128 && c.lin_dv == 128;
  if (!reg) {
    e.buf(bQKV, 0, 0); e.u32(C, 1); e.u32(c.lin_nk, 2); e.u32(c.lin_dk, 3);
    e.run("dn_qk_norm", T * 2 * c.lin_nk, 32);
  }
  e.buf(bQKV, 0, 0); e.buf(bDZ, 0, 1); e.buf(bDB, 0, 2); e.buf(bDA, 0, 3); e.buf(linS_[l], 0, 4);
  e.buf(w.negA, 0, 5); e.buf(w.dtb, 0, 6); e.buf(w.normW, 0, 7); e.buf(bCore, 0, 8);
  e.bytes(DnArgs{(uint32_t)T, (uint32_t)C, (uint32_t)c.lin_nk, (uint32_t)c.lin_nv, (uint32_t)c.lin_dk,
                 (uint32_t)c.lin_dv, (uint32_t)vd, c.eps}, 9);
  e.buf(ck ? linSck_[l] : linS_[l], 0, 10); e.u32(ck ? ck_ : 0xFFFFFFFFu, 11);
  if (reg && dnChunk_ && T > kFusedT && !ck) {  // prefill: chunked form (16 tokens per step), then gated norm
    // chunk length 16 (32 measured slower: the per-lane triangular solve and the Gram products grow with L^2)
    e.run("dn_chunk16", c.lin_nv * (c.lin_dv / 32), 256);
    e.buf(bCore, 0, 0); e.buf(bDZ, 0, 1); e.buf(w.normW, 0, 2);
    e.bytes(DnArgs{(uint32_t)T, (uint32_t)C, (uint32_t)c.lin_nk, (uint32_t)c.lin_nv, (uint32_t)c.lin_dk,
                   (uint32_t)c.lin_dv, (uint32_t)vd, c.eps}, 3);
    e.run("dn_norm_gate", (long)T * c.lin_nv, 32);
  } else if (reg) e.run("dn_recurrent_reg", c.lin_nv, 1024);
  else e.run("dn_recurrent", c.lin_nv, (c.lin_dv + 31) / 32 * 32);
  linear(e, w.out, bCore, 0, bY, 0, T);
}

void MetalModel::attention(const Enc& e, int l, int T, int pos0) {
  const AttW& w = L_[l].att;
  const Config& c = c_;
  e.group();
  linear(e, w.q, bMixed, 0, bQG, 0, T);
  linear(e, w.k, bMixed, 0, bK, 0, T);
  linear(e, w.v, bMixed, 0, bV, 0, T);
  linear(e, w.idx, bMixed, 0, bIQK, 0, T);
  e.end();
  int G = c.idx_ratio;
  AttnArgs a{(uint32_t)T, (uint32_t)pos0, (uint32_t)c.n_heads, (uint32_t)c.n_kv, (uint32_t)c.head_dim,
             (uint32_t)c.rot_dim, c.rope_theta, c.eps, (uint32_t)c.idx_heads, (uint32_t)c.idx_dim, (uint32_t)G,
             (uint32_t)(c.idx_budget / G), (uint32_t)maxSel_, (uint32_t)c.mrope_h, (uint32_t)c.mrope_w};
  e.buf(bQG, 0, 0); e.buf(bK, 0, 1); e.buf(bV, 0, 2); e.buf(bQ, 0, 3); e.buf(bGate, 0, 4);
  e.buf(kCache_[l], kvOff(), 5); e.buf(vCache_[l], kvOff(), 6); e.buf(w.qn, 0, 7); e.buf(w.kn, 0, 8); e.bytes(a, 9);
  e.buf(ropeBuf_, ropeOff(), 10);
  e.run("attn_prep", T * (c.n_heads + c.n_kv), 256);
  e.buf(bIQK, 0, 0); e.buf(bIQ, 0, 1); e.buf(ikCache_[l], ikOff(), 2); e.buf(w.iqn, 0, 3); e.bytes(a, 4); e.buf(ropeBuf_, ropeOff(), 5);
  e.run("idx_prep", T * (c.idx_heads + 1), 128);
  int g0 = pos0 / G, g1 = (pos0 + T) / G;
  if (g1 > g0) {
    e.buf(ikCache_[l], ikOff(), 0); e.buf(kcCache_[l], kcOff(), 1); e.buf(w.ikn, 0, 2); e.bytes(a, 3); e.u32(g0, 4);
    e.buf(ropeBuf_, ropeOff(), 5);
    e.run("idx_compress", g1 - g0, 128);
  }
  // score + select in sub-batches of kScoreRows queries (bounded score scratch at long context / big chunks)
  for (int t0 = 0; t0 < T; t0 += kScoreRows) {
    int tb = std::min(kScoreRows, T - t0);
    AttnArgs b = a;
    b.T = tb;
    b.pos0 = pos0 + t0;
    int gb1 = (pos0 + t0 + tb) / G;
    size_t iqOff = (size_t)t0 * c.idx_heads * c.idx_dim * 4;
    if (gb1 > (int)a.gbudget && !(attnSkip_ & 1)) {
      e.buf(bIQ, iqOff, 0); e.buf(kcCache_[l], kcOff(), 1); e.buf(bSC, 0, 2); e.bytes(b, 3); e.u32(maxGroups_, 4);
      e.run2("qsa_score", (gb1 + 255) / 256, tb, 256);
    }
    e.buf(bIQ, iqOff, 0); e.buf(kcCache_[l], kcOff(), 1); e.buf(bSC, 0, 2); e.buf(bSel, (size_t)t0 * maxSel_ * 4, 3);
    e.buf(bCnt, (size_t)t0 * 4, 4); e.bytes(b, 5); e.u32(maxGroups_, 6);
    if (!(attnSkip_ & 2)) e.run("qsa_select", tb, 1024);
  }
  e.buf(bQ, 0, 0); e.buf(kCache_[l], kvOff(), 1); e.buf(vCache_[l], kvOff(), 2); e.buf(bSel, 0, 3); e.buf(bCnt, 0, 4);
  e.buf(bGate, 0, 5); e.buf(bAttn, 0, 6); e.bytes(a, 7);
  if (!(attnSkip_ & 4)) {
    // flash-decoding split for small T once the attended set is large enough to be worth it
    int nmax = std::max(pos0 + T, 1);
    int S = T <= kSplitT ? std::min(kMaxSplit, std::max(1, std::min(nmax, maxSel_) / (gqa_ ? 64 : 128))) : 1;
    static const int forceS = getenv("FQ_SPLIT") ? atoi(getenv("FQ_SPLIT")) : 0;
    if (forceS && T <= kSplitT) S = forceS;
    e.buf(bAttnPart, 0, 8); e.u32(S, 9);
    uint32_t sdiv[2] = {forceS ? 0u : (uint32_t)(gqa_ ? 64 : 128), (uint32_t)kMaxSplit};
    e.bytes(sdiv, 10);
    if (attnMma_ && S == 1 && T > kFusedT && c.head_dim == 256 && c.n_heads == 8 * c.n_kv)
      e.run("attn_gqa_mma", T * c.n_kv, 256);  // prefill: matrix-product attention
    else if (gqa_) e.run2("attn_gqa", T * c.n_kv, S, 256);
    else e.run2("attn_fwd", T * c.n_heads, S, 256);
    if (S > 1) {
      e.buf(bAttnPart, 0, 0); e.buf(bGate, 0, 1); e.buf(bAttn, 0, 2); e.bytes(a, 3); e.u32(S, 4);
      e.buf(bCnt, 0, 5); e.bytes(sdiv, 6);
      e.run("attn_combine", T * c.n_heads, 256);
    }
  }
  linear(e, w.o, bAttn, 0, bY, 0, T);
}

void MetalModel::sharedExpert(const Enc& e, const MoW& m, int T, bool withRouter) {
  const Config& c = c_;
  e.group();
  linear(e, m.shGate, bMixed, 0, bSG, 0, T);
  linear(e, m.shUp, bMixed, 0, bSU, 0, T);
  linear(e, m.shG, bMixed, 0, bSGate, 0, T);
  if (withRouter) linear(e, m.router, bMixed, 0, bLogitsE, 0, T);
  e.end();
  e.group();
  e.buf(bSG, 0, 0); e.buf(bSU, 0, 1); e.buf(bSG, 0, 2); e.u32(T * c.shared_inter, 3);
  e.elems("silu_mul", T * c.shared_inter);
  if (withRouter && T <= moeDecT_) {
    e.buf(bLogitsE, 0, 0); e.buf(bIds, 0, 1); e.buf(bWts, 0, 2); e.u32(c.n_experts, 3); e.u32(c.top_k, 4);
    e.u32(c.norm_topk ? 1 : 0, 5); e.buf(bSGate, 0, 6); e.u32(0xFFFFFFFFu, 7);
    e.run("router_topk", T, 256);
  }
  e.end();
}

// T <= 4 tokens, routing on the GPU (no CPU sync)
// expert cache: the next MoE layer's router applied to this layer's MoE input; its top-k (bIdsP) is read at the sync
// and prefetched. Returns the number of predicted entries.
int MetalModel::xcPredictEnc(const Enc& e, int T) {
  const Config& c = c_;
  if (!xc_ || !xcPredict_ || moeLayer_ + 1 >= (int)L_.size() || xcSyncFree(moeLayer_ + 1)) return 0;
  if (T * (c.top_k + 1) > 64) return 0;  // bulk call (ensureExperts reads the whole next layer anyway)
  linear(e, L_[moeLayer_ + 1].moe.router, bMixed, 0, bLogitsP, 0, T);
  e.buf(bLogitsP, 0, 0); e.buf(bIdsP, 0, 1); e.buf(bWtsP, 0, 2); e.u32(c.n_experts, 3); e.u32(c.top_k, 4);
  e.u32(0, 5); e.buf(bSGate, 0, 6); e.u32(0xFFFFFFFFu, 7);
  e.run("router_topk", T, 256);
  return T * c.top_k;
}

void MetalModel::moeDecode(__strong id<MTLCommandBuffer>& cb, Enc& e, const MoW& m, int T) {
  const Config& c = c_;
  if (sharedSlot_) {  // router + shared gate -> top-k (+ shared slot) -> gate_up(K+1) -> down(K+1): 5 dispatches
    e.group();
    linear(e, m.router, bMixed, 0, bLogitsE, 0, T);
    linear(e, m.shG, bMixed, 0, bSGate, 0, T);
    e.end();
    e.buf(bLogitsE, 0, 0); e.buf(bIds, 0, 1); e.buf(bWts, 0, 2); e.u32(c.n_experts, 3); e.u32(c.top_k, 4);
    e.u32(c.norm_topk ? 1 : 0, 5); e.buf(bSGate, 0, 6); e.u32(c.n_experts, 7);
    e.run("router_topk", T, 256);
    if (xc_ && !xcSyncFree(moeLayer_)) xcSync(cb, e, T * (c.top_k + 1), xcPredictEnc(e, T));
    MoeArgs a{(uint32_t)c.hidden, (uint32_t)c.moe_inter, (uint32_t)c.top_k + 1, (uint32_t)m.gate[0].scols,
              (uint32_t)m.down[0].scols, 0, (uint32_t)T};
    e.buf(m.table, 0, 0); e.buf(bIds, 0, 1); e.buf(bMixed, 0, 2); e.buf(bMoeH, 0, 3); e.bytes(a, 4);
    e.run("moe_gate_up", (T * a.K * c.moe_inter + 7) / 8, 256);
    e.buf(m.table, 0, 0); e.buf(bIds, 0, 1); e.buf(bWts, 0, 2); e.buf(bMoeH, 0, 3); e.buf(bY, 0, 4); e.bytes(a, 5);
    e.run("moe_down", (T * c.hidden + 7) / 8, 256);
    return;
  }
  sharedExpert(e, m, T, true);  // also router logits + top-k
  if (xc_ && !xcSyncFree(moeLayer_)) xcSync(cb, e, T * c.top_k, xcPredictEnc(e, T));
  MoeArgs a{(uint32_t)c.hidden, (uint32_t)c.moe_inter, (uint32_t)c.top_k, (uint32_t)m.gate[0].scols,
            (uint32_t)m.down[0].scols, 1, (uint32_t)T};
  e.group();
  linear(e, m.shDown, bSG, 0, bY, 0, T);
  e.buf(m.table, 0, 0); e.buf(bIds, 0, 1); e.buf(bMixed, 0, 2); e.buf(bMoeH, 0, 3); e.bytes(a, 4);
  e.run("moe_gate_up", (T * c.top_k * c.moe_inter + 7) / 8, 256);
  e.end();
  e.buf(bY, 0, 0); e.buf(bSGate, 0, 1); e.u32(c.hidden, 2); e.u32(T * c.hidden, 3);
  e.elems("row_sigmoid_scale", T * c.hidden);
  e.buf(m.table, 0, 0); e.buf(bIds, 0, 1); e.buf(bWts, 0, 2); e.buf(bMoeH, 0, 3); e.buf(bY, 0, 4); e.bytes(a, 5);
  e.run("moe_down", (T * c.hidden + 7) / 8, 256);
}

// router logits -> CPU top-k/grouping (one sync per layer) -> per-expert batched GEMMs
void MetalModel::moePrefill(__strong id<MTLCommandBuffer>& cb, Enc& e, const MoW& m, int T) {
  const Config& c = c_;
  int E = c.n_experts, K = c.top_k, hs = c.hidden, I = c.moe_inter;
  sharedExpert(e, m, T, true);
  linear(e, m.shDown, bSG, 0, bY, 0, T);
  e.buf(bY, 0, 0); e.buf(bSGate, 0, 1); e.u32(c.hidden, 2); e.u32(T * c.hidden, 3);
  e.elems("row_sigmoid_scale", T * c.hidden);
  [e.e endEncoding];
  [cb commit];
  wait(cb);
  const float* lg = (const float*)bLogitsE.contents;
  std::vector<std::vector<std::tuple<int, float, int>>> toks(E);  // (token, weight, slot)
  std::vector<float> p(E);
  for (int t = 0; t < T; t++) {
    const float* row = lg + (size_t)t * E;
    float mx = -INFINITY, sum = 0;
    for (int i = 0; i < E; i++) mx = std::max(mx, row[i]);
    for (int i = 0; i < E; i++) { p[i] = std::exp(row[i] - mx); sum += p[i]; }
    int ci[64];
    float cw[64], ws = 0;
    for (int k = 0; k < K; k++) {
      int bi = 0;
      float bv = -1;
      for (int i = 0; i < E; i++)
        if (p[i] > bv) { bv = p[i]; bi = i; }
      ci[k] = bi; cw[k] = bv / sum; ws += cw[k]; p[bi] = -2;
    }
    for (int k = 0; k < K; k++) toks[ci[k]].push_back({t, c.norm_topk ? cw[k] / ws : cw[k], k});
    if (expLog_) { logIds_.insert(logIds_.end(), ci, ci + K); logW_.insert(logW_.end(), cw, cw + K); }
  }
  if (xc_) {
    std::vector<int> used;
    for (int ex = 0; ex < E; ex++)
      if (!toks[ex].empty()) used.push_back(ex);
    ensureExperts(moeLayer_, used.data(), (int)used.size());
  }
  if (expLog_) {
    int32_t hdr[2] = {moeLayer_, T};
    std::vector<uint8_t> ids(logIds_.begin(), logIds_.end());
    fwrite(hdr, 4, 2, expLog_); fwrite(ids.data(), 1, ids.size(), expLog_); fwrite(logW_.data(), 4, logW_.size(), expLog_);
    fflush(expLog_);
    logIds_.clear(); logW_.clear();
  }
  e = begin(cb);
  if (moeGrouped_) {
    // rows sorted by expert (tokens ascending within an expert); pos/w in (token, slot) order for the combine
    auto idx = (uint32_t*)bIdxE.contents;
    auto pos = (uint32_t*)bPosE.contents;
    auto wv = (float*)bWE.contents;
    struct Tile { uint32_t e, r0, n, pad; };
    auto tiles = (Tile*)bTilesE.contents;
    // tiles of <= 32 rows of one expert, also cut at pass boundaries (multiples of moePassRows_)
    const uint32_t P = (uint32_t)moePassRows_;
    std::vector<uint32_t> passTile{0};  // first tile of each pass
    uint32_t base = 0, nt = 0;
    for (int ex = 0; ex < E; ex++) {
      int n = (int)toks[ex].size();
      for (int i = 0; i < n; i++) {
        auto [t, w, k] = toks[ex][i];
        idx[base + i] = t;
        pos[t * K + k] = base + i;
        wv[t * K + k] = w;
      }
      for (uint32_t r = base; r < base + n;) {
        uint32_t end = std::min({r + 32, base + (uint32_t)n, (r / P + 1) * P});
        if (r % P == 0 && r > 0 && passTile.back() != nt) passTile.push_back(nt);
        tiles[nt++] = {(uint32_t)ex, r, end - r, 0};
        r = end;
      }
      base += n;
    }
    passTile.push_back(nt);
    MoeArgs a{(uint32_t)hs, (uint32_t)I, (uint32_t)K, (uint32_t)m.gate[0].scols, (uint32_t)m.down[0].scols, 0,
              (uint32_t)T};
    e.buf(m.table, 0, 0); e.buf(bTilesE, 0, 1); e.buf(bIdxE, 0, 2); e.buf(bMixed, 0, 3); e.buf(bMoeHG, 0, 4);
    e.bytes(a, 5);
    e.run2("moe_gu_tc", I / 64, nt, 128);
    for (size_t q = 0; q + 1 < passTile.size(); q++) {
      uint32_t t0 = passTile[q], t1 = passTile[q + 1];
      if (t0 == t1) continue;
      uint32_t lo = tiles[t0].r0 / P * P;
      e.buf(m.table, 0, 0); e.buf(bTilesE, (size_t)t0 * sizeof(Tile), 1); e.buf(bMoeHG, 0, 2); e.buf(bMoeD, 0, 3);
      e.bytes(a, 4); e.u32(lo, 5);
      e.run2("moe_dn_tc", hs / 64, t1 - t0, 128);
      uint32_t range[2] = {lo, lo + P};
      e.buf(bMoeD, 0, 0); e.buf(bPosE, 0, 1); e.buf(bWE, 0, 2); e.buf(bY, 0, 3); e.u32(hs, 4); e.u32(K, 5);
      e.u32(T * hs, 6); e.bytes(range, 7);
      e.elems("moe_combine", (long)T * hs);
    }
    return;
  }
  auto idx = (uint32_t*)bIdxE.contents;
  auto wv = (float*)bWE.contents;
  size_t base = 0;
  for (int ex = 0; ex < E; ex++) {
    int n = (int)toks[ex].size();
    if (!n) continue;
    for (int i = 0; i < n; i++) { idx[base + i] = std::get<0>(toks[ex][i]); wv[base + i] = std::get<1>(toks[ex][i]); }
    e.buf(bMixed, 0, 0); e.buf(bIdxE, base * 4, 1); e.buf(bXe, 0, 2); e.u32(hs, 3); e.u32(n * hs, 4);
    e.elems("gather_rows", n * hs);
    linear(e, m.gate[ex], bXe, 0, bGe, 0, n);
    linear(e, m.up[ex], bXe, 0, bUe, 0, n);
    e.buf(bGe, 0, 0); e.buf(bUe, 0, 1); e.buf(bGe, 0, 2); e.u32(n * I, 3); e.elems("silu_mul", n * I);
    linear(e, m.down[ex], bGe, 0, bDe, 0, n);
    e.buf(bDe, 0, 0); e.buf(bIdxE, base * 4, 1); e.buf(bWE, base * 4, 2); e.buf(bY, 0, 3); e.u32(hs, 4);
    e.u32(n * hs, 5);
    e.elems("scatter_add_rows", n * hs);
    base += n;
  }
}

void MetalModel::pleRows(const PleW& p, const int* tk, int pos0, int T, int64_t* rows) const {
  const Config& c = c_;
  int n = c.ngram_size, hpn = c.heads_per_ngram, eos = c.eos;
  for (int t = 0; t < T; t++) {
    int pos = pos0 + t;
    auto tok = [&](int s) -> int64_t {
      if (s == 0) return realTok(tk[pos]);
      if (pos - s < 0) return eos;
      for (int j = pos - s; j < pos; j++)
        if (tk[j] == eos) return eos;
      return realTok(tk[pos - s]);
    };
    for (int ng = 2; ng <= n; ng++) {
      uint64_t mixed = (uint64_t)tok(0) * (uint64_t)p.mult[0];
      for (int q = 1; q < ng; q++) mixed ^= (uint64_t)tok(q) * (uint64_t)p.mult[q];
      int64_t sm = (int64_t)mixed;
      for (int h = 0; h < hpn; h++) {
        int hi = (ng - 2) * hpn + h;
        int64_t r = sm % p.sizes[hi];
        if (r < 0) r += p.sizes[hi];
        *rows++ = r + p.offsets[hi];
      }
    }
  }
}

static inline uint8_t touch(const uint8_t* a) { return *(const volatile uint8_t*)a; }

void MetalModel::prefetch(const int* ids, int T, int nb) {
  if (!pleW_ || !io_ || io_->threads() == 0 || T <= 0) return;
  const PleW& p = *pleW_;
  int nr = (c_.ngram_size - 1) * c_.heads_per_ngram;
  nb = std::min(nb, c_.ngram_size - 1);
  auto rows = std::make_shared<std::vector<int64_t>>((size_t)T * nr);
  pleRows(p, ids - nb, nb, T, rows->data());
  // touch the first and last byte of each row (a row may straddle pages) so the pages are read into the page cache
  constexpr int kRowsPerTask = 64;
  int R = (int)rows->size();
  io_->background((R + kRowsPerTask - 1) / kRowsPerTask, [this, rows, R, &p](int k) {
    uint8_t acc = 0;
    for (int i = k * kRowsPerTask, e = std::min(R, i + kRowsPerTask); i < e; i++) {
      const uint8_t* a = pleSrc(p, (*rows)[i]);
      acc ^= touch(a) ^ touch(a + p.rowDim - 1);
    }
    (void)acc;
  });
}

void MetalModel::ple(const Enc& e, int l, const PleW& p, int T) {
  const Config& c = c_;
  int hs = c.hidden, hc = c.hc, W = hs * hc, D = c.ple_embed_dim, n = c.ngram_size;
  int p0 = (int)hist_.size() - T, nr = (n - 1) * c.heads_per_ngram;
  float* ev = (float*)bPleE.contents;
  double tg0 = pleStat_ ? now_s() : 0;
  struct rusage ru0;
  if (pleStat_) getrusage(RUSAGE_SELF, &ru0);
  int R = T * nr;
  pleRowBuf_.resize(R);
  pleRows(p, hist_.data(), p0, T, pleRowBuf_.data());
  const int64_t* rows = pleRowBuf_.data();
  auto gather = [&](int i) {  // row i = token i / nr, column i % nr of the embedding
    const uint8_t* src = pleSrc(p, rows[i]);
    float* dst = ev + (size_t)(i / nr) * D + (size_t)(i % nr) * p.rowDim;
    for (int j = 0; j < p.rowDim; j++) dst[j] = fp8e4m3_to_f32(src[j]) * p.scale;
  };
  // Pages not in memory fault one at a time on this thread (~250 us each from the SSD); read them from many threads
  // at once instead. Decode-sized chunks check residency first so the warm case stays on this thread.
  bool par = io_ && io_->threads() > 0;
  if (par && T <= kFusedT) {
    static const uintptr_t pg = (uintptr_t)getpagesize();
    par = false;
    for (int i = 0; i < R && !par; i++) {
      uintptr_t a = (uintptr_t)pleSrc(p, rows[i]);
      for (uintptr_t b : {a & ~(pg - 1), (a + p.rowDim - 1) & ~(pg - 1)}) {
        char v = 0;
        if (mincore((void*)b, 1, &v) != 0 || !(v & MINCORE_INCORE)) { par = true; break; }
      }
    }
  }
  if (par) {
    int per = T <= kFusedT ? 1 : 32;
    io_->parallel_for((R + per - 1) / per, [&](int k) {
      for (int i = k * per, e2 = std::min(R, i + per); i < e2; i++) gather(i);
    });
  } else {
    for (int i = 0; i < R; i++) gather(i);
  }
  if (pleStat_) {
    struct rusage ru1;
    getrusage(RUSAGE_SELF, &ru1);
    double dt = now_s() - tg0;
    (T <= kFusedT ? pleDecT_ : plePreT_) += dt;
    (T <= kFusedT ? pleDecTok_ : plePreTok_) += T;
    (T <= kFusedT ? pleDecFlt_ : plePreFlt_) += ru1.ru_majflt - ru0.ru_majflt;
  }
  e.group();
  linear(e, p.key, bPleE, 0, bPleKey, 0, T);
  linear(e, p.value, bPleE, 0, bPleVal, 0, T);
  rmsGroup(e, bH, p.normQuery, bPleQn, T * hc, hs, hc);
  e.end();
  rmsGroup(e, bPleKey, p.normKey, bPleKey, T * hc, hs, hc);
  e.buf(bPleKey, 0, 0); e.buf(bPleQn, 0, 1); e.buf(bPleVal, 0, 2); e.buf(bPleGV, 0, 3); e.u32(hs, 4); e.u32(hc, 5);
  e.run("ple_gate", T * hc, 256);
  rmsGroup(e, bPleGV, p.normConv, bPleGVN, T * hc, hs, hc);
  e.buf(bPleGVN, 0, 0); e.buf(bPleGV, 0, 1); e.buf(pleConv_[l], 0, 2); e.buf(p.convW, 0, 3); e.buf(bH, 0, 4);
  e.u32(T, 5); e.u32(W, 6); e.u32(c.ple_conv_k, 7); e.u32(n, 8);
  bool ck = ck_ < (uint32_t)T && pleConvCk_[l];
  e.buf(ck ? pleConvCk_[l] : pleConv_[l], 0, 9); e.u32(ck ? ck_ : 0xFFFFFFFFu, 10);
  e.elems("ple_conv", W);
}

// one MTP-head layer over T rows: H rows [hrow0, hrow0+T) of bHmIn (main-model H at positions pos0..) combined with
// the embeddings of the next tokens; leaves the MTP H in bH
void MetalModel::mtpLayer(__strong id<MTLCommandBuffer>& cb, Enc& e, id<MTLBuffer> hbuf, int hrow0, int T,
                          size_t embOff, int pos0) {
  const Config& c = c_;
  int hs = c.hidden, hc = c.hc, W = hs * hc, l = c.n_layers;
  const LayW& L = L_[l];
  e.buf(bEmb_, embOff, 0); e.buf(bIota_, 0, 1); e.buf(bXe, 0, 2); e.u32(hs, 3); e.u32(1, 4); e.u32(T * hs, 5);
  e.elems("embed", (long)T * hs);
  e.group();
  rmsGroup(e, bXe, normEmb_, bXe, T, hs, 1);
  rmsGroup(e, hbuf, normHid_, bHn, T * hc, hs, hc, (size_t)hrow0 * W * 4);
  e.end();
  e.group();
  linear(e, fcHid_, bHn, 0, bM, 0, T * hc);
  linear(e, fcEmb_, bXe, 0, bDe, 0, T);
  e.end();
  e.buf(bM, 0, 0); e.buf(bDe, 0, 1); e.buf(bH, 0, 2); e.u32(hs, 3); e.u32(hc, 4); e.u32((long)T * W, 5);
  e.elems("mtp_combine", (long)T * W);
  gatedResidual(e, L.attnHC, 0, T);
  attention(e, l, T, pos0);
  inject(e, T);
  gatedResidual(e, L.mlpHC, 0, T);
  moeLayer_ = l;
  if (T <= moeDecT_) moeDecode(cb, e, L.moe, T);
  else moePrefill(cb, e, L.moe, T);
  inject(e, T);
}

void MetalModel::fillRope(int pos0, int T) {
  uint32_t* R = (uint32_t*)((char*)ropeBuf_.contents + ropeOff());
  int cap = opt_.max_context + 16;
  auto next = [&](int p) -> uint32_t {  // first position after row p-1
    if (p == 0) return 0;
    const uint32_t* q = R + (size_t)(p - 1) * 3;
    return std::max(q[0], std::max(q[1], q[2])) + 1;
  };
  for (int p = pos0; p < pos0 + T; p++) {
    int id = hist_[p], k = 0;
    uint32_t* q = R + (size_t)p * 3;
    const ImageEntry* im = id >= c_.vocab && store_ ? store_->lookup(id, &k) : nullptr;
    if (im) {  // image token k: (start, start + row, start + column), start = next position at the image's first token
      uint32_t s = k > 0 && p - k >= 0 && hist_[p - k] == im->base ? R[(size_t)(p - k) * 3] : next(p);
      q[0] = s;
      q[1] = s + k / im->gw;
      q[2] = s + k % im->gw;
    } else {
      q[0] = q[1] = q[2] = next(p);
    }
  }
  // rows past the chunk (MTP drafts, speculative verification) continue as text
  for (int p = pos0 + T; p < std::min(pos0 + T + 16, cap); p++) {
    uint32_t v = next(p);
    R[(size_t)p * 3] = R[(size_t)p * 3 + 1] = R[(size_t)p * 3 + 2] = v;
  }
}

void MetalModel::loadVision() {
  const auto& v = c_.vis;
  const std::string P = "model.visual.";
  FQ_CHECK(v.hidden / v.heads == 72, "vision head_dim %d unsupported (kernel is built for 72)\n", v.hidden / v.heads);
  FQ_CHECK(v.out == c_.hidden, "vision output %d != hidden %d\n", v.out, c_.hidden);
  auto W = std::make_unique<VisW>();
  {
    auto& t = st_->get(P + "patch_embed.proj.weight");  // conv3d [hidden, 3, temporal, patch, patch] = linear
    FQ_CHECK(t.dtype == DType::BF16 && t.file_offset % 8 == 0, "patch_embed weight: unsupported layout\n");
    W->patch.rows = (int)t.shape[0];
    W->patch.cols = (int)(t.numel() / t.shape[0]);
    W->patch.w = fileBuf(t.file);
    W->patch.wOff = t.file_offset;
    FQ_CHECK(W->patch.cols == 3 * v.temporal * v.patch * v.patch, "patch_embed shape mismatch\n");
  }
  W->patchb = vec(P + "patch_embed.proj.bias");
  W->pos = floats(P + "pos_embed.weight");
  W->blocks.resize(v.depth);
  for (int i = 0; i < v.depth; i++) {
    std::string b = P + "blocks." + std::to_string(i) + ".";
    VisBlock& B = W->blocks[i];
    B.qkv = lin(b + "attn.qkv"); B.proj = lin(b + "attn.proj");
    B.fc1 = lin(b + "mlp.linear_fc1"); B.fc2 = lin(b + "mlp.linear_fc2");
    B.n1w = vec(b + "norm1.weight"); B.n1b = vec(b + "norm1.bias");
    B.n2w = vec(b + "norm2.weight"); B.n2b = vec(b + "norm2.bias");
    B.qkvb = vec(b + "attn.qkv.bias"); B.projb = vec(b + "attn.proj.bias");
    B.fc1b = vec(b + "mlp.linear_fc1.bias"); B.fc2b = vec(b + "mlp.linear_fc2.bias");
  }
  W->mnw = vec(P + "merger.norm.weight"); W->mnb = vec(P + "merger.norm.bias");
  W->m1 = lin(P + "merger.linear_fc1"); W->m2 = lin(P + "merger.linear_fc2");
  W->m1b = vec(P + "merger.linear_fc1.bias"); W->m2b = vec(P + "merger.linear_fc2.bias");
  vis_ = std::move(W);
  bOvr = lazyBuf((size_t)opt_.max_chunk * c_.hidden * 4);
  bOvrRows = fb(opt_.max_chunk);
}

bool MetalModel::encode_image(const float* px, int gh, int gw, std::vector<float>& out) {
  if (!vis_) return false;
  const auto& v = c_.vis;
  const VisW& W = *vis_;
  int m = v.merge, N = gh * gw, Np = (N + 31) / 32 * 32, D = v.hidden, F = v.inter, M = N / (m * m), O = v.out;
  int hd = D / v.heads, K = W.patch.cols, side = (int)std::lround(std::sqrt((double)v.n_pos));
  FQ_CHECK(gh % m == 0 && gw % m == 0 && N > 0, "bad image grid %dx%d\n", gh, gw);
  @autoreleasepool {
    auto buf = [&](size_t nfloats) {
      return [dev_ newBufferWithLength:std::max<size_t>(nfloats * 4, 16) options:MTLResourceStorageModeShared];
    };
    id<MTLBuffer> bIn = buf((size_t)N * K), bX = buf((size_t)Np * D), bXn = buf((size_t)Np * D),
                  bQKV = buf((size_t)Np * 3 * D), bQv = buf((size_t)Np * D), bKv = buf((size_t)Np * D),
                  bVv = buf((size_t)Np * D), bO = buf((size_t)Np * D), bF = buf((size_t)Np * F),
                  bPos = buf((size_t)N * D), bRp = buf((size_t)Np * 2), bOut = buf((size_t)M * O);
    memcpy(bIn.contents, px, (size_t)N * K * 4);
    // learned position grid (interpolated) and the patch (row, column) for the 2D rope
    vision_grid(W.pos.data(), side, D, gh, gw, m, (float*)bPos.contents, (uint32_t*)bRp.contents);
    id<MTLCommandBuffer> cb;
    Enc e = begin(cb);
    auto ln = [&](id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> y, int rows) {
      e.buf(x, 0, 0); e.buf(w, 0, 1); e.buf(b, 0, 2); e.buf(y, 0, 3); e.u32(D, 4); e.f32(1e-6f, 5);
      e.run("vis_layernorm", rows, 256);
    };
    auto biasAct = [&](id<MTLBuffer> y, id<MTLBuffer> b, int cols, long n, int act) {
      e.buf(y, 0, 0); e.buf(b, 0, 1); e.u32(cols, 2); e.u32(n, 3); e.u32(act, 4);
      e.elems("vis_bias_act", n);
    };
    auto biasRes = [&](id<MTLBuffer> x, id<MTLBuffer> y, id<MTLBuffer> b) {
      e.buf(x, 0, 0); e.buf(y, 0, 1); e.buf(b, 0, 2); e.u32(D, 3); e.u32((long)N * D, 4);
      e.elems("vis_bias_residual", (long)N * D);
    };
    linear(e, W.patch, bIn, 0, bX, 0, N);
    biasRes(bX, bPos, W.patchb);
    VisArgs a{(uint32_t)N, (uint32_t)Np, (uint32_t)v.heads, (uint32_t)hd, v.theta, 1.0f / std::sqrt((float)hd)};
    for (const VisBlock& B : W.blocks) {
      ln(bX, B.n1w, B.n1b, bXn, N);
      linear(e, B.qkv, bXn, 0, bQKV, 0, N);
      e.buf(bQKV, 0, 0); e.buf(B.qkvb, 0, 1); e.buf(bRp, 0, 2); e.buf(bQv, 0, 3); e.buf(bKv, 0, 4); e.buf(bVv, 0, 5);
      e.bytes(a, 6);
      e.elems("vis_qkv_rope", (long)Np * v.heads * (hd / 2));
      e.buf(bQv, 0, 0); e.buf(bKv, 0, 1); e.buf(bVv, 0, 2); e.buf(bO, 0, 3); e.bytes(a, 4);
      e.run2("vis_attn", Np / 32, v.heads, 128);
      linear(e, B.proj, bO, 0, bXn, 0, N);
      biasRes(bX, bXn, B.projb);
      ln(bX, B.n2w, B.n2b, bXn, N);
      linear(e, B.fc1, bXn, 0, bF, 0, N);
      biasAct(bF, B.fc1b, F, (long)N * F, 1);
      linear(e, B.fc2, bF, 0, bXn, 0, N);
      biasRes(bX, bXn, B.fc2b);
    }
    // merger: LayerNorm per patch, then each 2x2 block (4 consecutive rows) as one 4*hidden vector
    ln(bX, W.mnw, W.mnb, bXn, N);
    linear(e, W.m1, bXn, 0, bF, 0, M);
    biasAct(bF, W.m1b, W.m1.rows, (long)M * W.m1.rows, 2);
    linear(e, W.m2, bF, 0, bOut, 0, M);
    biasAct(bOut, W.m2b, O, (long)M * O, 0);
    [e.e endEncoding];
    [cb commit];
    wait(cb);
    const float* r = (const float*)bOut.contents;
    out.assign(r, r + (size_t)M * O);
  }
  return true;
}

void MetalModel::run(const int* ids, int T, std::vector<float>& logits, bool all_logits, bool mtpFeed) {
  const Config& c = c_;
  FQ_CHECK(T > 0 && T <= opt_.max_chunk, "chunk too large (%d > %d)\n", T, opt_.max_chunk);
  FQ_CHECK((int)hist_.size() + T <= opt_.max_context, "context overflow (raise --ctx)\n");
  @autoreleasepool {
    double tRun0 = now_s(), tEnc = 0, load0 = xcLoadT_;
    long loads0 = xcLoads_;
    int pos0 = (int)hist_.size();
    long W = (long)c.hc * c.hidden;
    hist_.insert(hist_.end(), ids, ids + T);
    auto tk = (uint32_t*)bTok.contents;
    for (int i = 0; i < T; i++) tk[i] = realTok(ids[i]);
    const size_t embMain = stageEmbed(tk, T, 0);
    fillRope(pos0, T);
    id<MTLCommandBuffer> cb;
    Enc e = begin(cb);
    applyRestore(e);
    if (mtpOn_ && mtpFeed && pos0 > 0) {
      // MTP rows still pending before the chunk (left by speculative steps that ended without a draft): their
      // next tokens are known now, so feed them to the MTP layer's cache. Row pos0-1 is fed inline below.
      int k = pos0 - 1 - mtpPos_;
      if (k > 0 && k <= kFusedT) {
        auto mt = (uint32_t*)bMtpTok.contents;
        for (int i = 0; i < k; i++) mt[i] = realTok(hist_[mtpPos_ + 1 + i]);
        mtpLayer(cb, e, bHmIn, mtpRow_, k, stageEmbed(mt, k, 1), mtpPos_);
      }
    }
    if (mtpOn_ && hlastRow_ > 0) {  // bHmIn row 0 = H of the token before this chunk
      e.buf(bHmIn, (size_t)hlastRow_ * W * 4, 0); e.buf(bHmIn, 0, 1); e.u32(W, 2);
      e.elems("copy_f32", W);
    }
    long n = (long)T * W;
    e.buf(bEmb_, embMain, 0); e.buf(bIota_, 0, 1); e.buf(bH, 0, 2); e.u32(c.hidden, 3); e.u32(c.hc, 4);
    e.u32(n, 5);
    e.elems("embed", n);
    {  // image tokens: embeddings from the vision tower instead of the token table
      int nOv = 0;
      for (int i = 0; i < T; i++) {
        if (ids[i] < c.vocab) continue;
        int k = 0;
        const ImageEntry* im = store_ ? store_->lookup(ids[i], &k) : nullptr;
        FQ_CHECK(im && bOvr, "token id %d: no such image\n", ids[i]);
        memcpy((float*)bOvr.contents + (size_t)nOv * c.hidden, im->feat.data() + (size_t)k * c.hidden, c.hidden * 4);
        ((uint32_t*)bOvrRows.contents)[nOv++] = i;
      }
      if (nOv) {
        e.buf(bH, 0, 0); e.buf(bOvr, 0, 1); e.buf(bOvrRows, 0, 2); e.u32(c.hidden, 3); e.u32(c.hc, 4);
        e.u32((long)nOv * W, 5);
        e.elems("embed_override", (long)nOv * W);
      }
    }
    for (int l = 0; l < c.n_layers; l++) {
      const LayW& L = L_[l];
      bool P = prof_ && (profPre_ ? T > kFusedT : T == 1);
      if (P && l == 0) profLast_ = tRun0;
      if (P) split(cb, e, "embed/misc");
      if (L.ple) { ple(e, l, *L.ple, T); if (P) split(cb, e, "ple"); }
      gatedResidual(e, L.attnHC, 0, T);
      if (P) split(cb, e, "hc_mix");
      if (L.full) { attention(e, l, T, pos0); if (P) split(cb, e, "attention"); }
      else { deltanet(e, l, T); if (P) split(cb, e, "deltanet"); }
      inject(e, T);
      gatedResidual(e, L.mlpHC, 0, T);
      if (P) split(cb, e, "hc_mix");
      moeLayer_ = l;
      if (T <= moeDecT_) moeDecode(cb, e, L.moe, T);
      else moePrefill(cb, e, L.moe, T);
      if (P) split(cb, e, "moe");
      inject(e, T);
    }
    if (prof_ && (profPre_ ? T > kFusedT : T == 1)) { split(cb, e, "embed/misc"); profN_ += profPre_ ? T : 1; }
    if (mtpOn_) {  // bHmIn rows 1..T = final H of this chunk
      e.buf(bH, 0, 0); e.buf(bHmIn, (size_t)W * 4, 1); e.u32(n, 2);
      e.elems("copy_f32", n);
    }
    int To = all_logits ? T : 1;
    FQ_CHECK(To <= logitRows_, "all_logits needs a small vocabulary or chunk\n");
    gatedResidual(e, finalMix_, (size_t)(T - To) * W * 4, To);
    linear(e, lmHead_, bMixed, 0, bLogits, 0, To);
    if (mtpOn_ && mtpFeed) {
      // MTP rows whose next token is already known: (H_{p-1}, x_p) for p = pos0..pos0+T-1 (p >= 1)
      int j0 = pos0 == 0 ? 1 : 0;
      if (T - j0 > 0) mtpLayer(cb, e, bHmIn, j0, T - j0, embMain + (size_t)j0 * c.hidden * 2, pos0 + j0 - 1);
      if (mtpEval_ && T - j0 > 0 && T - j0 <= logitRows_) {  // FQ_MTP_EVAL: teacher-forced draft accuracy
        gatedResidual(e, mtpMix_, 0, T - j0);
        linear(e, lmHead_, bMixed, 0, bLogits, (size_t)c.vocab * 4, T - j0);
        evalN_ = T - j0;
        evalJ0_ = j0;
      }
      mtpRow_ = T;
      mtpPos_ = pos0 + T - 1;
    }
    if (mtpOn_) hlastRow_ = T;
    [e.e endEncoding];
    tEnc = now_s();
    [cb commit];
    wait(cb);
    if (prof_ && !profPre_ && T == 1) profT_["lm_head"] += cb.GPUEndTime - cb.GPUStartTime;
    if (profPre_ && T > kFusedT) profT_["lm_head"] += now_s() - profLast_;
    if (timing_ && T <= 4) {
      tGpu_ += cb.GPUEndTime - cb.GPUStartTime; tWall_ += now_s() - tRun0; tEnc_ += tEnc - tRun0; nRun_++;
      tLoad_ += xcLoadT_ - load0; nLoad_ += xcLoads_ - loads0; nLoadRun_ += xcLoads_ > loads0;
    }
    const float* lp = (const float*)bLogits.contents;
    logits.assign(lp, lp + (size_t)To * c.vocab);
    for (int r = 0; r < evalN_; r++) {  // row r: position pos0+j0+r-1, next token ids[j0+r] -> predicts ids[j0+r+1]
      int j = evalJ0_ + r;
      if (j + 1 >= T) break;
      const float* row = lp + (size_t)(1 + r) * c.vocab;
      evalHit_ += (int)(std::max_element(row, row + draftVocab_) - row) == ids[j + 1];
      evalTot_++;
    }
    evalN_ = 0;
  }
}

int MetalModel::mtp_draft(const int* toks, int n, int* drafts, int k, float p_min, int* n_drafts) {
  FQ_CHECK(mtpOn_ && n >= 1 && n <= kFusedT && mtpPos_ + n == (int)hist_.size(), "mtp_draft: bad state\n");
  const Config& c = c_;
  size_t W = (size_t)c.hc * c.hidden;
  k = drafts ? std::max(1, k) : 1;
  int first = -1, kept = 0;
  float cum = 1.f;
  @autoreleasepool {
    // step 0: the pending main-model rows; step j > 0: one row (MTP output state of the previous step, draft j-1)
    // at the next position. Those speculative rows only write MTP-cache positions beyond the verified sequence;
    // the real rows overwrite them later.
    for (int j = 0; j < k; j++) {
      auto tk = (uint32_t*)bMtpTok.contents;
      id<MTLCommandBuffer> cb;
      Enc e = begin(cb);
      int rows = j == 0 ? n : 1;
      if (j == 0) {
        for (int i = 0; i < n; i++) tk[i] = realTok(toks[i]);
        mtpLayer(cb, e, bHmIn, mtpRow_, n, stageEmbed(tk, n, 1), mtpPos_);
      } else {
        tk[0] = drafts[j - 1];
        mtpLayer(cb, e, bMtpH, 0, 1, stageEmbed(tk, 1, 1), mtpPos_ + n - 1 + j);
      }
      if (j + 1 < k) {  // the MTP output state is the next row's hidden input
        e.buf(bH, (size_t)(rows - 1) * W * 4, 0); e.buf(bMtpH, 0, 1); e.u32((uint32_t)W, 2);
        e.elems("copy_f32", W);
      }
      gatedResidual(e, mtpMix_, (size_t)(rows - 1) * W * 4, 1);
      Lin head = lmHead_;
      head.rows = draftVocab_;
      linear(e, head, bMixed, 0, bLogits, 0, 1);
      [e.e endEncoding];
      [cb commit];
      wait(cb);
        const float* lp = (const float*)bLogits.contents;
      int d = (int)(std::max_element(lp, lp + draftVocab_) - lp);
      if (j == 0) first = d;
      if (drafts) drafts[j] = d;
      if (k > 1 && p_min > 0) {  // confidence of this draft: max softmax probability
        int Vd = draftVocab_;
        probTmp_.resize(Vd);
        float neg = -lp[d], sum = 0;
        vDSP_vsadd(lp, 1, &neg, probTmp_.data(), 1, Vd);
        vvexpf(probTmp_.data(), probTmp_.data(), &Vd);
        vDSP_sve(probTmp_.data(), 1, &sum, Vd);
        cum *= 1.f / sum;
        if (j > 0 && cum < p_min) break;  // not worth verifying: drop it and stop chaining
      }
      kept = j + 1;
      if (k > 1 && p_min > 0 && cum < p_min) break;  // first draft is always kept; stop chaining
    }
    if (n_drafts) *n_drafts = kept;
    mtpPos_ += n;
    mtpRow_ += n;
  }
  return first;
}

// verify step: T tokens (c, drafts...), all logits, recurrent states checkpointed after the first token
void MetalModel::spec_forward(const int* ids, int T, std::vector<float>& logits) {
  FQ_CHECK(mtpOn_ && T >= 2 && T <= 1 + ckDepth_, "spec_forward: needs --mtp and 2..%d tokens\n", 1 + ckDepth_);
  int pos0 = (int)hist_.size();
  ck_ = 0;
  run(ids, T, logits, true, false);
  ck_ = 0xFFFFFFFFu;
  mtpRow_ = 1;
  mtpPos_ = pos0;
  specT_ = T;
}

// drafts rejected: keep only the first `keep` tokens of the last spec_forward. The recurrent states are restored
// from checkpoint keep-1 lazily (GPU copy at the start of the next pass).
void MetalModel::spec_reject(int keep) {
  FQ_CHECK(specT_ >= 2 && keep >= 1 && keep <= specT_, "spec_reject without spec_forward\n");
  if (keep < specT_) {
    pendingRestore_ = keep - 1;
    hist_.resize(hist_.size() - (specT_ - keep));
  }
  hlastRow_ = keep;
  specT_ = 0;
}

void MetalModel::applyRestore(const Enc& e) {
  if (pendingRestore_ < 0) return;
  size_t j = (size_t)pendingRestore_;
  pendingRestore_ = -1;
  auto cp = [&](id<MTLBuffer> ck, id<MTLBuffer> live) {
    size_t n = live.length / 4;
    e.buf(ck, j * live.length, 0); e.buf(live, 0, 1); e.u32((uint32_t)n, 2);
    e.elems("copy_f32", n);
  };
  e.group();  // independent copies
  for (int l = 0; l < c_.n_layers; l++) {
    if (linSck_[l]) { cp(linSck_[l], linS_[l]); cp(linConvCk_[l], linConv_[l]); }
    if (pleConvCk_[l]) cp(pleConvCk_[l], pleConv_[l]);
  }
  e.end();
}

}  // namespace

bool metal_available() {
  @autoreleasepool { return MTLCreateSystemDefaultDevice() != nil; }
}

std::unique_ptr<Engine> make_metal_engine(const std::string& dir, const Options& opt) {
  return std::make_unique<MetalModel>(dir, opt);
}

}  // namespace fq
