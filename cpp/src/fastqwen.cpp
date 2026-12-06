// fastqwen: packaged Qwen4-35B-A3B-FP8 inference on Apple GPUs (Metal).
//   fastqwen serve -m DIR [--draft mtp]   OpenAI-compatible HTTP server (llama-server style)
//   fastqwen run   -m DIR [-p TEXT]       one-shot or interactive chat in the terminal
#include <unistd.h>

#include <atomic>
#include <ctime>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>

#include "chat.h"
#include "generate.h"
#include "http.h"
#include "memstat.h"
#include "metal_model.h"
#include "tokenizer.h"
#include "vision.h"
#include "vision_ane.h"

using namespace fq;

static const char* kVersion = "0.1.0";

static void usage(FILE* f) {
  fprintf(f,
          "fastqwen %s - Qwen4-35B-A3B-FP8 on Apple GPUs (Metal, FP8)\n"
          "\n"
          "usage:\n"
          "  fastqwen serve -m DIR [options]     OpenAI-compatible HTTP server\n"
          "  fastqwen run   -m DIR [options]     chat in the terminal (interactive without -p)\n"
          "\n"
          "model:\n"
          "  -m, --model DIR          model directory (default: $FASTQWEN_MODEL)\n"
          "  -c, --ctx-size N         context size in tokens (default 65536)\n"
          "  -b, --batch-size N       prompt processing chunk (default 4096)\n"
          "      --draft MODE         speculative decoding: none | mtp (default none; mtp is lossless)\n"
          "      --draft-max N        draft tokens per verify step, 1..6 (default 3): the first from the MTP head,\n"
          "                           the rest by prompt lookup (n-gram match in the context)\n"
          "      --draft-p-min P      > 0: chain the MTP head for drafts 2..N instead, while their joint probability\n"
          "                           >= P (default 0 = prompt lookup)\n"
          "      --fp8-dense MODE     main | all: BF16 projections re-quantized to block FP8 (default main)\n"
          "      --cache-slots N      prefix-cache snapshots kept (default 6; each holds the recurrent state at one\n"
          "                           prompt position: end of a prompt, start of its last message, every 8192 tokens)\n"
          "      --cache-lanes N      attention-cache lanes, 1..4 (default 2): interleaved conversations keep their\n"
          "                           caches (e.g. a UI's title requests between chat turns). Memory is committed\n"
          "                           only for the positions written\n"
          "      --no-warmup          skip the warm-up pass at startup\n"
          "      --image-max-tokens N max tokens per image, 64..16384 (default 1024; larger images are downscaled)\n"
          "      --no-vision          do not load the vision tower (text only)\n"
          "      --expert-cache GB    keep only GB of routed experts in memory (LRU pool), read the others from the\n"
          "                           SSD when the router picks them (lossless; less memory, slower)\n"
          "      --expert-cache-dir D where to keep a copy of the expert weights for fast reads (default\n"
          "                           ~/Library/Caches/fastqwen, ~33 GB, written once; 'none': read the model shards)\n"
          "      --vision-backend B   gpu | ane | auto (default gpu). Experimental: ane encodes images on the Neural\n"
          "                           Engine (Core ML) before the request takes the engine, so decoding goes on\n"
          "                           meanwhile; auto does so only while the engine is busy\n"
          "      --vision-ane PATH    Core ML vision package (default DIR/vision-ane.mlpackage; build it with\n"
          "                           scripts/build_vision_ane.py)\n"
          "\n"
          "sampling (defaults; requests may override):\n"
          "      --temp T             temperature (default 1.0, 0 = greedy)\n"
          "      --top-k K            (default 20)\n"
          "      --top-p P            (default 0.95)\n"
          "      --presence-penalty P (default 0)\n"
          "      --seed S             (default random)\n"
          "  -n, --n-predict N        max new tokens (default -1 = until the context is full)\n"
          "      --reasoning-effort E off | low | high | xhigh (default high)\n"
          "\n"
          "serve:\n"
          "      --host H             bind address (default 127.0.0.1)\n"
          "      --port P             (default 8080)\n"
          "      --api-key KEY        require 'Authorization: Bearer KEY' (default: $FASTQWEN_API_KEY)\n"
          "      --alias NAME         model id reported by the API (default: model directory name)\n"
          "      --no-image-urls      accept images only as data: URLs (no http(s) downloads by the server)\n"
          "      memory: logged at startup and per request; GET /memory, /props, /health, /metrics (Prometheus)\n"
          "\n"
          "run:\n"
          "  -p, --prompt TEXT        one-shot prompt (otherwise interactive; /reset, /exit)\n"
          "  -f, --file FILE          read the prompt from FILE\n"
          "  -s, --system TEXT        system prompt\n"
          "  -i, --image FILE         attach an image to the first message (repeatable)\n"
          "      --hide-reasoning     do not print the reasoning\n",
          kVersion);
}

struct Settings {
  std::string mode, dir, host = "127.0.0.1", alias, api_key, prompt, system, effort = "high", draft = "none";
  int port = 8080, ctx = 65536, batch = 4096, n_predict = -1, draft_max = 3, cache_slots = 6, cache_lanes = 2;
  float temp = 1.0f, top_p = 0.95f, presence = 0.f, draft_p_min = 0.f;
  int top_k = 20;
  long long seed = -1;
  bool warmup = true, hide_reasoning = false, vision = true, image_urls = true;
  int image_max_tokens = 1024;
  std::string vision_backend = "gpu", vision_ane;
  std::vector<std::string> images;
  DenseFP8 dense = DenseFP8::Main;
  double expert_cache = 0;  // GB, 0 = all experts mapped
  std::string expert_cache_dir;
};

static uint64_t make_seed(long long s) {
  if (s >= 0) return (uint64_t)s;
  std::random_device rd;
  return ((uint64_t)rd() << 32) ^ rd() ^ (uint64_t)time(nullptr);
}

struct Runtime {
  Settings S;
  std::unique_ptr<Engine> eng;
  std::unique_ptr<Tokenizer> tok;
  std::unique_ptr<Generator> gen;
  std::unique_ptr<ImageStore> images;  // encoded images (guarded by mu)
  std::unique_ptr<VisionANE> ane;  // vision tower on the Neural Engine (--vision-backend ane|auto)
  std::mutex mu;  // one generation at a time (single sequence engine)
  std::atomic<bool> busy{false};  // mu is held
  std::atomic<bool> ready{false};
  std::atomic<int> waiting{0};
  std::string model_id;
  bool spec = false;
  std::atomic<long> n_gpu_errors{0};
  std::atomic<long> n_requests{0}, n_prompt_tokens{0}, n_cached_tokens{0}, n_gen_tokens{0};
  double t_start = now_s();

  // one-line memory summary (measures weight residency: tens of ms)
  std::string mem_line() const {
    MemInfo m = eng->mem_info(true);
    ProcMem p = proc_mem();
    std::string s = "weights " + fmt_bytes(m.weights_gpu_resident) + "/" + fmt_bytes(m.weights_gpu) + " GPU-mapped";
    if (m.weights_cpu)
      s += " + " + fmt_bytes(m.weights_cpu_resident) + "/" + fmt_bytes(m.weights_cpu) + " CPU-mapped";
    s += " resident";
    if (m.weights_requant) s += ", " + fmt_bytes(m.weights_requant) + " FP8 re-quantized";
    if (m.expert_cache_cap) {
      long n = m.expert_hits + m.expert_loads;
      char b[96];
      snprintf(b, sizeof b, " (hit %.1f%%, %ld loads, %.1fs)", n ? 100.0 * m.expert_hits / n : 0.0, m.expert_loads,
               m.expert_load_s);
      s += " | experts " + fmt_bytes(m.expert_cache) + "/" + fmt_bytes(m.expert_cache_cap) + " cached" + b;
    }
    s += " | KV " + fmt_bytes(m.kv_used) + "/" + fmt_bytes(m.kv_capacity) + " (ctx " + std::to_string(m.ctx_used) +
         "/" + std::to_string(m.ctx_max) + ") | states " + fmt_bytes(m.state) + " | scratch " + fmt_bytes(m.other);
    s += " | process footprint " + fmt_bytes(p.footprint) + " (peak " + fmt_bytes(p.peak_footprint) + ")";
    s += " | system: used " + fmt_bytes(p.sys_used) + ", file cache " + fmt_bytes(p.sys_cached) + ", available " +
         fmt_bytes(p.sys_available) + " of " + fmt_bytes(p.sys_total) + ", pressure " + pressure_name(p.pressure);
    return s;
  }
  // short per-request suffix (no residency scan)
  std::string mem_short() const {
    MemInfo m = eng->mem_info();
    ProcMem p = proc_mem();
    return "mem: footprint " + fmt_bytes(p.footprint) + ", KV " + fmt_bytes(m.kv_used) + "/" + fmt_bytes(m.kv_capacity) +
           ", sys used " + fmt_bytes(p.sys_used) + "/" + fmt_bytes(p.sys_total) +
           (p.pressure >= 2 ? std::string(", pressure ") + pressure_name(p.pressure) : "");
  }
  Json mem_json() const {
    MemInfo m = eng->mem_info(true);
    ProcMem p = proc_mem();
    Json j = Json::object(), w = Json::object(), kv = Json::object(), pr = Json::object(), sy = Json::object(),
         gpu = Json::object();
    w.set("gpu_mapped", Json::number((double)m.weights_gpu));
    w.set("cpu_mapped", Json::number((double)m.weights_cpu));
    w.set("fp8_requantized", Json::number((double)m.weights_requant));
    if (m.expert_cache_cap) {
      Json x = Json::object();
      x.set("cached", Json::number((double)m.expert_cache));
      x.set("capacity", Json::number((double)m.expert_cache_cap));
      x.set("hits", Json::number((double)m.expert_hits));
      x.set("loads", Json::number((double)m.expert_loads));
      x.set("load_seconds", Json::number(m.expert_load_s));
      j.set("expert_cache", x);
    }
    w.set("gpu_mapped_resident", Json::number((double)m.weights_gpu_resident));
    w.set("cpu_mapped_resident", Json::number((double)m.weights_cpu_resident));
    j.set("weights", w);
    kv.set("used", Json::number((double)m.kv_used));
    kv.set("capacity", Json::number((double)m.kv_capacity));
    kv.set("ctx_used", Json::number(m.ctx_used));
    kv.set("ctx_max", Json::number(m.ctx_max));
    j.set("kv_cache", kv);
    j.set("states", Json::number((double)m.state));
    j.set("scratch", Json::number((double)m.other));
    gpu.set("allocated", Json::number((double)m.gpu_allocated));
    gpu.set("recommended_max_working_set", Json::number((double)m.gpu_budget));
    j.set("gpu", gpu);
    pr.set("footprint", Json::number((double)p.footprint));
    pr.set("peak_footprint", Json::number((double)p.peak_footprint));
    j.set("process", pr);
    sy.set("total", Json::number((double)p.sys_total));
    sy.set("used", Json::number((double)p.sys_used));
    sy.set("file_cache", Json::number((double)p.sys_cached));
    sy.set("available", Json::number((double)p.sys_available));
    sy.set("pressure", Json::string(pressure_name(p.pressure)));
    j.set("system", sy);
    j.set("unit", Json::string("bytes"));
    return j;
  }

  void load() {
    Options opt;
    opt.max_context = S.ctx;
    opt.max_chunk = S.batch;
    opt.dense_fp8 = S.dense;
    opt.mtp = S.draft == "mtp";
    opt.mtp_depth = S.draft_max;
    opt.snapshots = S.cache_slots;
    opt.lanes = S.cache_lanes;
    opt.vision = S.vision;
    opt.expert_cache_gb = S.expert_cache;
    opt.expert_cache_dir = S.expert_cache_dir;
    FQ_CHECK(metal_available(), "no Metal device\n");
    eng = make_metal_engine(S.dir, opt);
    tok = std::make_unique<Tokenizer>(S.dir);
    spec = eng->has_mtp();
    if (opt.mtp && !spec) fprintf(stderr, "[fq] warning: the model has no MTP head; --draft mtp disabled\n");
    gen = std::make_unique<Generator>(*eng, S.batch,
                                      std::vector<int>{tok->special("<|im_end|>"), tok->special("<|endoftext|>")},
                                      S.draft_max, S.draft_p_min);
    gen->set_message_token(tok->special("<|im_start|>"));
    if (eng->has_vision()) {
      images = std::make_unique<ImageStore>(eng->cfg().vocab);
      eng->set_image_store(images.get());
      if (S.vision_backend != "gpu") {
        std::string path = S.vision_ane.empty() ? S.dir + "/vision-ane.mlpackage" : S.vision_ane, err;
        ane = VisionANE::open(path, S.dir, eng->cfg(), err);
        if (!ane) {
          fprintf(stderr, "[fq] warning: vision ANE backend unavailable (%s); images are encoded on the GPU\n",
                  err.c_str());
        } else {  // load (and on first use compile) the buckets in the background; until then the GPU encodes
          fprintf(stderr, "[fq] vision backend %s: %s (images up to %d tokens)\n", S.vision_backend.c_str(),
                  path.c_str(), ane->max_tokens());
          std::thread([a = ane.get()] { a->prepare(); }).detach();
        }
      }
    }
    if (S.warmup) {
      // one prompt-sized pass pages the weights in and touches most experts, so the first request runs warm
      double t0 = now_s();
      std::vector<int> ids = tok->encode("The quick brown fox jumps over the lazy dog. ", false);
      std::vector<int> w;
      while ((int)w.size() < std::min(512, S.batch)) w.insert(w.end(), ids.begin(), ids.end());
      w.resize(std::min(512, S.batch));
      std::vector<float> lg;
      eng->forward(w.data(), (int)w.size(), lg);
      if (spec) {
        int d = eng->mtp_draft(&w.back(), 1);
        int in[2] = {w[0], d};
        eng->spec_forward(in, 2, lg);
      }
      eng->reset();
      fprintf(stderr, "[fq] warm-up %.2fs\n", now_s() - t0);
    }
    fprintf(stderr, "[fq] memory: %s\n", mem_line().c_str());
  }
};

static std::vector<std::string> stop_list(const Json& req) {
  std::vector<std::string> out;
  if (const Json* s = req.find("stop")) {
    if (s->is_str()) out.push_back(s->str);
    else if (s->is_arr())
      for (auto& x : s->arr)
        if (x.is_str()) out.push_back(x.str);
  }
  return out;
}

static std::string rand_id(const char* prefix) {
  static std::mt19937_64 r{std::random_device{}()};
  static std::mutex m;
  std::lock_guard<std::mutex> g(m);
  const char* al = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
  std::string s = prefix;
  for (int i = 0; i < 24; i++) s += al[r() % 62];
  return s;
}

// ------------------------------------------------------------------------------------------------ images
struct PendingImage {
  uint64_t key = 0;
  ImagePatches px;
  int tokens = 0;
  std::vector<float> feat;  // encoded ahead of the engine lock (Neural Engine), else empty
};

struct ImageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// URL / data of an image content part: OpenAI {"type":"image_url","image_url":{"url":..}} (or a bare string),
// {"type":"image","image":..} and Anthropic-style {"type":"image","source":{"type":"base64","media_type","data"}}
static std::string image_part_url(const Json& part) {
  for (const char* k : {"image_url", "image"}) {
    const Json* v = part.find(k);
    if (!v) continue;
    if (v->is_str()) return v->str;
    if (v->is_obj() && v->find("url") && (*v)["url"].is_str()) return (*v)["url"].str;
  }
  if (const Json* src = part.find("source"); src && src->is_obj()) {
    if (src->get_str("type") == "base64")
      return "data:" + src->get_str("media_type") + ";base64," + src->get_str("data");
    if (src->find("url")) return src->get_str("url");
  }
  throw ImageError("image content part has no image URL or data");
}

// fetch + decode + resize + patchify (no GPU, no shared state: runs before taking the engine lock)
static std::vector<PendingImage> load_images(const Runtime& R, const std::vector<Json>& parts, bool allow_files) {
  std::vector<PendingImage> out;
  if (parts.empty()) return out;
  if (!R.images) throw ImageError("this model has no vision tower loaded");
  const Config& c = R.eng->cfg();
  int f = c.vis.patch * c.vis.merge;
  ImageOpts o;
  o.max_pixels = R.S.image_max_tokens * f * f;
  o.min_pixels = std::min(o.min_pixels, o.max_pixels);
  for (size_t i = 0; i < parts.size(); i++) {
    std::string bytes, err;
    PendingImage p;
    std::string where = parts.size() > 1 ? " (image " + std::to_string(i + 1) + ")" : "";
    if (!fetch_image(image_part_url(parts[i]), bytes, err, R.S.image_urls, allow_files)) throw ImageError(err + where);
    if (!preprocess_image(bytes, c, o, p.px, err)) throw ImageError(err + where);
    int g[2] = {p.px.gh, p.px.gw};
    p.key = hash_bytes(g, sizeof g, hash_bytes(bytes.data(), bytes.size()));
    p.tokens = p.px.gh / c.vis.merge * (p.px.gw / c.vis.merge);
    out.push_back(std::move(p));
  }
  return out;
}

static size_t expanded_size(const std::vector<int>& ids, const std::vector<PendingImage>& imgs) {
  size_t n = ids.size();
  for (auto& p : imgs) n += p.tokens - 1;
  return n;
}

// Neural Engine path: encode the new images of a request before it takes the engine, so the GPU keeps decoding the
// running request meanwhile. With `auto`, only while the engine is busy (when it is idle the GPU is faster). Images
// the ANE cannot take (too large, bucket still loading, error) are left to the GPU.
static void encode_ahead(Runtime& R, std::vector<PendingImage>& imgs) {
  if (!R.ane || imgs.empty()) return;
  if (R.S.vision_backend == "auto" && !R.busy) return;
  for (auto& p : imgs) {
    if (p.tokens > R.ane->max_tokens() || !R.ane->ready(p.tokens) || R.images->contains(p.key)) continue;
    std::string err;
    double t0 = now_s();
    if (!R.ane->encode(p.px.data.data(), p.px.gh, p.px.gw, p.feat, err)) {
      fprintf(stderr, "[fq] vision ANE: %s; using the GPU\n", err.c_str());
      p.feat.clear();
      continue;
    }
    fprintf(stderr, "[fq] image of %d tokens encoded on the ANE in %.2fs\n", p.tokens, now_s() - t0);
  }
}

// encode the images not in the store yet and replace each <|image_pad|> by the image's virtual ids. Caller holds R.mu.
static std::vector<int> expand_images(Runtime& R, const std::vector<int>& ids, std::vector<PendingImage>& imgs,
                                      double* t_encode = nullptr) {
  if (imgs.empty()) return ids;
  const Config& c = R.eng->cfg();
  R.images->begin_request();
  std::vector<const ImageEntry*> ents;
  double t0 = now_s();
  for (auto& p : imgs) {
    const ImageEntry* e = R.images->find(p.key);
    if (!e) {
      std::vector<float> feat = std::move(p.feat);
      if (feat.empty())
        FQ_CHECK(R.eng->encode_image(p.px.data.data(), p.px.gh, p.px.gw, feat), "encode_image failed\n");
      e = &R.images->add(p.key, p.px.gh / c.vis.merge, p.px.gw / c.vis.merge, std::move(feat));
    }
    ents.push_back(e);
  }
  if (t_encode) *t_encode = now_s() - t0;
  // entries stay valid: add() never evicts entries of the current request
  std::vector<int> out;
  out.reserve(expanded_size(ids, imgs));
  size_t k = 0;
  for (int t : ids) {
    if (t == c.image_token && k < ents.size()) {
      for (int j = 0; j < ents[k]->n; j++) out.push_back(ents[k]->base + j);
      k++;
    } else {
      out.push_back(t);
    }
  }
  FQ_CHECK(k == ents.size(), "image placeholders (%zu) != images (%zu)\n", k, ents.size());
  return out;
}

// ------------------------------------------------------------------------------------------------ server
namespace {

struct ApiError : std::runtime_error {
  int status;
  std::string type;
  ApiError(int s, const std::string& m, const std::string& t = "invalid_request_error")
      : std::runtime_error(m), status(s), type(t) {}
};

void send_json(HttpConn& c, int status, const Json& j) { c.respond(status, "application/json", j.dump()); }

void send_error(HttpConn& c, int status, const std::string& msg, const std::string& type) {
  Json e = Json::object(), o = Json::object();
  o.set("message", Json::string(msg));
  o.set("type", Json::string(type));
  o.set("code", Json::number(status));
  e.set("error", o);
  send_json(c, status, e);
}

struct ReqParams {
  Sampler smp;
  int max_tokens;
  bool stream = false, include_usage = false;
  int depth = 0;  // MTP draft tokens per step
  float p_min = -1;  // < 0: server default
  std::vector<std::string> stops;
};

ReqParams parse_params(const Runtime& R, const Json& req) {
  ReqParams p;
  const Settings& S = R.S;
  auto num = [&](std::initializer_list<const char*> keys, double def) {
    for (const char* k : keys)
      if (const Json* v = req.find(k); v && !v->is_null()) {
        if (!v->is_num()) throw ApiError(400, std::string("'") + k + "' must be a number");
        return v->num;
      }
    return def;
  };
  p.smp.temp = (float)num({"temperature"}, S.temp);
  p.smp.top_p = (float)num({"top_p"}, S.top_p);
  p.smp.top_k = (int)num({"top_k"}, S.top_k);
  p.smp.presence = (float)num({"presence_penalty"}, S.presence);
  p.smp.rng.seed(make_seed((long long)num({"seed"}, (double)S.seed)));
  if (p.smp.top_p <= 0 || p.smp.top_p > 1) throw ApiError(400, "'top_p' must be in (0, 1]");
  if (num({"n"}, 1) != 1) throw ApiError(400, "only n = 1 is supported");
  p.max_tokens = (int)num({"max_completion_tokens", "max_tokens", "n_predict"}, S.n_predict);
  if (p.max_tokens < 0) p.max_tokens = 1 << 30;
  p.stream = req.get_bool("stream", false);
  if (const Json* so = req.find("stream_options"); so && so->is_obj()) p.include_usage = so->get_bool("include_usage", false);
  p.stops = stop_list(req);
  // per-request draft depth (llama.cpp: speculative.n_max), capped at --draft-max; 0 disables speculation
  p.depth = R.spec ? R.S.draft_max : 0;
  double dm = num({"draft_max"}, -1);
  p.p_min = (float)num({"draft_p_min"}, -1);
  if (const Json* sp = req.find("speculative"); sp && sp->is_obj()) {
    dm = sp->get_num("n_max", dm);
    p.p_min = (float)sp->get_num("p_min", p.p_min);
  }
  if (dm >= 0 && R.spec) p.depth = std::min((int)dm, R.S.draft_max);
  return p;
}

Json usage_json(const GenResult& r) {
  Json u = Json::object(), d = Json::object();
  u.set("prompt_tokens", Json::number(r.n_prompt));
  u.set("completion_tokens", Json::number(r.n_gen));
  u.set("total_tokens", Json::number(r.n_prompt + r.n_gen));
  d.set("cached_tokens", Json::number(r.n_cached));
  u.set("prompt_tokens_details", d);
  return u;
}

// llama.cpp-style timings
Json timings_json(const GenResult& r) {
  Json t = Json::object();
  int pn = r.n_prompt - r.n_cached;
  t.set("cache_n", Json::number(r.n_cached));
  t.set("prompt_n", Json::number(pn));
  t.set("prompt_ms", Json::number(r.t_prompt * 1e3));
  t.set("prompt_per_second", Json::number(r.t_prompt > 0 ? pn / r.t_prompt : 0));
  t.set("predicted_n", Json::number(r.n_gen));
  t.set("predicted_ms", Json::number(r.t_gen * 1e3));
  t.set("predicted_per_second", Json::number(r.t_gen > 0 ? r.n_gen / r.t_gen : 0));
  if (r.draft_n) {
    t.set("draft_n", Json::number(r.draft_n));
    t.set("draft_n_accepted", Json::number(r.draft_accepted));
    t.set("draft_steps", Json::number(r.steps));
    t.set("draft_n_lookup", Json::number(r.lookup_drafts));
  }
  return t;
}

void log_request(const Runtime& R, const char* what, const GenResult& r, const char* finish) {
  fprintf(stderr, "[fq] %s: prompt %d (cached %d) %.1f tok/s | gen %d %.1f tok/s", what, r.n_prompt, r.n_cached,
          r.t_prompt > 0 ? (r.n_prompt - r.n_cached) / r.t_prompt : 0.0, r.n_gen, r.t_gen > 0 ? r.n_gen / r.t_gen : 0.0);
  if (r.draft_n) fprintf(stderr, " | draft accept %.1f%%, %.2f tok/step", 100.0 * r.draft_accepted / r.draft_n, (double)r.n_gen / std::max(1L, r.steps));
  fprintf(stderr, " | %s | %s\n", finish, R.mem_short().c_str());
}

Json tool_calls_json(const std::vector<ToolCall>& tcs, size_t base, bool with_index) {
  Json a = Json::array();
  for (size_t i = 0; i < tcs.size(); i++) {
    Json tc = Json::object(), fn = Json::object();
    if (with_index) tc.set("index", Json::number((double)(base + i)));
    tc.set("id", Json::string(rand_id("call_")));
    tc.set("type", Json::string("function"));
    fn.set("name", Json::string(tcs[i].name));
    fn.set("arguments", Json::string(tcs[i].arguments));
    tc.set("function", fn);
    a.push(tc);
  }
  return a;
}

// shared by /v1/chat/completions (chat = true) and /v1/completions
void complete(Runtime& R, const Json& req, HttpConn& c, bool chat) {
  ReqParams P = parse_params(R, req);
  std::vector<int> ids;
  std::string effort;
  bool tools = false;
  std::vector<PendingImage> imgs;
  if (chat) {
    try {
      effort = resolve_effort(req, R.S.effort);
      const Json* tl = req.find("tools");
      if (const Json* tc = req.find("tool_choice"); tc && tc->is_str() && tc->str == "none") tl = nullptr;
      tools = tl && tl->is_arr() && !tl->arr.empty();
      if (!req.find("messages")) throw ChatError("'messages' is required");
      std::vector<Json> parts;
      ids = render_chat(*R.tok, req["messages"], tl, effort, R.images ? &parts : nullptr);
      imgs = load_images(R, parts, false);
    } catch (const ChatError& e) {
      throw ApiError(400, e.what());
    } catch (const ImageError& e) {
      throw ApiError(400, e.what());
    }
  } else {
    const Json* pr = req.find("prompt");
    if (!pr) throw ApiError(400, "'prompt' is required");
    if (pr->is_arr() && pr->arr.size() == 1 && pr->arr[0].is_str()) pr = &pr->arr[0];
    if (pr->is_str()) {
      ids = R.tok->encode(pr->str, true);
    } else if (pr->is_arr()) {
      for (auto& v : pr->arr) {
        if (!v.is_num() || v.num < 0 || v.num >= R.eng->cfg().vocab) throw ApiError(400, "invalid token id in 'prompt'");
        ids.push_back((int)v.num);
      }
    } else {
      throw ApiError(400, "'prompt' must be a string or an array of token ids");
    }
  }
  if (ids.empty()) throw ApiError(400, "empty prompt");
  size_t n_ids = expanded_size(ids, imgs);
  if (R.gen->room((int)n_ids) < 1)
    throw ApiError(400, "prompt is too long (" + std::to_string(n_ids) + " tokens; context size " +
                            std::to_string(R.S.ctx) + ")");

  const std::string id = rand_id(chat ? "chatcmpl-" : "cmpl-");
  const double created = (double)time(nullptr);
  const char* object = chat ? "chat.completion.chunk" : "text_completion";
  auto chunk_base = [&]() {
    Json j = Json::object();
    j.set("id", Json::string(id));
    j.set("object", Json::string(object));
    j.set("created", Json::number(created));
    j.set("model", Json::string(R.model_id));
    return j;
  };
  auto sse = [&](const Json& j) { return c.chunk("data: " + j.dump() + "\n\n"); };
  auto delta_chunk = [&](Json delta, const Json* finish) {
    Json j = chunk_base(), ch = Json::object(), arr = Json::array();
    ch.set("index", Json::number(0));
    if (chat) ch.set("delta", std::move(delta));
    else ch.set("text", delta.find("content") ? delta["content"] : Json::string(""));
    ch.set("finish_reason", finish ? *finish : Json());
    arr.push(ch);
    j.set("choices", arr);
    return j;
  };

  ChatParser parser(*R.tok, chat && effort != "off", chat, P.stops);
  if (!chat) parser.strip_leading = false;
  size_t tcSent = 0;
  bool broken = false;
  auto flush = [&]() {  // stream pending deltas
    std::string r = parser.take_reasoning(), t = parser.take_content();
    auto tcs = parser.take_tool_calls();
    if (!r.empty()) {
      Json d = Json::object();
      d.set("reasoning_content", Json::string(r));
      if (!sse(delta_chunk(d, nullptr))) broken = true;
    }
    if (!t.empty()) {
      Json d = Json::object();
      d.set("content", Json::string(t));
      if (!sse(delta_chunk(d, nullptr))) broken = true;
    }
    if (!tcs.empty()) {
      Json d = Json::object();
      d.set("tool_calls", tool_calls_json(tcs, tcSent, true));
      tcSent += tcs.size();
      if (!sse(delta_chunk(d, nullptr))) broken = true;
    }
  };

  encode_ahead(R, imgs);
  R.waiting++;
  std::unique_lock<std::mutex> lock(R.mu);
  R.waiting--;
  struct Busy {
    std::atomic<bool>& b;
    explicit Busy(std::atomic<bool>& x) : b(x) { b = true; }
    ~Busy() { b = false; }
  } busy(R.busy);
  if (c.peer_closed()) return;  // client gave up while queued
  double t_img = 0;
  const std::vector<int> ids0 = ids;  // before image expansion (kept for a retry)
  int fed = 0;  // tokens handed to the parser (a retry is only possible before the first)
  bool streaming = false;
  // A GPU failure (in practice: the system ran out of memory for the GPU's working set) resets the engine and its
  // prompt cache. Before any output the request is retried once after a pause; otherwise it fails with 503 and the
  // server goes on.
  auto gpu_failed = [&](const GpuError& e, int attempt) {
    R.gen->recover();
    R.n_gpu_errors++;
    bool retry = attempt == 0 && fed == 0 && !broken && !c.peer_closed();
    fprintf(stderr, "[fq] GPU error: %s; engine and prompt cache reset, %s | %s\n", e.what(),
            retry ? "retrying the request" : "request failed", R.mem_line().c_str());
    if (retry) {
      std::this_thread::sleep_for(std::chrono::seconds(2));
      return true;
    }
    return false;
  };
  for (int attempt = 0;; attempt++) {
    try {
      ids = expand_images(R, ids0, imgs, &t_img);
      break;
    } catch (const GpuError& e) {
      if (!gpu_failed(e, attempt)) throw ApiError(503, std::string("GPU error: ") + e.what(), "server_error");
    }
  }
  if (!imgs.empty()) {
    int nt = 0;
    for (auto& p : imgs) nt += p.tokens;
    fprintf(stderr, "[fq] %zu image(s), %d tokens, encoded in %.2fs (store: %zu images, %s)\n", imgs.size(), nt,
            t_img, R.images->count(),
            fmt_bytes(R.images->bytes()).c_str());
  }
  if (P.stream) {
    if (!c.begin_stream(200, "text/event-stream")) return;
    streaming = true;
    if (chat) {
      Json d = Json::object();
      d.set("role", Json::string("assistant"));
      d.set("content", Json::string(""));
      sse(delta_chunk(d, nullptr));
    }
  }
  int n = 0;
  GenResult res;
  for (int attempt = 0;; attempt++) {
    try {
      res = R.gen->run(ids, P.smp, P.max_tokens, P.depth, [&](int t) {
    fed++;
    bool more = parser.feed(t);
    if (P.stream) {
      flush();
      if (broken) return false;
    } else if ((++n & 15) == 0 && c.peer_closed()) {
      broken = true;
      return false;
    }
    return more;
      }, P.p_min);
      break;
    } catch (const GpuError& e) {
      if (gpu_failed(e, attempt)) continue;
      lock.unlock();
      std::string msg = std::string("GPU error: ") + e.what();
      if (!streaming) throw ApiError(503, msg, "server_error");
      flush();
      Json err = Json::object(), o = Json::object();
      o.set("message", Json::string(msg));
      o.set("type", Json::string("server_error"));
      err.set("error", o);
      sse(err);
      c.chunk("data: [DONE]\n\n");
      c.end_stream();
      return;
    }
  }
  lock.unlock();
  parser.finish();

  std::string finish = parser.stopped || res.finish == GenResult::Stop ? "stop"
                       : res.finish == GenResult::Length            ? "length"
                                                                    : "stop";
  if (!parser.tool_calls.empty() && finish == "stop") finish = "tool_calls";
  R.n_requests++;
  R.n_prompt_tokens += res.n_prompt;
  R.n_cached_tokens += res.n_cached;
  R.n_gen_tokens += res.n_gen;
  log_request(R, chat ? "chat" : "completion", res, broken ? "client closed" : finish.c_str());
  if (broken) return;

  if (P.stream) {
    flush();
    Json fr = Json::string(finish);
    Json last = delta_chunk(Json::object(), &fr);
    last.set("timings", timings_json(res));
    sse(last);
    if (P.include_usage) {
      Json u = chunk_base();
      u.set("choices", Json::array());
      u.set("usage", usage_json(res));
      sse(u);
    }
    c.chunk("data: [DONE]\n\n");
    c.end_stream();
    return;
  }
  Json j = Json::object(), ch = Json::object(), arr = Json::array();
  j.set("id", Json::string(id));
  j.set("object", Json::string(chat ? "chat.completion" : "text_completion"));
  j.set("created", Json::number(created));
  j.set("model", Json::string(R.model_id));
  ch.set("index", Json::number(0));
  if (chat) {
    Json m = Json::object();
    m.set("role", Json::string("assistant"));
    m.set("content", parser.content.empty() && !parser.tool_calls.empty() ? Json() : Json::string(parser.content));
    if (!parser.reasoning.empty()) m.set("reasoning_content", Json::string(parser.reasoning));
    if (!parser.tool_calls.empty()) m.set("tool_calls", tool_calls_json(parser.tool_calls, 0, false));
    ch.set("message", m);
  } else {
    ch.set("text", Json::string(parser.content));
  }
  ch.set("finish_reason", Json::string(finish));
  arr.push(ch);
  j.set("choices", arr);
  j.set("usage", usage_json(res));
  j.set("timings", timings_json(res));
  send_json(c, 200, j);
}

void handle(Runtime& R, const HttpRequest& rq, HttpConn& c) {
  const std::string& path = rq.path;
  if (rq.method == "OPTIONS") { c.respond(204, "", ""); return; }
  if (path == "/health" || path == "/v1/health") {
    Json j = Json::object();
    if (!R.ready) {
      j.set("status", Json::string("loading model"));
      send_json(c, 503, j);
      return;
    }
    j.set("status", Json::string("ok"));
    j.set("requests_waiting", Json::number(R.waiting));
    ProcMem p = proc_mem();
    MemInfo m = R.eng->mem_info();
    Json mem = Json::object();
    mem.set("footprint", Json::number((double)p.footprint));
    mem.set("kv_used", Json::number((double)m.kv_used));
    mem.set("kv_capacity", Json::number((double)m.kv_capacity));
    mem.set("system_used", Json::number((double)p.sys_used));
    mem.set("system_available", Json::number((double)p.sys_available));
    mem.set("pressure", Json::string(pressure_name(p.pressure)));
    j.set("memory", mem);
    send_json(c, 200, j);
    return;
  }
  if (!R.S.api_key.empty() && rq.header("authorization") != "Bearer " + R.S.api_key) {
    send_error(c, 401, "invalid API key", "authentication_error");
    return;
  }
  if (!R.ready) { send_error(c, 503, "loading model", "unavailable_error"); return; }
  try {
    if (rq.method == "GET" && (path == "/v1/models" || path == "/models")) {
      Json m = Json::object(), arr = Json::array(), j = Json::object(), meta = Json::object();
      m.set("id", Json::string(R.model_id));
      m.set("object", Json::string("model"));
      m.set("created", Json::number(0));
      m.set("owned_by", Json::string("fastqwen"));
      meta.set("n_ctx", Json::number(R.S.ctx));
      meta.set("n_vocab", Json::number(R.eng->cfg().vocab));
      meta.set("draft", Json::string(R.spec ? "mtp" : "none"));
      if (R.spec) meta.set("draft_max", Json::number(R.S.draft_max));
      if (R.spec) meta.set("draft_p_min", Json::number(R.S.draft_p_min));
      meta.set("weights", Json::string("fp8"));
      m.set("meta", meta);
      arr.push(m);
      j.set("object", Json::string("list"));
      j.set("data", arr);
      send_json(c, 200, j);
      return;
    }
    if (rq.method == "GET" && path == "/props") {
      Json j = Json::object(), g = Json::object();
      g.set("n_ctx", Json::number(R.S.ctx));
      g.set("temperature", Json::number(R.S.temp));
      g.set("top_k", Json::number(R.S.top_k));
      g.set("top_p", Json::number(R.S.top_p));
      g.set("reasoning_effort", Json::string(R.S.effort));
      g.set("draft", Json::string(R.spec ? "mtp" : "none"));
      j.set("default_generation_settings", g);
      j.set("total_slots", Json::number(1));
      j.set("model_path", Json::string(R.S.dir));
      j.set("model_alias", Json::string(R.model_id));
      j.set("build_info", Json::string(std::string("fastqwen ") + kVersion));
      Json mo = Json::object();  // llama.cpp web UI: enables image upload
      mo.set("vision", Json::boolean(R.images != nullptr));
      mo.set("audio", Json::boolean(false));
      j.set("modalities", mo);
      j.set("memory", R.mem_json());
      send_json(c, 200, j);
      return;
    }
    if (rq.method == "GET" && (path == "/memory" || path == "/v1/memory")) {
      send_json(c, 200, R.mem_json());
      return;
    }
    if (rq.method == "GET" && path == "/metrics") {  // Prometheus text format
      MemInfo m = R.eng->mem_info(true);
      ProcMem p = proc_mem();
      std::string o;
      auto g = [&](const char* name, const char* help, const char* type, double v) {
        char buf[64];
        snprintf(buf, sizeof buf, "%.17g", v);
        o += std::string("# HELP fastqwen_") + name + " " + help + "\n# TYPE fastqwen_" + name + " " + type + "\n" +
             "fastqwen_" + name + " " + buf + "\n";
      };
      g("requests_total", "completed generation requests", "counter", (double)R.n_requests);
      g("gpu_errors_total", "GPU command-buffer failures (engine reset each time)", "counter", (double)R.n_gpu_errors);
      g("requests_waiting", "requests queued for the engine", "gauge", R.waiting);
      g("prompt_tokens_total", "prompt tokens", "counter", (double)R.n_prompt_tokens);
      g("prompt_tokens_cached_total", "prompt tokens served from the prefix cache", "counter", (double)R.n_cached_tokens);
      g("tokens_generated_total", "generated tokens", "counter", (double)R.n_gen_tokens);
      g("ctx_used", "tokens in the KV cache", "gauge", m.ctx_used);
      g("ctx_max", "context size", "gauge", m.ctx_max);
      g("memory_weights_gpu_mapped_bytes", "mmap'd weights visible to the GPU", "gauge", (double)m.weights_gpu);
      g("memory_weights_cpu_mapped_bytes", "mmap'd weights read by the CPU only", "gauge", (double)m.weights_cpu);
      g("memory_weights_requantized_bytes", "FP8 re-quantized weight copies", "gauge", (double)m.weights_requant);
      g("memory_kv_capacity_bytes", "KV cache allocation", "gauge", (double)m.kv_capacity);
      g("memory_kv_used_bytes", "KV cache in use", "gauge", (double)m.kv_used);
      g("memory_states_bytes", "recurrent states, checkpoints, prefix snapshot", "gauge", (double)m.state);
      g("memory_scratch_bytes", "scratch buffers", "gauge", (double)m.other);
      g("memory_gpu_allocated_bytes", "MTLDevice currentAllocatedSize", "gauge", (double)m.gpu_allocated);
      g("memory_process_footprint_bytes", "process physical footprint", "gauge", (double)p.footprint);
      g("memory_weights_gpu_resident_bytes", "GPU-mapped weight pages in memory", "gauge", (double)m.weights_gpu_resident);
      g("memory_weights_cpu_resident_bytes", "CPU-mapped weight pages in memory", "gauge", (double)m.weights_cpu_resident);
      g("memory_system_used_bytes", "system memory used (app + wired + compressed)", "gauge", (double)p.sys_used);
      g("memory_system_file_cache_bytes", "system file cache", "gauge", (double)p.sys_cached);
      g("memory_system_available_bytes", "system memory available", "gauge", (double)p.sys_available);
      g("memory_system_total_bytes", "system memory", "gauge", (double)p.sys_total);
      g("memory_pressure_level", "1 normal, 2 warning, 4 critical", "gauge", p.pressure);
      g("uptime_seconds", "server uptime", "gauge", now_s() - R.t_start);
      c.respond(200, "text/plain; version=0.0.4", o);
      return;
    }
    bool isPost = rq.method == "POST";
    bool isChat = path == "/v1/chat/completions" || path == "/chat/completions";
    bool isComp = path == "/v1/completions" || path == "/completions";
    bool isTok = path == "/tokenize", isDetok = path == "/detokenize";
    if (!isChat && !isComp && !isTok && !isDetok) { send_error(c, 404, "not found: " + path, "not_found_error"); return; }
    if (!isPost) { send_error(c, 405, "use POST", "invalid_request_error"); return; }
    Json req;
    try {
      req = Json::parse_full(rq.body);
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("invalid JSON body: ") + e.what());
    }
    if (!req.is_obj()) throw ApiError(400, "request body must be a JSON object");
    if (isTok) {
      Json arr = Json::array(), j = Json::object();
      for (int t : R.tok->encode(req.get_str("content"), req.get_bool("parse_special", true)))
        arr.push(Json::number(t));
      j.set("tokens", arr);
      send_json(c, 200, j);
    } else if (isDetok) {
      std::vector<int> ids;
      if (const Json* t = req.find("tokens"); t && t->is_arr())
        for (auto& v : t->arr)
          if (v.is_num() && v.num >= 0 && v.num < R.tok->vocab_size()) ids.push_back((int)v.num);
      Json j = Json::object();
      j.set("content", Json::string(R.tok->decode(ids)));
      send_json(c, 200, j);
    } else {
      complete(R, req, c, isChat);
    }
  } catch (const ApiError& e) {
    if (!c.responded) send_error(c, e.status, e.what(), e.type);
  }
}

int serve(Runtime& R) {
  HttpServer srv(R.S.host, R.S.port);  // bind first: /health answers 503 while the model loads
  std::thread([&] { srv.serve([&](const HttpRequest& rq, HttpConn& c) { handle(R, rq, c); }); }).detach();
  fprintf(stderr, "[fq] listening on http://%s:%d  (loading model...)\n", R.S.host.c_str(), srv.port());
  R.load();
  R.ready = true;
  fprintf(stderr, "[fq] ready: model '%s', ctx %d, draft %s (max %d), endpoints /v1/chat/completions /v1/completions /v1/models /health /memory /metrics\n",
          R.model_id.c_str(), R.S.ctx, R.spec ? "mtp" : "none", R.spec ? R.S.draft_max : 0);
  while (true) pause();
}

}  // namespace

// ------------------------------------------------------------------------------------------------ terminal chat
static int run_chat(Runtime& R) {
  R.load();
  R.ready = true;
  bool tty = isatty(1);
  const char* dim = tty ? "\033[2m" : "";
  const char* rst = tty ? "\033[0m" : "";
  Json messages = Json::array();
  if (!R.S.system.empty()) {
    Json m = Json::object();
    m.set("role", Json::string("system"));
    m.set("content", Json::string(R.S.system));
    messages.push(m);
  }
  bool oneshot = !R.S.prompt.empty();
  Sampler smp;
  smp.temp = R.S.temp; smp.top_k = R.S.top_k; smp.top_p = R.S.top_p; smp.presence = R.S.presence;
  smp.rng.seed(make_seed(R.S.seed));
  int max_tokens = R.S.n_predict < 0 ? 1 << 30 : R.S.n_predict;
  if (!oneshot) fprintf(stderr, "[fq] interactive chat: /reset clears the conversation, /mem shows memory, /exit quits\n");
  while (true) {
    std::string user;
    if (oneshot) {
      user = R.S.prompt;
    } else {
      fprintf(stdout, "%s> %s", tty ? "\033[1m" : "", rst);
      fflush(stdout);
      if (!std::getline(std::cin, user)) break;
      if (user == "/exit" || user == "/quit") break;
      if (user == "/reset") {
        Json keep = Json::array();
        if (!R.S.system.empty()) keep.push(messages.arr[0]);
        messages = keep;
        fprintf(stderr, "[fq] conversation cleared\n");
        continue;
      }
      if (user == "/mem") { fprintf(stderr, "[fq] memory: %s\n", R.mem_line().c_str()); continue; }
      if (user.empty()) continue;
    }
    Json um = Json::object();
    um.set("role", Json::string("user"));
    if (!R.S.images.empty()) {  // --image: attached to the first message
      Json parts = Json::array();
      for (auto& f : R.S.images) {
        Json p = Json::object();
        p.set("type", Json::string("image"));
        p.set("image", Json::string(f));
        parts.push(p);
      }
      Json t = Json::object();
      t.set("type", Json::string("text"));
      t.set("text", Json::string(user));
      parts.push(t);
      um.set("content", parts);
      R.S.images.clear();
    } else {
      um.set("content", Json::string(user));
    }
    messages.push(um);
    std::vector<Json> parts;
    std::vector<int> ids;
    try {
      ids = render_chat(*R.tok, messages, nullptr, R.S.effort, R.images ? &parts : nullptr);
      std::vector<PendingImage> imgs = load_images(R, parts, true);
      double t_img = 0;
      ids = expand_images(R, ids, imgs, &t_img);
      if (!imgs.empty()) fprintf(stderr, "%s[%zu image(s) encoded in %.2fs]%s\n", dim, imgs.size(), t_img, rst);
    } catch (const std::exception& e) {
      if (dynamic_cast<const GpuError*>(&e)) R.gen->recover();
      fprintf(stderr, "error: %s\n", e.what());
      if (oneshot) return 1;
      messages.arr.pop_back();
      continue;
    }
    ChatParser parser(*R.tok, R.S.effort != "off", false, {});
    bool inReasoning = false;
    smp.seen.clear();
    GenResult res;
    try {
    res = R.gen->run(ids, smp, max_tokens, R.spec ? R.S.draft_max : 0, [&](int t) {
      parser.feed(t);
      std::string r = parser.take_reasoning(), c = parser.take_content();
      if (!r.empty() && !R.S.hide_reasoning) {
        if (!inReasoning) { fputs(dim, stdout); inReasoning = true; }
        fputs(r.c_str(), stdout);
      }
      if (!c.empty()) {
        if (inReasoning) { fprintf(stdout, "%s\n\n", rst); inReasoning = false; }
        fputs(c.c_str(), stdout);
      }
      fflush(stdout);
      return true;
    });
    } catch (const GpuError& e) {
      R.gen->recover();
      fprintf(stderr, "%s\nerror: GPU error: %s (engine reset; the system may be short of memory: %s)%s\n", rst,
              e.what(), R.mem_line().c_str(), rst);
      if (oneshot) return 1;
      messages.arr.pop_back();
      continue;
    }
    parser.finish();
    std::string c = parser.take_content();
    if (inReasoning) fputs(rst, stdout);
    fprintf(stdout, "%s\n", c.c_str());
    fflush(stdout);
    fprintf(stderr, "%s[prompt %d tok (cached %d), %.1f tok/s | gen %d tok, %.1f tok/s", dim, res.n_prompt,
            res.n_cached, res.t_prompt > 0 ? (res.n_prompt - res.n_cached) / res.t_prompt : 0.0, res.n_gen,
            res.t_gen > 0 ? res.n_gen / res.t_gen : 0.0);
    if (res.draft_n) fprintf(stderr, ", draft accept %.0f%%", 100.0 * res.draft_accepted / res.draft_n);
    fprintf(stderr, "%s | %s]%s\n", res.finish == GenResult::Length ? ", length limit" : "", R.mem_short().c_str(), rst);
    if (oneshot) break;
    Json am = Json::object();
    am.set("role", Json::string("assistant"));
    am.set("content", Json::string(parser.content));
    am.set("reasoning_content", Json::string(parser.reasoning));
    messages.push(am);
  }
  return 0;
}

int main(int argc, char** argv) {
  Runtime R;
  Settings& S = R.S;
  if (const char* m = getenv("FASTQWEN_MODEL")) S.dir = m;
  if (const char* k = getenv("FASTQWEN_API_KEY")) S.api_key = k;
  int i = 1;
  if (argc > 1 && argv[1][0] != '-') S.mode = argv[i++];
  for (; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); }
      return argv[++i];
    };
    auto num = [&]() -> double {
      std::string v = next();
      char* end;
      double d = strtod(v.c_str(), &end);
      if (*end || v.empty()) { fprintf(stderr, "invalid number for %s: %s\n", a.c_str(), v.c_str()); exit(1); }
      return d;
    };
    if (a == "-m" || a == "--model") S.dir = next();
    else if (a == "-c" || a == "--ctx-size") S.ctx = (int)num();
    else if (a == "-b" || a == "--batch-size") S.batch = (int)num();
    else if (a == "--draft") S.draft = next();
    else if (a == "--draft-max") S.draft_max = (int)num();
    else if (a == "--cache-slots") S.cache_slots = (int)num();
    else if (a == "--cache-lanes") S.cache_lanes = (int)num();
    else if (a == "--draft-p-min") S.draft_p_min = (float)num();
    else if (a == "--fp8-dense") {
      std::string m = next();
      if (m != "main" && m != "all") { fprintf(stderr, "--fp8-dense: main | all\n"); return 1; }
      S.dense = m == "all" ? DenseFP8::All : DenseFP8::Main;
    } else if (a == "--no-warmup") S.warmup = false;
    else if (a == "--temp") S.temp = (float)num();
    else if (a == "--top-k") S.top_k = (int)num();
    else if (a == "--top-p") S.top_p = (float)num();
    else if (a == "--presence-penalty") S.presence = (float)num();
    else if (a == "--seed") S.seed = (long long)num();
    else if (a == "-n" || a == "--n-predict") S.n_predict = (int)num();
    else if (a == "--reasoning-effort") S.effort = next();
    else if (a == "--host") S.host = next();
    else if (a == "--port") S.port = (int)num();
    else if (a == "--api-key") S.api_key = next();
    else if (a == "--alias") S.alias = next();
    else if (a == "-p" || a == "--prompt") S.prompt = next();
    else if (a == "-f" || a == "--file") S.prompt = read_file(next());
    else if (a == "-s" || a == "--system") S.system = next();
    else if (a == "--hide-reasoning") S.hide_reasoning = true;
    else if (a == "-i" || a == "--image") S.images.push_back(next());
    else if (a == "--image-max-tokens") S.image_max_tokens = (int)num();
    else if (a == "--no-image-urls") S.image_urls = false;
    else if (a == "--no-vision") S.vision = false;
    else if (a == "--expert-cache") S.expert_cache = std::stod(next());
    else if (a == "--expert-cache-dir") S.expert_cache_dir = next();
    else if (a == "--vision-backend") S.vision_backend = next();
    else if (a == "--vision-ane") S.vision_ane = next();
    else if (a == "-h" || a == "--help") { usage(stdout); return 0; }
    else if (a == "--version") { printf("fastqwen %s\n", kVersion); return 0; }
    else { fprintf(stderr, "unknown option: %s\n\n", a.c_str()); usage(stderr); return 1; }
  }
  if (S.mode == "help") { usage(stdout); return 0; }
  if (S.mode.empty()) S.mode = S.prompt.empty() ? "" : "run";
  if (S.mode != "serve" && S.mode != "run") { usage(stderr); return 1; }
  if (S.dir.empty()) { fprintf(stderr, "error: no model directory (-m DIR or $FASTQWEN_MODEL)\n"); return 1; }
  if (S.draft != "none" && S.draft != "mtp") { fprintf(stderr, "--draft: none | mtp\n"); return 1; }
  if (S.draft_max < 1 || S.draft_max > 6) { fprintf(stderr, "--draft-max: 1..6\n"); return 1; }
  if (S.cache_slots < 0 || S.cache_slots > 64) { fprintf(stderr, "--cache-slots: 0..64\n"); return 1; }
  if (S.cache_lanes < 1 || S.cache_lanes > 4) { fprintf(stderr, "--cache-lanes: 1..4\n"); return 1; }
  if (S.effort != "off" && S.effort != "low" && S.effort != "high" && S.effort != "xhigh") {
    fprintf(stderr, "--reasoning-effort: off | low | high | xhigh\n");
    return 1;
  }
  if (S.vision_backend != "gpu" && S.vision_backend != "ane" && S.vision_backend != "auto") {
    fprintf(stderr, "--vision-backend: gpu | ane | auto\n");
    return 1;
  }
  if (S.image_max_tokens < 64 || S.image_max_tokens > 16384) { fprintf(stderr, "--image-max-tokens: 64..16384\n"); return 1; }
  if (S.ctx < 256 || S.batch < 1) { fprintf(stderr, "invalid --ctx-size / --batch-size\n"); return 1; }
  while (!S.dir.empty() && S.dir.back() == '/') S.dir.pop_back();
  R.model_id = S.alias.empty() ? S.dir.substr(S.dir.find_last_of('/') + 1) : S.alias;
  if (S.mode == "serve") return serve(R);
  return run_chat(R);
}
