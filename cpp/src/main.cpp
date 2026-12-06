#include <algorithm>
#include <numeric>
#include <random>
#include <string>

#include "metal_model.h"
#include "model.h"
#include "sampler.h"
#include "tokenizer.h"
#include "vision.h"
#include "vision_ane.h"

using namespace fq;

static void usage() {
  fprintf(stderr,
          "fastqwen (C++/NEON engine for Qwen4-35B-A3B-FP8)\n"
          "  -m DIR             model directory\n"
          "  -p TEXT            user prompt (chat template applied)\n"
          "  --raw              treat -p as raw text (no chat template)\n"
          "  --system TEXT      optional system prompt\n"
          "  --effort E         reasoning effort: off|low|high|xhigh (default high)\n"
          "  -n N               max new tokens (default 512)\n"
          "  --temp T --top-k K --top-p P --presence P --seed S   sampling (temp 0 = greedy)\n"
          "  --backend B        metal|cpu (default metal: GPU via the shared Metal kernels)\n"
          "  --ctx N            max context for the Metal backend (default 16384)\n"
          "  --threads N        CPU worker threads (default: all cores)\n"
          "  --fp8-dense M      none|main|all: re-quantize BF16 projections to block FP8 (default none)\n"
          "  --chunk N          prefill chunk size (default 4096)\n"
          "  --test-ids a,b,c --dump FILE [--prefill]   write per-position logits (float32) for validation\n"
          "  --bench N          decode N tokens after the prompt and report speed\n"
          "  -f FILE            read the prompt text from FILE\n"
          "  --prompt-tokens N  repeat/truncate the prompt token ids to exactly N tokens (long-context benchmarks)\n"
          "  --report N         print throughput every N tokens during prefill and decode\n"
          "  --mtp              speculative decoding with the model's MTP head (Metal; lossless)\n"
          "  --expert-cache GB  keep only GB of routed experts in memory, read the rest from SSD on demand (Metal)\n"
          "  --vision-dump IMG PREFIX [--image-max-tokens N]   preprocess + encode IMG: PREFIX.patches.bin\n"
          "                     (int32 gh, gw, then float32 patches) and PREFIX.feat.bin (float32 [tokens][hidden]);\n"
          "                     with --vision-ane PKG the features come from the Core ML (ANE) model\n");
}

// prints only complete UTF-8 sequences
struct Utf8Out {
  std::string buf;
  void put(const std::string& s) {
    buf += s;
    size_t n = buf.size(), cut = n;
    // find last lead byte; if its sequence is incomplete, hold it back
    for (size_t k = 1; k <= 4 && k <= n; k++) {
      unsigned char c = buf[n - k];
      if ((c & 0xC0) == 0x80) continue;
      int need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
      if ((int)k < need) cut = n - k;
      break;
    }
    fwrite(buf.data(), 1, cut, stdout);
    fflush(stdout);
    buf.erase(0, cut);
  }
};

int main(int argc, char** argv) {
  std::string dir, prompt, system, effort = "high", test_ids, dump, backend = "metal", vis_img, vis_out, vis_ane;
  int image_max_tokens = 1024;
  bool raw = false, prefill_test = false;
  int max_new = 512, bench = 0, chunk = 4096, prompt_tokens = 0, report = 0;
  Options opt;
  Sampler smp;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      FQ_CHECK(i + 1 < argc, "missing value for %s\n", a.c_str());
      return argv[++i];
    };
    if (a == "-m") dir = next();
    else if (a == "-p") prompt = next();
    else if (a == "--system") system = next();
    else if (a == "--raw") raw = true;
    else if (a == "--effort") effort = next();
    else if (a == "-n") max_new = std::stoi(next());
    else if (a == "--temp") smp.temp = std::stof(next());
    else if (a == "--top-k") smp.top_k = std::stoi(next());
    else if (a == "--top-p") smp.top_p = std::stof(next());
    else if (a == "--presence") smp.presence = std::stof(next());
    else if (a == "--seed") smp.rng.seed(std::stoull(next()));
    else if (a == "--threads") opt.threads = std::stoi(next());
    else if (a == "--chunk") chunk = std::stoi(next());
    else if (a == "--backend") backend = next();
    else if (a == "--ctx") opt.max_context = std::stoi(next());
    else if (a == "--fp8-dense") {
      std::string m = next();
      opt.dense_fp8 = m == "all" ? DenseFP8::All : m == "main" ? DenseFP8::Main : DenseFP8::None;
    } else if (a == "--test-ids") test_ids = next();
    else if (a == "--dump") dump = next();
    else if (a == "--prefill") prefill_test = true;
    else if (a == "--bench") bench = std::stoi(next());
    else if (a == "-f") {
      std::string path = next();
      FILE* f = fopen(path.c_str(), "rb");
      FQ_CHECK(f, "cannot open %s\n", path.c_str());
      prompt.clear();
      char buf[65536];
      size_t n;
      while ((n = fread(buf, 1, sizeof buf, f)) > 0) prompt.append(buf, n);
      fclose(f);
    } else if (a == "--prompt-tokens") prompt_tokens = std::stoi(next());
    else if (a == "--report") report = std::stoi(next());
    else if (a == "--mtp") opt.mtp = true;
    else if (a == "--expert-cache") opt.expert_cache_gb = std::stod(next());
    else if (a == "--expert-cache-dir") opt.expert_cache_dir = next();
    else if (a == "--vision-dump") { vis_img = next(); vis_out = next(); }
    else if (a == "--image-max-tokens") image_max_tokens = std::stoi(next());
    else if (a == "--vision-ane") vis_ane = next();
    else { usage(); return a == "-h" || a == "--help" ? 0 : 1; }
  }
  if (dir.empty()) { usage(); return 1; }
  opt.max_chunk = chunk;
  std::unique_ptr<Engine> eng;
  if (backend == "metal" && metal_available()) eng = make_metal_engine(dir, opt);
  else eng = std::make_unique<Model>(dir, opt);
  Engine& model = *eng;
  const Config& c = model.cfg();

  if (!vis_img.empty()) {
    std::string bytes, err;
    ImagePatches px;
    FQ_CHECK(fetch_image(vis_img, bytes, err, false, true), "%s\n", err.c_str());
    ImageOpts o;
    int f = c.vis.patch * c.vis.merge;
    o.max_pixels = image_max_tokens * f * f;
    o.min_pixels = std::min(o.min_pixels, o.max_pixels);
    FQ_CHECK(preprocess_image(bytes, c, o, px, err), "%s\n", err.c_str());
    std::vector<float> feat;
    std::unique_ptr<VisionANE> ane;
    if (!vis_ane.empty()) {
      ane = VisionANE::open(vis_ane, dir, c, err);
      FQ_CHECK(ane, "%s\n", err.c_str());
    }
    auto enc = [&] {
      if (ane) FQ_CHECK(ane->encode(px.data.data(), px.gh, px.gw, feat, err), "%s\n", err.c_str());
      else FQ_CHECK(model.encode_image(px.data.data(), px.gh, px.gw, feat), "no vision tower\n");
    };
    double t0 = now_s();
    enc();
    double t1 = now_s();
    enc();
    fprintf(stderr, "image %dx%d -> patches %dx%d, %zu tokens; encode %.3fs (first %.3fs)\n", px.src_w, px.src_h, px.gh,
            px.gw, feat.size() / c.hidden, now_s() - t1, t1 - t0);
    FILE* fp = fopen((vis_out + ".patches.bin").c_str(), "wb");
    int g[2] = {px.gh, px.gw};
    fwrite(g, 4, 2, fp);
    fwrite(px.data.data(), 4, px.data.size(), fp);
    fclose(fp);
    fp = fopen((vis_out + ".feat.bin").c_str(), "wb");
    fwrite(feat.data(), 4, feat.size(), fp);
    fclose(fp);
    return 0;
  }
  if (!test_ids.empty()) {
    std::vector<int> ids;
    size_t p = 0;
    while (p < test_ids.size()) {
      size_t e = test_ids.find(',', p);
      if (e == std::string::npos) e = test_ids.size();
      ids.push_back(std::stoi(test_ids.substr(p, e - p)));
      p = e + 1;
    }
    std::vector<float> all, lg;
    if (prefill_test) {
      for (size_t i = 0; i < ids.size(); i += chunk) {
        int n = (int)std::min<size_t>(chunk, ids.size() - i);
        model.forward(ids.data() + i, n, lg, true);
        all.insert(all.end(), lg.begin(), lg.end());
      }
    } else {
      for (int id : ids) {
        model.forward(&id, 1, lg);
        all.insert(all.end(), lg.begin(), lg.end());
      }
    }
    FILE* f = fopen(dump.c_str(), "wb");
    fwrite(all.data(), 4, all.size(), f);
    fclose(f);
    fprintf(stderr, "wrote %zu x %d logits to %s\n", ids.size(), c.vocab, dump.c_str());
    return 0;
  }

  Tokenizer tok(dir);
  std::vector<int> ids = raw ? tok.encode(prompt, true) : tok.chat_prompt(system, prompt, effort);
  int im_end = tok.special("<|im_end|>"), eot = tok.special("<|endoftext|>");
  if (prompt_tokens > 0 && !ids.empty()) {
    std::vector<int> r(prompt_tokens);
    for (int i = 0; i < prompt_tokens; i++) r[i] = ids[i % ids.size()];
    ids.swap(r);
  }
  fprintf(stderr, "[fq] prompt: %zu tokens\n", ids.size());
  std::vector<float> lg;
  double t0 = now_s(), tr = t0;
  size_t lastr = 0;
  for (size_t i = 0; i < ids.size(); i += chunk) {
    int n = (int)std::min<size_t>(chunk, ids.size() - i);
    if (i + n < ids.size() && !getenv("FQ_NO_PREFETCH"))
      model.prefetch(ids.data() + i + n, (int)std::min<size_t>(chunk, ids.size() - i - n), (int)std::min<size_t>(i + n, 2));
    model.forward(ids.data() + i, n, lg);
    size_t done = i + n;
    if (report && (done / report != lastr / report || done == ids.size())) {
      double t = now_s();
      fprintf(stderr, "[fq] prefill %6zu/%zu  %.1f tok/s (last %zu: %.1f tok/s)\n", done, ids.size(), done / (t - t0),
              done - lastr, (done - lastr) / (t - tr));
      tr = t;
      lastr = done;
    }
  }
  double t1 = now_s();
  fprintf(stderr, "[fq] prefill %.1f tok/s (%.2fs)\n", ids.size() / (t1 - t0), t1 - t0);
  if (bench) {
    smp.temp = 0;
    max_new = bench;
  }
  Utf8Out out;
  if (!raw && !bench && effort != "off") out.put("<think>");
  int n_gen = 0;
  double tg0 = now_s(), trd = tg0;
  FILE* idsOut = getenv("FQ_IDS_OUT") ? fopen(getenv("FQ_IDS_OUT"), "w") : nullptr;  // testing: generated ids
  if (idsOut) {
    FILE* f = fopen((std::string(getenv("FQ_IDS_OUT")) + ".prompt").c_str(), "w");
    for (size_t i = 0; i < ids.size(); i++) fprintf(f, i ? ",%d" : "%d", ids[i]);
    fclose(f);
  }
  if (model.has_mtp()) {
    // MTP speculative decoding, depth 1: draft d for the token after `cur`, verify [cur, d] in one forward.
    // Accept iff the main model's own sample at that position equals d -> output distribution unchanged.
    // FQ_MTP_ORACLE=a,b,c (testing): use these tokens as drafts instead of the MTP head's.
    std::vector<int> oracle;
    if (const char* o = getenv("FQ_MTP_ORACLE"))
      for (const char* q = o; *q;) { oracle.push_back(atoi(q)); while (*q && *q != ',') q++; if (*q) q++; }
    const int V = c.vocab;
    long steps = 0, acc = 0;
    double tDraft = 0, tVerify = 0;
    bool stop = false;
    auto emit = [&](int t) {
      if (!bench && (t == im_end || t == eot)) { stop = true; return; }
      if (!bench) out.put(tok.token_bytes(t));
      if (idsOut) fprintf(idsOut, n_gen ? ",%d" : "%d", t);
      n_gen++;
      if (report && n_gen % report == 0) {
        double t2 = now_s();
        fprintf(stderr, "[fq] decode %6d tokens (ctx %zu)  avg %.2f tok/s, last %d: %.2f tok/s, accept %.1f%%\n", n_gen,
                ids.size() + n_gen, n_gen / (t2 - tg0), report, report / (t2 - trd), 100.0 * acc / std::max(1L, steps));
        trd = t2;
      }
      if (n_gen >= max_new) stop = true;
    };
    int cur = smp.sample(lg);
    std::vector<int> pend{cur};
    std::vector<float> l1;
    while (true) {
      emit(cur);
      if (stop) break;
      double ta = now_s();
      int d = model.mtp_draft(pend.data(), (int)pend.size());
      double tb = now_s();
      tDraft += tb - ta;
      if (n_gen < (int)oracle.size()) d = oracle[n_gen];
      int in[2] = {cur, d};
      model.spec_forward(in, 2, lg);
      tVerify += now_s() - tb;
      l1.assign(lg.begin() + V, lg.begin() + 2 * V);
      lg.resize(V);
      int s1 = smp.sample(lg);
      steps++;
      if (s1 == d) {
        acc++;
        emit(d);
        if (stop) break;
        cur = smp.sample(l1);
        pend = {d, cur};
      } else {
        model.spec_reject();
        cur = s1;
        pend = {s1};
      }
    }
    double tg1 = now_s();
    if (idsOut) fclose(idsOut);
    printf("\n");
    fprintf(stderr, "[fq] decode %d tokens, %.2f tok/s | MTP accept %.1f%% (%ld/%ld), %.2f tokens/step\n", n_gen,
            n_gen / (tg1 - tg0), 100.0 * acc / std::max(1L, steps), acc, steps, (double)n_gen / std::max(1L, steps));
    fprintf(stderr, "[fq] per step: draft %.2f ms, verify %.2f ms\n", tDraft / steps * 1e3, tVerify / steps * 1e3);
    return 0;
  }
  for (; n_gen < max_new; n_gen++) {
    int next = smp.sample(lg);
    if (!bench && (next == im_end || next == eot)) break;
    if (!bench) out.put(tok.token_bytes(next));
    if (idsOut) fprintf(idsOut, n_gen ? ",%d" : "%d", next);
    model.forward(&next, 1, lg);
    if (report && (n_gen + 1) % report == 0) {
      double t = now_s();
      fprintf(stderr, "[fq] decode %6d tokens (ctx %zu)  avg %.2f tok/s, last %d: %.2f tok/s\n", n_gen + 1,
              ids.size() + n_gen + 1, (n_gen + 1) / (t - tg0), report, report / (t - trd));
      trd = t;
    }
  }
  double tg1 = now_s();
  if (idsOut) fclose(idsOut);
  printf("\n");
  fprintf(stderr, "[fq] decode %d tokens, %.2f tok/s\n", n_gen, n_gen / (tg1 - tg0));
  return 0;
}
