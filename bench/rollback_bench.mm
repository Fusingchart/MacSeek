// bench_rollback_bench: compare baseline 805.65 MiB memset + O(pos) snapshot/restore against targeted reset_tail +
// O(1) rollback checkpoints at 1,024, 16,384, and 65,536 tokens.
// Usage: bench_rollback_bench [--iters N] [--model]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/timer.hpp"
#include "kernels/attn.hpp"
#include "model/ds41.hpp"
#include "model/engram_hash.hpp"

using namespace ms;
namespace A = ms::attn;

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Baseline full memset of all attention state buffers (805.65 MiB at default max_pos = 262,144).
static size_t baseline_full_reset(A::State& s) {
  size_t z = 0;
  for (int L = 0; L < A::kLayers; L++) { memset(s.win[L].cpu(), 0, s.win[L].size); z += s.win[L].size; }
  for (int i = 0; i < 4; i++) {
    memset(s.ckv[i].cpu(), 0, s.ckv[i].size); z += s.ckv[i].size;
    memset(s.ikey[i].cpu(), 0, s.ikey[i].size); z += s.ikey[i].size;
    memset(s.cst[i].cpu(), 0, s.cst[i].size); z += s.cst[i].size;
  }
  return z;
}

// Baseline full O(pos) snapshot of persistent_state.
static std::vector<std::vector<char>> baseline_snapshot(const A::State& s, int pos, size_t& bytes_out) {
  std::vector<std::vector<char>> out;
  bytes_out = 0;
  for (const auto& sp : A::persistent_state(s, pos)) {
    out.emplace_back((const char*)sp.buf.cpu(), (const char*)sp.buf.cpu() + sp.bytes);
    bytes_out += sp.bytes;
  }
  return out;
}

// Baseline restore: full reset + memcpy all saved spans.
static size_t baseline_restore(A::State& s, int pos, const std::vector<std::vector<char>>& snap) {
  size_t bytes = baseline_full_reset(s);
  auto spans = A::persistent_state(s, pos);
  for (size_t i = 0; i < spans.size(); i++) {
    memcpy(spans[i].buf.cpu(), snap[i].data(), spans[i].bytes);
    bytes += spans[i].bytes;
  }
  return bytes;
}

// O(1) rollback checkpoint capture: win[0..39] + cst[0..3] + EngramHasher::State.
static ds41::RollbackCheckpoint o1_checkpoint(const A::State& s, int pos, size_t& bytes_out) {
  ds41::RollbackCheckpoint ckpt;
  ckpt.pos = pos;
  EngramHasher::State hs{};
  ckpt.hasher.assign((const char*)&hs, (const char*)&hs + sizeof hs);
  size_t win_b = 0, cst_b = 0;
  for (int L = 0; L < A::kLayers; L++) win_b += s.win[L].size;
  for (int i = 0; i < 4; i++) cst_b += s.cst[i].size;
  ckpt.win.resize(win_b);
  ckpt.cst.resize(cst_b);
  size_t off = 0;
  for (int L = 0; L < A::kLayers; L++) { memcpy(ckpt.win.data() + off, s.win[L].cpu(), s.win[L].size); off += s.win[L].size; }
  off = 0;
  for (int i = 0; i < 4; i++) { memcpy(ckpt.cst.data() + off, s.cst[i].cpu(), s.cst[i].size); off += s.cst[i].size; }
  bytes_out = ckpt.bytes();
  return ckpt;
}

// O(1) rollback restore: copy win + cst + reset_tail(pos).
static size_t o1_rollback(A::State& s, const ds41::RollbackCheckpoint& ckpt) {
  size_t off = 0, copied = 0;
  for (int L = 0; L < A::kLayers; L++) {
    memcpy(s.win[L].cpu(), ckpt.win.data() + off, s.win[L].size);
    off += s.win[L].size;
    copied += s.win[L].size;
  }
  off = 0;
  for (int i = 0; i < 4; i++) {
    memcpy(s.cst[i].cpu(), ckpt.cst.data() + off, s.cst[i].size);
    off += s.cst[i].size;
    copied += s.cst[i].size;
  }
  const size_t zeroed = A::reset_tail(s, ckpt.pos);
  return copied + zeroed + ckpt.hasher.size();
}

static void bench_attn_state(int iters) {
  A::Options o;
  o.max_pos = 262144;
  o.max_chunk = 16;
  o.pf_mpp = false;
  o.pf_score_reg = false;
  A::State st;
  A::init(st, o);

  const int positions[3] = {1024, 16384, 65536};
  printf("=== Attention State Rollback Benchmark (max_pos=%d, iters=%d) ===\n", o.max_pos, iters);

  // Full reset comparison
  std::vector<double> t_base_rst, t_new_rst;
  size_t base_rst_b = 0, new_rst_b = 0;
  for (int i = 0; i < iters; i++) {
    Timer t0; base_rst_b = baseline_full_reset(st); t_base_rst.push_back(t0.ms());
    Timer t1; new_rst_b = A::reset_from(st, 0); t_new_rst.push_back(t1.ms());
  }
  printf("reset(pos=0): baseline %.2f ms (%.2f MiB) -> post-fix %.2f ms (%.2f MiB), %.1fx speedup\n\n",
         median(t_base_rst), base_rst_b / 1048576.0, median(t_new_rst), new_rst_b / 1048576.0,
         median(t_base_rst) / std::max(median(t_new_rst), 1e-6));

  printf("%-8s | %-26s | %-26s | %-26s | %-26s\n",
         "pos", "base snapshot", "o1 checkpoint", "base restore", "o1 rollback");
  printf("---------+----------------------------+----------------------------+----------------------------+---------------------------\n");

  for (int pos : positions) {
    std::vector<double> t_bsnap, t_ckpt, t_brest, t_rb;
    size_t bsnap_b = 0, ckpt_b = 0, brest_b = 0, rb_b = 0;
    for (int i = 0; i < iters; i++) {
      Timer t0;
      auto snap = baseline_snapshot(st, pos, bsnap_b);
      t_bsnap.push_back(t0.ms());

      Timer t1;
      auto ckpt = o1_checkpoint(st, pos, ckpt_b);
      t_ckpt.push_back(t1.ms());

      Timer t2;
      brest_b = baseline_restore(st, pos, snap);
      t_brest.push_back(t2.ms());

      Timer t3;
      rb_b = o1_rollback(st, ckpt);
      t_rb.push_back(t3.ms());
    }
    if (rb_b > 5926912 + sizeof(EngramHasher::State)) {
      fprintf(stderr, "ERROR: rollback memory traffic %zu exceeds 5.65 MiB budget\n", rb_b);
      std::abort();
    }
    printf("%-8d | %6.2f ms (%6.2f MiB)    | %6.2f ms (%6.2f MiB)    | %6.2f ms (%6.2f MiB)    | %6.2f ms (%6.2f MiB)\n",
           pos,
           median(t_bsnap), bsnap_b / 1048576.0,
           median(t_ckpt), ckpt_b / 1048576.0,
           median(t_brest), brest_b / 1048576.0,
           median(t_rb), rb_b / 1048576.0);
  }
}

static void bench_model_api(int iters) {
  printf("\n=== ds41::Model API Benchmark (iters=%d) ===\n", iters);
  ds41::Model m;
  const int positions[3] = {1024, 16384, 65536};
  std::vector<int32_t> toks(65536, 100);
  for (int pos : positions) {
    m.reset();
    m.prefill(toks.data(), pos);

    std::vector<double> t_snap, t_ckpt, t_rb, t_rest, t_rst;
    size_t snap_b = 0, ckpt_b = 0;
    for (int i = 0; i < iters; i++) {
      Timer t0; auto sp = m.snapshot(); t_snap.push_back(t0.ms()); snap_b = sp->bytes();
      Timer t1; auto ck = m.checkpoint(); t_ckpt.push_back(t1.ms()); ckpt_b = ck->bytes();
      Timer t2; bool ok_rb = m.rollback(*ck); t_rb.push_back(t2.ms());
      if (!ok_rb) { fprintf(stderr, "ERROR: Model::rollback failed at pos=%d\n", pos); std::abort(); }
      Timer t3; bool ok_rs = m.restore(*sp); t_rest.push_back(t3.ms());
      if (!ok_rs) { fprintf(stderr, "ERROR: Model::restore failed at pos=%d\n", pos); std::abort(); }
    }
    for (int i = 0; i < iters; i++) {
      Timer t4; m.reset(); t_rst.push_back(t4.ms());
    }
    printf("pos=%-6d | snapshot %.2f ms (%.2f MiB) | checkpoint %.2f ms (%.2f MiB) | rollback %.2f ms | restore %.2f ms | reset %.2f ms\n",
           pos, median(t_snap), snap_b / 1048576.0, median(t_ckpt), ckpt_b / 1048576.0,
           median(t_rb), median(t_rest), median(t_rst));
  }
}

int main(int argc, char** argv) {
  int iters = 5;
  bool with_model = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--iters" && i + 1 < argc) iters = std::max(1, atoi(argv[++i]));
    else if (a == "--model") with_model = true;
  }
  bench_attn_state(iters);
  if (with_model) bench_model_api(iters);
  return 0;
}
