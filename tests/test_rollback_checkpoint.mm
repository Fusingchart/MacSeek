// Regression & unit tests for zero-copy rollback checkpoints and targeted KV tail-row zeroing:
//   1. Tail-row zeroing & byte-count invariants (fails if full 805.65 MiB zeroing is reintroduced)
//   2. Branch-aliasing invalidation & repeated rollback to the same cut point (kv_epoch_ monotonicity)
//   3. Multi-turn thinking-mode attention-stack bit-exactness: full snapshot/restore vs zero-copy rollback
//   4. Model-level (opt-in via --model or MACSEEK_TEST_MODEL=1): kv_epoch_ invalidation on rollback/reset/load_state/restore,
//      branch-aliasing rejection, non-mutation on stale rollback, and bit-exact multi-turn logits/tokens.
#include "attn_test_util.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#include "core/env.hpp"
#include "model/ds41.hpp"
#include "model/engram_hash.hpp"

using namespace ms;
namespace A = ms::attn;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                              \
    }                                                                            \
  } while (0)

static bool all_byte(const void* p, size_t n, uint8_t val) {
  const auto* b = (const uint8_t*)p;
  for (size_t i = 0; i < n; i++) {
    if (b[i] != val) return false;
  }
  return true;
}

// 1. Verify attn::reset, attn::reset_from, and attn::reset_tail zero only kRowPad tail rows (plus win/cst at pos==0)
//    and fail immediately if full 805.65 MiB zeroing is reintroduced.
static void test_reset_and_tail_zeroing() {
  printf("[1] tail-row zeroing & byte-count regression (max_pos=262144)\n");
  A::Options o;
  o.max_pos = 262144;
  o.max_chunk = 16;
  o.pf_mpp = false;
  o.pf_score_reg = false;
  A::State st;
  A::init(st, o);

  constexpr size_t kExpectedTailBytes = 655360;     // 4 * 128 * (512 + 128) * 2 B = 0.625 MiB
  constexpr size_t kExpectedWinBytes = 5242880;     // 40 * 128 * 512 * 2 B = 5.00 MiB
  constexpr size_t kExpectedCstBytes = 28672;       // (3*2 + 1*1) * 2 * 512 * 4 B = 28 KiB
  constexpr size_t kExpectedResetBytes = kExpectedWinBytes + kExpectedCstBytes + kExpectedTailBytes;  // 5,926,912 B

  const int srcs[4] = {2, 8, 14, 20};
  const uint8_t kSentinel = 0xA5;

  // Test full reset at pos == 0
  for (int L = 0; L < A::kLayers; L++) memset(st.win[L].cpu(), kSentinel, st.win[L].size);
  for (int i = 0; i < 4; i++) {
    memset(st.cst[i].cpu(), kSentinel, st.cst[i].size);
    // Plant sentinel in [0, kRowPad) and immediately past kRowPad, plus near the end of capacity
    memset(st.ckv[i].cpu(), kSentinel, (size_t)(A::kRowPad + 4) * A::kD * 2);
    memset(st.ikey[i].cpu(), kSentinel, (size_t)(A::kRowPad + 4) * A::kID * 2);
    memset((char*)st.ckv[i].cpu() + (size_t)(st.cap[i] - 1) * A::kD * 2, kSentinel, (size_t)A::kD * 2);
    memset((char*)st.ikey[i].cpu() + (size_t)(st.cap[i] - 1) * A::kID * 2, kSentinel, (size_t)A::kID * 2);
  }

  const size_t z0 = A::reset_from(st, 0);
  CHECK(z0 == kExpectedResetBytes);
  for (int L = 0; L < A::kLayers; L++) CHECK(all_byte(st.win[L].cpu(), st.win[L].size, 0));
  for (int i = 0; i < 4; i++) {
    CHECK(all_byte(st.cst[i].cpu(), st.cst[i].size, 0));
    CHECK(all_byte(st.ckv[i].cpu(), (size_t)A::kRowPad * A::kD * 2, 0));
    CHECK(all_byte(st.ikey[i].cpu(), (size_t)A::kRowPad * A::kID * 2, 0));
    // Must NOT have zeroed beyond kRowPad (catches reintroduction of 805.65 MiB full memset)
    CHECK(all_byte((char*)st.ckv[i].cpu() + (size_t)A::kRowPad * A::kD * 2, 4 * (size_t)A::kD * 2, kSentinel));
    CHECK(all_byte((char*)st.ikey[i].cpu() + (size_t)A::kRowPad * A::kID * 2, 4 * (size_t)A::kID * 2, kSentinel));
    CHECK(all_byte((char*)st.ckv[i].cpu() + (size_t)(st.cap[i] - 1) * A::kD * 2, (size_t)A::kD * 2, kSentinel));
    CHECK(all_byte((char*)st.ikey[i].cpu() + (size_t)(st.cap[i] - 1) * A::kID * 2, (size_t)A::kID * 2, kSentinel));
  }

  // Verify attn::reset(st) matches reset_from(st, 0) behavior
  memset(st.win[0].cpu(), kSentinel, st.win[0].size);
  memset(st.cst[0].cpu(), kSentinel, st.cst[0].size);
  memset(st.ckv[0].cpu(), kSentinel, (size_t)A::kD * 2);
  A::reset(st);
  CHECK(all_byte(st.win[0].cpu(), st.win[0].size, 0));
  CHECK(all_byte(st.cst[0].cpu(), st.cst[0].size, 0));
  CHECK(all_byte(st.ckv[0].cpu(), (size_t)A::kRowPad * A::kD * 2, 0));
  CHECK(all_byte((char*)st.ckv[0].cpu() + (size_t)(st.cap[0] - 1) * A::kD * 2, (size_t)A::kD * 2, kSentinel));

  // Test targeted tail zeroing at 1,024, 16,384, and 65,536 tokens (plus an odd position for ratio-2 rounding)
  for (int pos : {1024, 1025, 16384, 65536}) {
    for (int L = 0; L < A::kLayers; L++) memset(st.win[L].cpu(), kSentinel, st.win[L].size);
    for (int i = 0; i < 4; i++) {
      memset(st.cst[i].cpu(), kSentinel, st.cst[i].size);
      const size_t row = (size_t)pos / A::ratio_of(srcs[i]);
      // Active row right before tail
      memset((char*)st.ckv[i].cpu() + (row - 1) * A::kD * 2, kSentinel, (size_t)A::kD * 2);
      memset((char*)st.ikey[i].cpu() + (row - 1) * A::kID * 2, kSentinel, (size_t)A::kID * 2);
      // Tail window [row, row + kRowPad)
      memset((char*)st.ckv[i].cpu() + row * A::kD * 2, kSentinel, (size_t)A::kRowPad * A::kD * 2);
      memset((char*)st.ikey[i].cpu() + row * A::kID * 2, kSentinel, (size_t)A::kRowPad * A::kID * 2);
      // Row right after tail window
      memset((char*)st.ckv[i].cpu() + (row + A::kRowPad) * A::kD * 2, kSentinel, (size_t)A::kD * 2);
      memset((char*)st.ikey[i].cpu() + (row + A::kRowPad) * A::kID * 2, kSentinel, (size_t)A::kID * 2);
    }

    const size_t z = A::reset_from(st, pos);
    CHECK(z == kExpectedTailBytes);
    // win and cst must remain untouched when pos > 0
    for (int L = 0; L < A::kLayers; L++) CHECK(all_byte(st.win[L].cpu(), st.win[L].size, kSentinel));
    for (int i = 0; i < 4; i++) {
      CHECK(all_byte(st.cst[i].cpu(), st.cst[i].size, kSentinel));
      const size_t row = (size_t)pos / A::ratio_of(srcs[i]);
      // Active prefix preserved
      CHECK(all_byte((char*)st.ckv[i].cpu() + (row - 1) * A::kD * 2, (size_t)A::kD * 2, kSentinel));
      CHECK(all_byte((char*)st.ikey[i].cpu() + (row - 1) * A::kID * 2, (size_t)A::kID * 2, kSentinel));
      // Tail padding rows zeroed
      CHECK(all_byte((char*)st.ckv[i].cpu() + row * A::kD * 2, (size_t)A::kRowPad * A::kD * 2, 0));
      CHECK(all_byte((char*)st.ikey[i].cpu() + row * A::kID * 2, (size_t)A::kRowPad * A::kID * 2, 0));
      // Beyond tail padding preserved (catches full 805.65 MiB zeroing regression)
      CHECK(all_byte((char*)st.ckv[i].cpu() + (row + A::kRowPad) * A::kD * 2, (size_t)A::kD * 2, kSentinel));
      CHECK(all_byte((char*)st.ikey[i].cpu() + (row + A::kRowPad) * A::kID * 2, (size_t)A::kID * 2, kSentinel));
    }
  }
  printf("  PASS (reset=5,926,912 B, tail=655,360 B, sentinels preserved)\n");
}

// 2. Verify branch-aliasing invalidation: ckptA@pos1 -> ckptB@pos2 -> rollback(ckptA) -> diverge -> rollback(ckptB)
//    MUST return false without mutating live state, while repeated rollback to ckptA succeeds cleanly.
static void test_branch_aliasing_invalidation() {
  printf("[2] branch-aliasing kv_epoch invalidation & repeated rollback\n");
  A::Options o;
  o.max_pos = 1024;
  o.max_chunk = 16;
  o.pf_mpp = false;
  o.pf_score_reg = false;
  A::State st;
  A::init(st, o);
  A::reset(st);

  auto fill_state = [&](uint8_t win_val, uint8_t cst_val, int pos, EngramHasher::State& hs) {
    for (int L = 0; L < A::kLayers; L++) memset(st.win[L].cpu(), win_val, st.win[L].size);
    for (int i = 0; i < 4; i++) memset(st.cst[i].cpu(), cst_val, st.cst[i].size);
    hs.hist[0] = pos + 1;
    hs.hist[1] = pos + 2;
    hs.hist[2] = pos + 3;
    hs.pos = pos;
  };

  uint64_t kv_epoch = 0;
  EngramHasher::State hs{};

  // Advance to pos1 = 100 and take ckptA
  int pos = 100;
  fill_state(0x11, 0x21, pos, hs);
  auto ckptA = ds41::checkpoint_state(st, hs, pos, kv_epoch);
  CHECK(ckptA != nullptr);
  CHECK(ckptA->pos == 100);
  CHECK(ckptA->epoch == 0);
  CHECK(ckptA->bytes() == 5271552 + sizeof(EngramHasher::State));

  // Advance on branch 1 to pos2 = 200 and take ckptB
  pos = 200;
  fill_state(0x22, 0x32, pos, hs);
  auto ckptB = ds41::checkpoint_state(st, hs, pos, kv_epoch);
  CHECK(ckptB != nullptr);
  CHECK(ckptB->pos == 200);
  CHECK(ckptB->epoch == 0);

  // Roll back to ckptA: must succeed, increment kv_epoch, and refresh ckptA->epoch
  bool mutated = false;
  CHECK(ds41::rollback_state(*ckptA, st, hs, pos, kv_epoch, [&]() { mutated = true; }));
  CHECK(mutated);
  CHECK(pos == 100);
  CHECK(hs.pos == 100 && hs.hist[0] == 101);
  CHECK(kv_epoch == 1);
  CHECK(ckptA->epoch == 1);
  CHECK(all_byte(st.win[0].cpu(), st.win[0].size, 0x11));
  CHECK(all_byte(st.cst[0].cpu(), st.cst[0].size, 0x21));

  // Diverge onto branch 2 past pos2 (pos = 250) and take ckptC
  pos = 250;
  fill_state(0x33, 0x43, pos, hs);
  auto ckptC = ds41::checkpoint_state(st, hs, pos, kv_epoch);
  CHECK(ckptC != nullptr);
  CHECK(ckptC->pos == 250);
  CHECK(ckptC->epoch == 1);

  // Attempt to roll back to ckptB (from discarded branch 1, even though pos >= ckptB->pos):
  // MUST fail and MUST NOT mutate pos, kv_epoch, hs, or live win/cst buffers!
  mutated = false;
  CHECK(!ds41::rollback_state(*ckptB, st, hs, pos, kv_epoch, [&]() { mutated = true; }));
  CHECK(!mutated);
  CHECK(pos == 250);
  CHECK(kv_epoch == 1);
  CHECK(ckptB->epoch == 0);
  CHECK(hs.pos == 250 && hs.hist[0] == 251);
  CHECK(all_byte(st.win[0].cpu(), st.win[0].size, 0x33));
  CHECK(all_byte(st.cst[0].cpu(), st.cst[0].size, 0x43));

  // Repeated rollback to the SAME cut point ckptA MUST succeed cleanly and advance kv_epoch again
  mutated = false;
  CHECK(ds41::rollback_state(*ckptA, st, hs, pos, kv_epoch, [&]() { mutated = true; }));
  CHECK(mutated);
  CHECK(pos == 100);
  CHECK(kv_epoch == 2);
  CHECK(ckptA->epoch == 2);
  CHECK(hs.pos == 100 && hs.hist[0] == 101);
  CHECK(all_byte(st.win[0].cpu(), st.win[0].size, 0x11));
  CHECK(all_byte(st.cst[0].cpu(), st.cst[0].size, 0x21));

  // Branch 3 advances past pos3 = 250; ckptC (from discarded branch 2) MUST also be rejected
  pos = 300;
  fill_state(0x44, 0x54, pos, hs);
  mutated = false;
  CHECK(!ds41::rollback_state(*ckptC, st, hs, pos, kv_epoch, [&]() { mutated = true; }));
  CHECK(!mutated);
  CHECK(pos == 300 && kv_epoch == 2);

  // Reject invalid rollback requests without mutating state (pos < ckpt.pos, corrupted sizes/hasher)
  {
    auto bad = *ckptA;
    bad.pos = 301;
    CHECK(!ds41::rollback_state(bad, st, hs, pos, kv_epoch));
    CHECK(pos == 300 && kv_epoch == 2);
  }
  {
    auto bad = *ckptA;
    bad.hasher.pop_back();
    CHECK(!ds41::rollback_state(bad, st, hs, pos, kv_epoch));
    CHECK(pos == 300 && kv_epoch == 2);
  }
  {
    auto bad = *ckptA;
    bad.win.pop_back();
    CHECK(!ds41::rollback_state(bad, st, hs, pos, kv_epoch));
    CHECK(pos == 300 && kv_epoch == 2);
  }
  printf("  PASS (stale branch checkpoints rejected, repeated same-cut rollback succeeded)\n");
}

// 3. Verify bit-exact multi-turn thinking-mode attention outputs across full snapshot/restore vs zero-copy rollback.
static void test_attn_stack_multiturn_bit_exact() {
  printf("[3] attention-stack multi-turn thinking-mode bit-exactness (snapshot/restore vs zero-copy rollback)\n");
  A::Options o;
  o.max_pos = 4096;
  o.max_chunk = 128;
  A::State st;
  A::init(st, o);
  A::reset(st);

  const std::vector<int> layers = {0, 2, 3, 20, 21, 24};
  std::vector<at::GpuLayer> gl;
  for (int L : layers) gl.emplace_back(L, o.max_chunk);

  auto fill_seeded = [](at::GpuLayer& g, int start, int n, int seed_offset) {
    at::TokIn t;
    for (int i = 0; i < n; i++) {
      at::make_tok(g.L, start + i + seed_offset, t);
      memcpy((float*)g.q.cpu() + (size_t)i * 64 * 512, t.q, sizeof t.q);
      memcpy((float*)g.kv.cpu() + (size_t)i * 512, t.kv, sizeof t.kv);
      memcpy((float*)g.ckv.cpu() + (size_t)i * 512, t.ckv, sizeof t.ckv);
      memcpy((float*)g.cgate.cpu() + (size_t)i * 512, t.cgate, sizeof t.cgate);
      memcpy((float*)g.iq.cpu() + (size_t)i * 32 * 128, t.iq, sizeof t.iq);
      memcpy((float*)g.iw.cpu() + (size_t)i * 32, t.iw, sizeof t.iw);
    }
  };

  struct Capture {
    std::vector<std::vector<float>> outs;
    std::vector<std::vector<int>> topks;
  };
  auto run_steps = [&](int start, const std::vector<int>& chunk_sizes, int seed_offset) {
    Capture cap;
    int pos = start;
    for (int n : chunk_sizes) {
      for (auto& g : gl) {
        fill_seeded(g, pos, n, seed_offset);
        { Enc e; A::encode_layer(e, st, g.io(), pos, n); e.wait(); }
        const float* outp = (const float*)g.out.cpu();
        cap.outs.emplace_back(outp, outp + (size_t)n * 64 * 512);
        if (A::is_index_source(g.L)) {
          const int* tkp = (const int*)st.topk.cpu();
          cap.topks.emplace_back(tkp, tkp + (size_t)n * 512);
        }
      }
      pos += n;
    }
    return cap;
  };

  // Turn 1: prefill shared prefix up to <｜Assistant｜> cut point (odd position 257 to exercise ratio-2 partial cst)
  const int cut = 257;
  run_steps(0, {128, 128, 1}, 0);

  // Capture BOTH a full persistent_state snapshot (baseline) and a lightweight rollback checkpoint (win + cst only)
  auto full_spans = A::persistent_state(st, cut);
  std::vector<std::vector<char>> full_snap;
  for (const auto& sp : full_spans) {
    full_snap.emplace_back((const char*)sp.buf.cpu(), (const char*)sp.buf.cpu() + sp.bytes);
  }
  ds41::RollbackCheckpoint ckpt;
  ckpt.pos = cut;
  for (int L = 0; L < A::kLayers; L++) {
    const auto* p = (const char*)st.win[L].cpu();
    ckpt.win.insert(ckpt.win.end(), p, p + st.win[L].size);
  }
  for (int i = 0; i < 4; i++) {
    const auto* p = (const char*)st.cst[i].cpu();
    ckpt.cst.insert(ckpt.cst.end(), p, p + st.cst[i].size);
  }
  CHECK(ckpt.win.size() + ckpt.cst.size() == 5271552);

  // Simulate thinking-mode generation after cut point (prefill <think> + decode reasoning/reply tokens)
  run_steps(cut, {3, 1, 1, 1, 1, 32, 1, 1}, 100000);

  // Branch A (zero-copy rollback): restore only win + cst + reset_tail(cut), leaving ckv/ikey in place
  {
    size_t off = 0;
    for (int L = 0; L < A::kLayers; L++) {
      memcpy(st.win[L].cpu(), ckpt.win.data() + off, st.win[L].size);
      off += st.win[L].size;
    }
    off = 0;
    for (int i = 0; i < 4; i++) {
      memcpy(st.cst[i].cpu(), ckpt.cst.data() + off, st.cst[i].size);
      off += st.cst[i].size;
    }
    CHECK(A::reset_tail(st, cut) == 655360);
  }
  // Turn 2 (reasoning stripped, new user message prefill + decode)
  Capture rollback_out = run_steps(cut, {45, 1, 1, 1, 1}, 200000);

  // Branch B (baseline full snapshot/restore): wipe entire cache, restore all spans, reset_tail
  for (int i = 0; i < 4; i++) {
    memset(st.ckv[i].cpu(), 0, st.ckv[i].size);
    memset(st.ikey[i].cpu(), 0, st.ikey[i].size);
  }
  for (size_t i = 0; i < full_spans.size(); i++) {
    memcpy(full_spans[i].buf.cpu(), full_snap[i].data(), full_spans[i].bytes);
  }
  A::reset_tail(st, cut);
  Capture baseline_out = run_steps(cut, {45, 1, 1, 1, 1}, 200000);

  CHECK(rollback_out.outs.size() == baseline_out.outs.size());
  for (size_t i = 0; i < rollback_out.outs.size(); i++) {
    CHECK(rollback_out.outs[i].size() == baseline_out.outs[i].size());
    CHECK(memcmp(rollback_out.outs[i].data(), baseline_out.outs[i].data(),
                 rollback_out.outs[i].size() * sizeof(float)) == 0);
  }
  CHECK(rollback_out.topks == baseline_out.topks);
  printf("  PASS (bit-exact 0-byte diff across %zu layer outputs and %zu top-k lists)\n",
         rollback_out.outs.size(), rollback_out.topks.size());
}

// 4. Optional end-to-end Model test (requires GGUF model on disk; run with --model or MACSEEK_TEST_MODEL=1).
static void test_model_epoch_and_multiturn() {
  printf("[4] ds41::Model epoch invalidation + branch-aliasing + multi-turn bit-exactness\n");
  ds41::Model m;
  const int V = m.config().vocab;

  // Turn 1 prefix up to cut point
  std::vector<int32_t> prefix = {1, 200, 301, 402, 503, 604, 705, 806, 907, 1008};
  std::vector<int32_t> think_turn1 = {1111, 1112, 1113, 1114};
  std::vector<int32_t> turn2 = {2001, 2002, 2003, 2004, 2005};

  m.reset();
  const uint64_t ep0 = m.kv_epoch();
  m.prefill(prefix.data(), (int)prefix.size());
  auto snap = m.snapshot();
  auto ckpt = m.checkpoint();
  CHECK(ckpt->pos == (int)prefix.size());
  CHECK(ckpt->epoch == ep0);
  CHECK(ckpt->bytes() == 5271552 + sizeof(EngramHasher::State));

  // Simulate thinking-mode generation after cut and take a branch-1 checkpoint ckptB
  m.prefill(think_turn1.data(), (int)think_turn1.size());
  int32_t dec_t = m.decode(1115);
  (void)dec_t;
  CHECK(m.pos() == (int)(prefix.size() + think_turn1.size() + 1));
  auto ckptB = m.checkpoint();
  CHECK(ckptB->pos == m.pos());
  CHECK(ckptB->epoch == ep0);

  // Rollback path: increments kv_epoch_, refreshes ckpt->epoch, bit-exact logits & next tokens on turn 2
  CHECK(m.rollback(*ckpt));
  CHECK(m.pos() == (int)prefix.size());
  CHECK(m.kv_epoch() == ep0 + 1);
  CHECK(ckpt->epoch == ep0 + 1);
  std::vector<float> lg_rb_pf(V), lg_rb_dec(V);
  int32_t tok_rb_0 = m.prefill(turn2.data(), (int)turn2.size(), nullptr, lg_rb_pf.data());
  int32_t tok_rb_1 = m.decode(tok_rb_0, lg_rb_dec.data());
  CHECK(m.pos() >= ckptB->pos);

  // Branch-aliasing check: ckptB from discarded branch 1 MUST be rejected without mutating state
  const int pos_before_alias = m.pos();
  CHECK(!m.rollback(*ckptB));
  CHECK(m.pos() == pos_before_alias);

  // Repeated rollback to the same cut point ckpt MUST succeed cleanly
  CHECK(m.rollback(*ckpt));
  CHECK(m.pos() == (int)prefix.size());
  CHECK(m.kv_epoch() == ep0 + 2);
  CHECK(ckpt->epoch == ep0 + 2);

  // Baseline snapshot/restore path: must increment kv_epoch_ and produce bit-exact logits & tokens
  const uint64_t ep_before_restore = m.kv_epoch();
  CHECK(m.restore(*snap));
  CHECK(m.kv_epoch() == ep_before_restore + 1);
  // Stale checkpoint must fail without mutating pos_
  const int pos_before_stale = m.pos();
  CHECK(!m.rollback(*ckpt));
  CHECK(m.pos() == pos_before_stale);

  std::vector<float> lg_base_pf(V), lg_base_dec(V);
  int32_t tok_base_0 = m.prefill(turn2.data(), (int)turn2.size(), nullptr, lg_base_pf.data());
  int32_t tok_base_1 = m.decode(tok_base_0, lg_base_dec.data());

  CHECK(tok_rb_0 == tok_base_0);
  CHECK(tok_rb_1 == tok_base_1);
  CHECK(memcmp(lg_rb_pf.data(), lg_base_pf.data(), (size_t)V * sizeof(float)) == 0);
  CHECK(memcmp(lg_rb_dec.data(), lg_base_dec.data(), (size_t)V * sizeof(float)) == 0);

  // Verify Model::reset() increments kv_epoch_ and rejects older checkpoint without mutating state
  auto ckpt_after_restore = m.checkpoint();
  const uint64_t ep_before_reset = m.kv_epoch();
  m.reset();
  CHECK(m.kv_epoch() == ep_before_reset + 1);
  CHECK(m.pos() == 0);
  CHECK(!m.rollback(*ckpt_after_restore));
  CHECK(m.pos() == 0);

  // Verify Model::load_state() increments kv_epoch_ and rejects older checkpoint without mutating state
  m.prefill(prefix.data(), (int)prefix.size());
  auto ckpt_before_load = m.checkpoint();
  const std::string tmp_state = "/tmp/macseek_test_rollback_state_" + std::to_string(getpid()) + ".bin";
  CHECK(m.save_state(tmp_state));
  const uint64_t ep_before_load = m.kv_epoch();
  CHECK(m.load_state(tmp_state));
  unlink(tmp_state.c_str());
  CHECK(m.kv_epoch() == ep_before_load + 1);
  CHECK(m.pos() == (int)prefix.size());
  CHECK(!m.rollback(*ckpt_before_load));
  CHECK(m.pos() == (int)prefix.size());

  printf("  PASS (Model epoch invalidation + bit-exact multi-turn logits/tokens)\n");
}

int main(int argc, char** argv) {
  bool run_model = env_int("MACSEEK_TEST_MODEL", 0) != 0;
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--model") run_model = true;
  }
  test_reset_and_tail_zeroing();
  test_branch_aliasing_invalidation();
  test_attn_stack_multiturn_bit_exact();
  if (run_model) {
    test_model_epoch_and_multiturn();
  } else {
    printf("[4] ds41::Model end-to-end test skipped (pass --model or MACSEEK_TEST_MODEL=1 to run with GGUF)\n");
  }
  printf("test_rollback_checkpoint OK\n");
  return 0;
}
