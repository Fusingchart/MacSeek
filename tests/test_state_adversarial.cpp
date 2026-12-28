// Adversarial state serialization & validation tests (model-free, pure CPU cold-path helpers).
// Verifies round-trip save/load and rejection of truncated, oversized, magic-mismatched,
// position-invalid, count-mismatched, and size-mismatched state payloads without loading model weights.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "model/state_io.hpp"
#include "ref/synth_fixtures.hpp"

using namespace ms;

static int g_pass = 0, g_fail = 0;
#define CHECK(c)                                                                       \
  do {                                                                                 \
    if (c) g_pass++;                                                                   \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); }    \
  } while (0)

static bool load_from_bytes(const std::vector<uint8_t>& bytes, int max_pos,
                            std::vector<uint8_t>& hasher_dst,
                            std::vector<std::vector<uint8_t>>& span_dsts,
                            int& out_pos, std::string* err) {
  std::string raw(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  std::istringstream is(raw, std::ios::binary);
  ds41::StateHeader hdr;
  if (!ds41::read_state_header(is, max_pos, hdr, err)) return false;
  std::vector<ds41::StateSpanMut> muts;
  muts.reserve(span_dsts.size());
  for (auto& s : span_dsts) muts.push_back(ds41::StateSpanMut{s.data(), s.size()});
  if (!ds41::read_state_body(is, hdr.n_spans, hasher_dst.data(), hasher_dst.size(), muts, err)) return false;
  out_pos = (int)hdr.pos;
  return true;
}

static void test_round_trip_file() {
  const int pos = 42;
  const int max_pos = 1024;
  std::vector<uint8_t> hs_in(32);
  for (size_t i = 0; i < hs_in.size(); i++) hs_in[i] = (uint8_t)(i * 7 + 3);
  std::vector<std::vector<uint8_t>> spans_in = {
      std::vector<uint8_t>(64, 0x11),
      std::vector<uint8_t>(128, 0x22),
      std::vector<uint8_t>(16, 0x33),
  };

  std::ostringstream os(std::ios::binary);
  std::vector<ds41::StateSpanView> views;
  for (const auto& s : spans_in) views.push_back(ds41::StateSpanView{s.data(), s.size()});
  std::string err;
  CHECK(ds41::write_state_stream(os, pos, hs_in.data(), hs_in.size(), views, &err));

  std::string serialized = os.str();
  auto tf = synth::ScopedTempFile::create_with_bytes("test_state_rt", serialized.data(), serialized.size());
  CHECK(tf.valid());

  std::ifstream is(tf.path(), std::ios::binary);
  ds41::StateHeader hdr;
  CHECK(ds41::read_state_header(is, max_pos, hdr, &err));
  CHECK(hdr.magic == ds41::kStateMagic && hdr.pos == (uint64_t)pos && hdr.n_spans == 3);

  std::vector<uint8_t> hs_out(32, 0);
  std::vector<std::vector<uint8_t>> spans_out = {
      std::vector<uint8_t>(64, 0),
      std::vector<uint8_t>(128, 0),
      std::vector<uint8_t>(16, 0),
  };
  std::vector<ds41::StateSpanMut> muts;
  for (auto& s : spans_out) muts.push_back(ds41::StateSpanMut{s.data(), s.size()});
  CHECK(ds41::read_state_body(is, hdr.n_spans, hs_out.data(), hs_out.size(), muts, &err));
  CHECK(hs_out == hs_in);
  CHECK(spans_out == spans_in);
}

static void test_corrupted_state_payloads() {
  const int pos = 10;
  const int max_pos = 100;
  const std::vector<uint8_t> hs_src(24, 0xAA);
  const std::vector<std::vector<uint8_t>> spans_src = {
      std::vector<uint8_t>(32, 0xBB),
      std::vector<uint8_t>(48, 0xCC),
  };

  auto run_expect_fail = [&](const synth::SynthStateFaults& faults) {
    auto bytes = synth::build_synth_state(pos, hs_src, spans_src, faults);
    // Pre-fill destinations with sentinel to verify failed loads do not corrupt existing state.
    std::vector<uint8_t> hs_dst(24, 0x5A);
    std::vector<std::vector<uint8_t>> span_dsts = {
        std::vector<uint8_t>(32, 0x5A),
        std::vector<uint8_t>(48, 0x5A),
    };
    int loaded_pos = -1;
    std::string err;
    CHECK(!load_from_bytes(bytes, max_pos, hs_dst, span_dsts, loaded_pos, &err) && !err.empty());
    CHECK(hs_dst == std::vector<uint8_t>(24, 0x5A));
    CHECK(span_dsts[0] == std::vector<uint8_t>(32, 0x5A));
    CHECK(span_dsts[1] == std::vector<uint8_t>(48, 0x5A));
  };

  // 1. Magic mismatch
  { synth::SynthStateFaults f; f.magic_override = 0xDEADBEEFCAFEBABEull; run_expect_fail(f); }
  // 2. Position out of bounds (> max_pos) and negative-as-uint64
  { synth::SynthStateFaults f; f.pos_override = 101; run_expect_fail(f); }
  { synth::SynthStateFaults f; f.pos_override = UINT64_MAX; run_expect_fail(f); }
  // 3. Span count mismatch
  { synth::SynthStateFaults f; f.span_count_override = 1; run_expect_fail(f); }
  { synth::SynthStateFaults f; f.span_count_override = 99; run_expect_fail(f); }
  // 4. Span size mismatch (header claims wrong size for span 1)
  { synth::SynthStateFaults f; f.corrupt_span_index = 1; f.corrupt_span_size_override = 47; run_expect_fail(f); }
  { synth::SynthStateFaults f; f.corrupt_span_index = 0; f.corrupt_span_size_override = 1000000; run_expect_fail(f); }
  // 5. Truncated header, truncated hasher, truncated span length, truncated span payload
  { synth::SynthStateFaults f; f.truncate_bytes = 0; run_expect_fail(f); }
  { synth::SynthStateFaults f; f.truncate_bytes = 16; run_expect_fail(f); }
  { synth::SynthStateFaults f; f.truncate_bytes = 30; run_expect_fail(f); }
  { synth::SynthStateFaults f; f.truncate_bytes = 24 + 24 + 4; run_expect_fail(f); }
  { synth::SynthStateFaults f; f.truncate_bytes = 24 + 24 + 8 + 32 + 8 + 10; run_expect_fail(f); }
  // 6. Oversized file (unexpected trailing bytes)
  { synth::SynthStateFaults f; f.trailing_bytes = 1; run_expect_fail(f); }
  { synth::SynthStateFaults f; f.trailing_bytes = 4096; run_expect_fail(f); }
}

static void test_mem_state_validation() {
  std::string err;
  CHECK(ds41::validate_mem_state(10, 100, 24, 24, {32, 48}, {32, 48}, &err));
  CHECK(!ds41::validate_mem_state(-1, 100, 24, 24, {32, 48}, {32, 48}, &err));
  CHECK(!ds41::validate_mem_state(101, 100, 24, 24, {32, 48}, {32, 48}, &err));
  CHECK(!ds41::validate_mem_state(10, 100, 16, 24, {32, 48}, {32, 48}, &err));
  CHECK(!ds41::validate_mem_state(10, 100, 24, 24, {32}, {32, 48}, &err));
  CHECK(!ds41::validate_mem_state(10, 100, 24, 24, {32, 47}, {32, 48}, &err));
}

int main() {
  test_round_trip_file();
  test_corrupted_state_payloads();
  test_mem_state_validation();
  fprintf(stderr, "test_state_adversarial: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
