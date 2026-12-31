// Unit tests for attn::persistent_state bounds, versioned state file I/O, and MemState snapshot/restore.
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

#include "kernels/attn.hpp"
#include "model/ds41.hpp"

using namespace ms;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::abort();                                                                      \
    }                                                                                    \
  } while (0)

namespace {

struct TempFile {
  std::string path;
  explicit TempFile(std::string p) : path(std::move(p)) {}
  ~TempFile() { if (!path.empty()) unlink(path.c_str()); }
};

std::string make_temp_path(const char* tag) {
  return "/tmp/macseek_test_state_io_" + std::string(tag) + "_" + std::to_string(getpid()) + ".bin";
}

std::vector<uint8_t> read_all(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  CHECK(f.good());
  const std::streampos n = f.tellg();
  CHECK(n >= 0);
  std::vector<uint8_t> buf((size_t)n);
  f.seekg(0, std::ios::beg);
  if (!buf.empty()) {
    f.read((char*)buf.data(), (std::streamsize)buf.size());
    CHECK(f.good());
  }
  return buf;
}

void write_all(const std::string& path, const std::vector<uint8_t>& buf) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  CHECK(f.good());
  if (!buf.empty()) {
    f.write((const char*)buf.data(), (std::streamsize)buf.size());
    CHECK(f.good());
  }
}

void init_small_attn_state(attn::State& st, int max_pos = 256) {
  attn::Options o;
  o.max_pos = max_pos;
  o.max_chunk = 16;
  o.key_chunk = 64;
  o.dec_cand_cap = 256;
  o.pf_mpp = false;
  o.pf_score_reg = false;
  o.pf_fold_softmax = false;
  attn::init(st, o);
}

void fill_pattern(attn::State& st, int pos, uint8_t seed) {
  attn::reset(st);
  auto spans = attn::persistent_state(st, pos);
  CHECK(!spans.empty());
  for (size_t i = 0; i < spans.size(); i++) {
    auto* p = (uint8_t*)spans[i].buf.cpu();
    for (size_t j = 0; j < spans[i].bytes; j++) {
      p[j] = (uint8_t)((seed + i * 31 + j * 131) & 0xff);
    }
  }
}

bool check_pattern(const attn::State& st, int pos, uint8_t seed) {
  auto spans = attn::persistent_state(st, pos);
  if (spans.empty()) return false;
  for (size_t i = 0; i < spans.size(); i++) {
    const auto* p = (const uint8_t*)spans[i].buf.cpu();
    for (size_t j = 0; j < spans[i].bytes; j++) {
      if (p[j] != (uint8_t)((seed + i * 31 + j * 131) & 0xff)) return false;
    }
    // Tail bytes beyond active span length must be zeroed by attn::reset.
    for (size_t j = spans[i].bytes; j < spans[i].buf.size; j++) {
      if (p[j] != 0) return false;
    }
  }
  return true;
}

bool is_all_zero(const attn::State& st) {
  for (int L = 0; L < attn::kLayers; L++) {
    const auto* p = (const uint8_t*)st.win[L].cpu();
    for (size_t j = 0; j < st.win[L].size; j++) if (p[j] != 0) return false;
  }
  for (int i = 0; i < 4; i++) {
    for (const Buffer* b : {&st.ckv[i], &st.ikey[i], &st.cst[i]}) {
      const auto* p = (const uint8_t*)b->cpu();
      for (size_t j = 0; j < b->size; j++) if (p[j] != 0) return false;
    }
  }
  return true;
}

void test_persistent_state_bounds(const attn::State& st) {
  printf("persistent_state bounds\n");
  const int max_pos = st.opt.max_pos;

  // pos == 0 is valid empty state
  auto s0 = attn::persistent_state(st, 0);
  CHECK(s0.size() == (size_t)(attn::kLayers + 12));
  for (int i = 0; i < 4; i++) {
    CHECK(s0[attn::kLayers + i * 3 + 0].bytes == 0);
    CHECK(s0[attn::kLayers + i * 3 + 1].bytes == 0);
    CHECK(s0[attn::kLayers + i * 3 + 2].bytes == st.cst[i].size);
  }

  // pos == max_pos is valid
  auto smax = attn::persistent_state(st, max_pos);
  CHECK(smax.size() == (size_t)(attn::kLayers + 12));
  for (const auto& sp : smax) CHECK(sp.bytes <= sp.buf.size);

  // Negative and oversized pos return empty
  CHECK(attn::persistent_state(st, -1).empty());
  CHECK(attn::persistent_state(st, INT_MIN).empty());
  CHECK(attn::persistent_state(st, max_pos + 1).empty());
  CHECK(attn::persistent_state(st, INT_MAX).empty());

  // Undersized ckv / ikey buffer returns empty even if pos <= max_pos
  attn::State shrunk = st;
  shrunk.ckv[0].size = 16;  // far smaller than (max_pos / 2) * kD * 2
  CHECK(attn::persistent_state(shrunk, max_pos).empty());
  shrunk = st;
  shrunk.ikey[3].size = 16;
  CHECK(attn::persistent_state(shrunk, max_pos).empty());
}

void test_padding_free_output(attn::State& st) {
  printf("padding-free EngramHasher::State serialization\n");
  const ds41::Config cfg;
  const int pos = 19;
  fill_pattern(st, pos, 0x33);

  EngramHasher::State hs_a{}, hs_b{};
  memset((void*)&hs_a, 0xAA, sizeof(hs_a));
  memset((void*)&hs_b, 0x55, sizeof(hs_b));
  hs_a.hist[0] = 101; hs_a.hist[1] = 202; hs_a.hist[2] = -2; hs_a.pos = pos;
  hs_b.hist[0] = 101; hs_b.hist[1] = 202; hs_b.hist[2] = -2; hs_b.pos = pos;

  uint8_t packed_a[ds41::kHasherStateBytes] = {};
  uint8_t packed_b[ds41::kHasherStateBytes] = {};
  ds41::pack_hasher_state(hs_a, packed_a);
  ds41::pack_hasher_state(hs_b, packed_b);
  CHECK(memcmp(packed_a, packed_b, ds41::kHasherStateBytes) == 0);

  EngramHasher::State unpacked = ds41::unpack_hasher_state(packed_a);
  CHECK(unpacked.hist[0] == 101 && unpacked.hist[1] == 202 && unpacked.hist[2] == -2 && unpacked.pos == pos);

  TempFile fa(make_temp_path("pad_a")), fb(make_temp_path("pad_b"));
  CHECK(ds41::save_state_file(fa.path, cfg, st, hs_a, pos));
  CHECK(ds41::save_state_file(fb.path, cfg, st, hs_b, pos));
  CHECK(read_all(fa.path) == read_all(fb.path));

  auto snap_a = ds41::snapshot_state(st, hs_a, pos);
  auto snap_b = ds41::snapshot_state(st, hs_b, pos);
  CHECK(snap_a && snap_b);
  CHECK(snap_a->hasher.size() == ds41::kHasherStateBytes);
  CHECK(snap_a->hasher == snap_b->hasher);
}

void test_file_roundtrip(attn::State& st) {
  printf("file round-trip (pos=0 and pos=37)\n");
  const ds41::Config cfg;

  for (int pos : {0, 37}) {
    fill_pattern(st, pos, (uint8_t)(0x11 + pos));
    EngramHasher::State hs{};
    hs.hist[0] = pos ? 42 : EngramHasher::kNone;
    hs.hist[1] = pos ? 77 : EngramHasher::kNone;
    hs.hist[2] = EngramHasher::kDead;
    hs.pos = pos;

    TempFile f(make_temp_path(pos == 0 ? "rt0" : "rt37"));
    CHECK(ds41::save_state_file(f.path, cfg, st, hs, pos));

    // Overwrite live state with different sentinel values
    fill_pattern(st, 64, 0x99);
    EngramHasher::State loaded_hs{};
    loaded_hs.hist[0] = 999; loaded_hs.pos = 64;
    int loaded_pos = 64;
    bool mutated = false, mid_err = false;
    CHECK(ds41::load_state_file(
        f.path, cfg, st, loaded_hs, loaded_pos,
        [&]() { mutated = true; },
        [&]() { mid_err = true; }));
    CHECK(mutated && !mid_err);
    CHECK(loaded_pos == pos);
    CHECK(loaded_hs.hist[0] == hs.hist[0] && loaded_hs.hist[1] == hs.hist[1] &&
          loaded_hs.hist[2] == hs.hist[2] && loaded_hs.pos == hs.pos);
    CHECK(check_pattern(st, pos, (uint8_t)(0x11 + pos)));
  }
}

void test_file_validation_and_rollback(attn::State& st) {
  printf("file validation and mid-load rollback\n");
  const ds41::Config cfg;
  const int saved_pos = 25;
  fill_pattern(st, saved_pos, 0x2A);
  EngramHasher::State saved_hs{};
  saved_hs.hist[0] = 10; saved_hs.hist[1] = 20; saved_hs.hist[2] = 30; saved_hs.pos = saved_pos;

  TempFile good_file(make_temp_path("good"));
  CHECK(ds41::save_state_file(good_file.path, cfg, st, saved_hs, saved_pos));
  const std::vector<uint8_t> good_bytes = read_all(good_file.path);

  // Set up sentinel live state to verify pre-validation failures do NOT mutate live state
  const int live_pos = 12;
  const uint8_t live_seed = 0x7E;
  EngramHasher::State live_hs{};
  live_hs.hist[0] = 555; live_hs.hist[1] = 666; live_hs.hist[2] = 777; live_hs.pos = live_pos;

  auto reset_sentinel = [&]() { fill_pattern(st, live_pos, live_seed); };
  auto expect_pre_reject = [&](const std::vector<uint8_t>& bytes, const ds41::Config& use_cfg) {
    TempFile tf(make_temp_path("bad_pre"));
    write_all(tf.path, bytes);
    reset_sentinel();
    EngramHasher::State hs = live_hs;
    int pos = live_pos;
    bool mutated = false, mid_err = false;
    CHECK(!ds41::load_state_file(
        tf.path, use_cfg, st, hs, pos,
        [&]() { mutated = true; },
        [&]() { mid_err = true; }));
    CHECK(!mutated && !mid_err);
    CHECK(pos == live_pos && hs.hist[0] == 555 && hs.pos == live_pos);
    CHECK(check_pattern(st, live_pos, live_seed));
  };

  // Non-existent file
  {
    reset_sentinel();
    EngramHasher::State hs = live_hs;
    int pos = live_pos;
    bool mutated = false;
    CHECK(!ds41::load_state_file("/tmp/macseek_nonexistent_state_file_xyz.bin", cfg, st, hs, pos,
                                 [&]() { mutated = true; }));
    CHECK(!mutated && pos == live_pos && check_pattern(st, live_pos, live_seed));
  }

  // Empty & partial header
  expect_pre_reject({}, cfg);
  expect_pre_reject(std::vector<uint8_t>(good_bytes.begin(), good_bytes.begin() + 16), cfg);

  // Bad magic
  {
    auto b = good_bytes;
    b[0] ^= 0x01;
    expect_pre_reject(b, cfg);
  }

  // Verify saved file writes current v3 format header
  {
    uint64_t saved_ver = 0;
    memcpy(&saved_ver, good_bytes.data() + 8, 8);
    CHECK(saved_ver == ds41::kStateVersion);
  }

  // Bad version (v0, v1, and v4)
  for (uint64_t bad_ver : {0ull, 1ull, 4ull}) {
    auto b = good_bytes;
    memcpy(b.data() + 8, &bad_ver, 8);
    expect_pre_reject(b, cfg);
  }

  // Legacy v1 file layout ({kMagic, pos, spans.size()} + 24-byte raw EngramHasher::State + spans)
  {
    std::vector<uint8_t> v1;
    auto push_raw = [&](const void* p, size_t n) {
      const auto* c = (const uint8_t*)p;
      v1.insert(v1.end(), c, c + n);
    };
    auto spans = attn::persistent_state(st, saved_pos);
    uint64_t v1_hdr[3] = {ds41::kStateMagic, (uint64_t)saved_pos, (uint64_t)spans.size()};
    push_raw(v1_hdr, sizeof(v1_hdr));
    push_raw(&saved_hs, sizeof(saved_hs));
    for (const auto& sp : spans) {
      uint64_t len = sp.bytes;
      push_raw(&len, 8);
      v1.resize(v1.size() + sp.bytes, 0);
    }
    expect_pre_reject(v1, cfg);
  }

  // Bad config fingerprint (bit flip in header and mismatched Config)
  {
    auto b = good_bytes;
    b[16] ^= 0x80;
    expect_pre_reject(b, cfg);
  }
  {
    ds41::Config other_cfg = cfg;
    other_cfg.dim = 4096;
    CHECK(ds41::state_config_fingerprint(other_cfg) != ds41::state_config_fingerprint(cfg));
    expect_pre_reject(good_bytes, other_cfg);
  }

  // Negative pos (-1), oversized pos (max_pos + 1), and 32-bit wraparound pos (1ULL << 32)
  for (uint64_t bad_pos : {(uint64_t)-1, (uint64_t)(st.opt.max_pos + 1), (uint64_t)(1ull << 32)}) {
    auto b = good_bytes;
    memcpy(b.data() + 24, &bad_pos, 8);
    expect_pre_reject(b, cfg);
  }

  // Bad span count
  for (uint64_t bad_cnt : {(uint64_t)0, (uint64_t)51, (uint64_t)53, std::numeric_limits<uint64_t>::max()}) {
    auto b = good_bytes;
    memcpy(b.data() + 32, &bad_cnt, 8);
    expect_pre_reject(b, cfg);
  }

  // Truncated file (1 byte missing, and mid-span truncation)
  expect_pre_reject(std::vector<uint8_t>(good_bytes.begin(), good_bytes.end() - 1), cfg);
  expect_pre_reject(std::vector<uint8_t>(good_bytes.begin(), good_bytes.begin() + 100), cfg);

  // Trailing bytes
  {
    auto b = good_bytes;
    b.push_back(0x00);
    expect_pre_reject(b, cfg);
  }

  // Mismatched hs.pos (header pos = 25, hasher pos = 26 or -1)
  for (int64_t bad_hs_pos : {(int64_t)(saved_pos + 1), (int64_t)-1}) {
    auto b = good_bytes;
    memcpy(b.data() + 40 + 12, &bad_hs_pos, 8);  // offset 40 = header, +12 = hs.pos
    expect_pre_reject(b, cfg);
  }

  // Mid-load errors: must return false and cleanly reset state (no half-loaded corruption)
  auto expect_mid_load_reset = [&](const std::vector<uint8_t>& bytes) {
    TempFile tf(make_temp_path("bad_mid"));
    write_all(tf.path, bytes);
    reset_sentinel();
    EngramHasher::State hs = live_hs;
    int pos = live_pos;
    bool mutated = false;
    // Test default reset path (no on_mid_load_error callback)
    CHECK(!ds41::load_state_file(tf.path, cfg, st, hs, pos, [&]() { mutated = true; }));
    CHECK(mutated);
    CHECK(pos == 0 && hs.pos == 0 && hs.hist[0] == EngramHasher::kNone);
    CHECK(is_all_zero(st));

    // Test callback reset path
    reset_sentinel();
    hs = live_hs;
    pos = live_pos;
    bool mid_cb = false;
    CHECK(!ds41::load_state_file(tf.path, cfg, st, hs, pos, {}, [&]() { mid_cb = true; attn::reset(st); }));
    CHECK(mid_cb && is_all_zero(st));
  };

  // Corrupted span length preserving total file size
  {
    auto b = good_bytes;
    uint64_t len0 = 0;
    memcpy(&len0, b.data() + 60, 8);  // 40 header + 20 hasher
    len0 += 8;
    memcpy(b.data() + 60, &len0, 8);
    expect_mid_load_reset(b);
  }

  // Flipped bit in span data across all four 8-byte lanes (bad checksum)
  for (size_t lane_off : {0ull, 8ull, 16ull, 24ull, 31ull}) {
    auto b = good_bytes;
    b[68 + lane_off] ^= 0x01;  // span 0 data
    expect_mid_load_reset(b);
  }

  // Flipped bit in hs.hist[0] and hs.hist[2] (hs.pos still matches, caught by payload checksum)
  for (size_t hs_off : {0ull, 11ull}) {
    auto b = good_bytes;
    b[40 + hs_off] ^= 0x01;
    expect_mid_load_reset(b);
  }

  // Flipped bit in trailing checksum footer (first and last byte)
  {
    auto b = good_bytes;
    b[b.size() - 8] ^= 0x01;
    expect_mid_load_reset(b);
  }
  {
    auto b = good_bytes;
    b.back() ^= 0x01;
    expect_mid_load_reset(b);
  }

  // Downgrading v3 header version to v2 without recomputing Fnv1a64 checksum must fail mid-load
  {
    auto b = good_bytes;
    const uint64_t v2_ver = ds41::kStateVersionV2;
    memcpy(b.data() + 8, &v2_ver, 8);
    expect_mid_load_reset(b);
  }
}

void test_v2_compatibility(attn::State& st) {
  printf("v2 backward compatibility (Fnv1a64 load and corruption rollback)\n");
  const ds41::Config cfg;
  const int saved_pos = 29;
  fill_pattern(st, saved_pos, 0x3C);
  EngramHasher::State saved_hs{};
  saved_hs.hist[0] = 1001; saved_hs.hist[1] = 2002; saved_hs.hist[2] = 3003; saved_hs.pos = saved_pos;

  // Build a valid v2 file manually using Fnv1a64
  auto fnv1a_update = [](uint64_t& h, const void* data, size_t n) {
    const auto* p = (const uint8_t*)data;
    for (size_t i = 0; i < n; i++) {
      h ^= p[i];
      h *= 1099511628211ull;
    }
  };

  std::vector<uint8_t> v2_bytes;
  auto push_raw = [&](const void* p, size_t n) {
    const auto* c = (const uint8_t*)p;
    v2_bytes.insert(v2_bytes.end(), c, c + n);
  };

  auto spans = attn::persistent_state(st, saved_pos);
  CHECK(!spans.empty());
  const uint64_t hdr[5] = {
      ds41::kStateMagic,
      ds41::kStateVersionV2,
      ds41::state_config_fingerprint(cfg),
      (uint64_t)saved_pos,
      (uint64_t)spans.size(),
  };
  push_raw(hdr, sizeof(hdr));

  uint8_t hs_buf[ds41::kHasherStateBytes] = {};
  ds41::pack_hasher_state(saved_hs, hs_buf);
  push_raw(hs_buf, sizeof(hs_buf));

  uint64_t cksum = 14695981039346656037ull;
  fnv1a_update(cksum, hs_buf, sizeof(hs_buf));
  for (const auto& sp : spans) {
    const uint64_t len = (uint64_t)sp.bytes;
    push_raw(&len, sizeof(len));
    fnv1a_update(cksum, &len, sizeof(len));
    if (sp.bytes > 0) {
      push_raw(sp.buf.cpu(), sp.bytes);
      fnv1a_update(cksum, sp.buf.cpu(), sp.bytes);
    }
  }
  push_raw(&cksum, sizeof(cksum));

  // Valid v2 file must load cleanly
  {
    TempFile tf(make_temp_path("v2_good"));
    write_all(tf.path, v2_bytes);
    fill_pattern(st, 64, 0x88);
    EngramHasher::State loaded_hs{};
    loaded_hs.hist[0] = 999; loaded_hs.pos = 64;
    int loaded_pos = 64;
    bool mutated = false, mid_err = false;
    CHECK(ds41::load_state_file(
        tf.path, cfg, st, loaded_hs, loaded_pos,
        [&]() { mutated = true; },
        [&]() { mid_err = true; }));
    CHECK(mutated && !mid_err);
    CHECK(loaded_pos == saved_pos);
    CHECK(loaded_hs.hist[0] == 1001 && loaded_hs.hist[1] == 2002 &&
          loaded_hs.hist[2] == 3003 && loaded_hs.pos == saved_pos);
    CHECK(check_pattern(st, saved_pos, 0x3C));
  }

  // Bit flips in v2 hs_buf, span data, and trailing checksum must trigger rollback
  for (size_t flip_off : {(size_t)40, (size_t)68, v2_bytes.size() - 1}) {
    auto bad = v2_bytes;
    bad[flip_off] ^= 0x01;
    TempFile tf(make_temp_path("v2_bad"));
    write_all(tf.path, bad);
    fill_pattern(st, 12, 0x7E);
    EngramHasher::State hs{};
    hs.hist[0] = 555; hs.pos = 12;
    int pos = 12;
    bool mutated = false;
    CHECK(!ds41::load_state_file(tf.path, cfg, st, hs, pos, [&]() { mutated = true; }));
    CHECK(mutated);
    CHECK(pos == 0 && hs.pos == 0 && hs.hist[0] == EngramHasher::kNone);
    CHECK(is_all_zero(st));
  }
}

void test_v3_non_32_aligned_spans(const attn::State& base_st) {
  printf("v3 non-32-byte-aligned spans round-trip and tail corruption\n");
  const ds41::Config cfg;
  attn::State st = base_st;
  // Shrink several window/cst spans to non-32-byte-aligned sizes covering 32B + 8B + 1B paths
  st.win[0].size = 37;  // 32 + 5
  st.win[1].size = 15;  // 8 + 7
  st.win[2].size = 7;   // 7 tail bytes only
  st.win[3].size = 1;   // 1 tail byte only
  st.cst[0].size = 25;  // 24 + 1

  const int pos = 17;
  fill_pattern(st, pos, 0x4D);
  EngramHasher::State hs{};
  hs.hist[0] = 7; hs.hist[1] = 8; hs.hist[2] = 9; hs.pos = pos;

  TempFile tf(make_temp_path("v3_unaligned"));
  CHECK(ds41::save_state_file(tf.path, cfg, st, hs, pos));
  const std::vector<uint8_t> good_bytes = read_all(tf.path);

  // Round-trip load succeeds
  fill_pattern(st, 40, 0xAA);
  EngramHasher::State loaded_hs{};
  int loaded_pos = 40;
  CHECK(ds41::load_state_file(tf.path, cfg, st, loaded_hs, loaded_pos));
  CHECK(loaded_pos == pos && loaded_hs.hist[0] == 7 && loaded_hs.hist[1] == 8 &&
        loaded_hs.hist[2] == 9 && loaded_hs.pos == pos);
  CHECK(check_pattern(st, pos, 0x4D));

  // Flip the last (tail) byte of win[0] (37B), win[1] (15B), win[2] (7B), and win[3] (1B)
  const size_t off_win0_last = 40 + ds41::kHasherStateBytes + 8 + 37 - 1;
  const size_t off_win1_last = off_win0_last + 1 + 8 + 15 - 1;
  const size_t off_win2_last = off_win1_last + 1 + 8 + 7 - 1;
  const size_t off_win3_last = off_win2_last + 1 + 8 + 1 - 1;
  for (size_t off : {off_win0_last, off_win1_last, off_win2_last, off_win3_last}) {
    auto bad = good_bytes;
    bad[off] ^= 0x80;
    TempFile bf(make_temp_path("v3_unaligned_bad"));
    write_all(bf.path, bad);
    fill_pattern(st, 12, 0x55);
    EngramHasher::State cur_hs{};
    cur_hs.pos = 12;
    int cur_pos = 12;
    bool mid_cb = false;
    CHECK(!ds41::load_state_file(bf.path, cfg, st, cur_hs, cur_pos, {}, [&]() { mid_cb = true; }));
    CHECK(mid_cb);
  }
}

void test_snapshot_restore(attn::State& st) {
  printf("MemState snapshot/restore round-trip and validation\n");

  for (int pos : {0, 42}) {
    fill_pattern(st, pos, (uint8_t)(0x40 + pos));
    EngramHasher::State hs{};
    hs.hist[0] = 11; hs.hist[1] = 22; hs.hist[2] = 33; hs.pos = pos;

    auto snap = ds41::snapshot_state(st, hs, pos);
    CHECK(snap != nullptr);
    CHECK(snap->pos == pos);
    CHECK(snap->hasher.size() == ds41::kHasherStateBytes);

    fill_pattern(st, 80, 0xEE);
    EngramHasher::State restored_hs{};
    int restored_pos = 80;
    bool mutated = false;
    CHECK(ds41::restore_state(*snap, st, restored_hs, restored_pos, [&]() { mutated = true; }));
    CHECK(mutated && restored_pos == pos);
    CHECK(restored_hs.hist[0] == 11 && restored_hs.hist[1] == 22 &&
          restored_hs.hist[2] == 33 && restored_hs.pos == pos);
    CHECK(check_pattern(st, pos, (uint8_t)(0x40 + pos)));
  }

  // Snapshot with invalid pos or mismatched hs.pos returns nullptr
  {
    EngramHasher::State hs{};
    hs.pos = 10;
    CHECK(ds41::snapshot_state(st, hs, -1) == nullptr);
    CHECK(ds41::snapshot_state(st, hs, st.opt.max_pos + 1) == nullptr);
    CHECK(ds41::snapshot_state(st, hs, 11) == nullptr);
  }

  // Build a valid snapshot at pos = 20, then mutate fields and verify restore rejects without mutating live state
  fill_pattern(st, 20, 0x51);
  EngramHasher::State base_hs{};
  base_hs.hist[0] = 1; base_hs.hist[1] = 2; base_hs.hist[2] = 3; base_hs.pos = 20;
  auto valid_snap = ds41::snapshot_state(st, base_hs, 20);
  CHECK(valid_snap != nullptr);

  const int live_pos = 14;
  const uint8_t live_seed = 0x6B;
  EngramHasher::State live_hs{};
  live_hs.hist[0] = 888; live_hs.pos = live_pos;

  auto expect_restore_reject = [&](const ds41::MemState& bad) {
    fill_pattern(st, live_pos, live_seed);
    EngramHasher::State hs = live_hs;
    int pos = live_pos;
    bool mutated = false;
    CHECK(!ds41::restore_state(bad, st, hs, pos, [&]() { mutated = true; }));
    CHECK(!mutated && pos == live_pos && hs.hist[0] == 888 && hs.pos == live_pos);
    CHECK(check_pattern(st, live_pos, live_seed));
  };

  // Negative and oversized st.pos
  { auto s = *valid_snap; s.pos = -1; expect_restore_reject(s); }
  { auto s = *valid_snap; s.pos = st.opt.max_pos + 1; expect_restore_reject(s); }

  // Wrong hasher size (e.g. legacy 24-byte padded struct or truncated 19 bytes)
  { auto s = *valid_snap; s.hasher.resize(24, 0); expect_restore_reject(s); }
  { auto s = *valid_snap; s.hasher.resize(19); expect_restore_reject(s); }

  // Mismatched hs.pos != st.pos
  {
    auto s = *valid_snap;
    EngramHasher::State bad_hs = base_hs;
    bad_hs.pos = 21;
    uint8_t buf[ds41::kHasherStateBytes] = {};
    ds41::pack_hasher_state(bad_hs, buf);
    s.hasher.assign((const char*)buf, (const char*)buf + ds41::kHasherStateBytes);
    expect_restore_reject(s);
  }

  // Wrong span count
  { auto s = *valid_snap; s.spans.pop_back(); expect_restore_reject(s); }
  { auto s = *valid_snap; s.spans.emplace_back(16, 0); expect_restore_reject(s); }

  // Wrong span byte length (window span and ckv span)
  { auto s = *valid_snap; s.spans[0].pop_back(); expect_restore_reject(s); }
  { auto s = *valid_snap; s.spans[attn::kLayers].push_back(0); expect_restore_reject(s); }
}

}  // namespace

int main() {
  attn::State st;
  init_small_attn_state(st, 256);

  test_persistent_state_bounds(st);
  test_padding_free_output(st);
  test_file_roundtrip(st);
  test_file_validation_and_rollback(st);
  test_v2_compatibility(st);
  test_v3_non_32_aligned_spans(st);
  test_snapshot_restore(st);

  printf("ALL STATE IO TESTS PASSED\n");
  return 0;
}
