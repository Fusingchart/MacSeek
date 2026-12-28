// EngramFetcher tests: synthetic 144 B-row table (all read modes, dedupe, cache, async) + real rows from the GGUF.
#include "store/engram.hpp"
#include "store/experts.hpp"
#include "store/io_pool.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static inline uint8_t pat(uint64_t x) { x ^= x >> 7; x *= 0x9E3779B97F4A7C15ULL; return (uint8_t)(x >> 56); }

int main() {
  const uint32_t RB = 144; const uint64_t NR = 200000, BASE = 192;
  const char* tmp = getenv("TMPDIR");
  std::string path = std::string(tmp ? tmp : "/tmp") + "/ms_test_engram.bin";
  {
    std::vector<uint8_t> b(BASE + NR * RB);
    for (size_t i = 0; i < b.size(); i++) b[i] = pat(i);
    FILE* f = fopen(path.c_str(), "wb"); fwrite(b.data(), 1, b.size(), f); fclose(f);
  }
  int fd = open(path.c_str(), O_RDONLY);
  fcntl(fd, F_NOCACHE, 1);
  auto check_rows = [&](const std::vector<uint64_t>& rows, const std::vector<uint8_t>& out) {
    for (size_t i = 0; i < rows.size(); i++)
      for (uint32_t j = 0; j < RB; j++)
        if (out[i * RB + j] != pat(BASE + rows[i] * RB + j)) { fprintf(stderr, "  row %zu (%llu) byte %u\n", i, (unsigned long long)rows[i], j); return false; }
    return true;
  };
  std::mt19937_64 rng(42);
  for (int mode = 0; mode < 3; mode++) {
    ms::EngramOptions o; o.threads = 8; o.mode = (ms::EngramReadMode)mode; o.cache_bytes = 1 << 20;
    ms::EngramFetcher f(fd, BASE, RB, NR, o);
    // decode-size request with duplicates and neighbours (rows sharing a 4K/16K block), plus the last row (EOF)
    std::vector<uint64_t> rows;
    for (int i = 0; i < 40; i++) rows.push_back(rng() % NR);
    rows.push_back(rows[3]); rows.push_back(rows[3]); rows.push_back(rows[10] + 1 < NR ? rows[10] + 1 : 0);
    rows.push_back(NR - 1); rows.push_back(0); rows.push_back(1); rows.push_back(113); rows.push_back(114);
    std::vector<uint8_t> out(rows.size() * RB);
    f.fetch_sync(rows.data(), rows.size(), out.data());
    CHECK(check_rows(rows, out), "mode %s decode rows", ms::engram_mode_name(o.mode));
    auto s1 = f.stats();
    CHECK(s1.rows == rows.size() && s1.unique < rows.size() && s1.cache_hits == 0, "dedupe: rows %llu unique %llu", s1.rows, s1.unique);
    // same rows again: all from cache, no reads
    std::fill(out.begin(), out.end(), 0);
    f.fetch_sync(rows.data(), rows.size(), out.data());
    auto s2 = f.stats();
    CHECK(check_rows(rows, out) && s2.reads == s1.reads && s2.cache_hits - s1.cache_hits == s1.unique, "cache hits");
    // batch (prompt) request, async
    std::vector<uint64_t> big;
    for (int i = 0; i < 20000; i++) big.push_back(rng() % NR);
    std::vector<uint8_t> bo(big.size() * RB);
    auto t = f.fetch(big.data(), big.size(), bo.data());
    t.wait();
    CHECK(t.ready() && t.latency_ms() >= 0 && check_rows(big, bo), "mode %s batch", ms::engram_mode_name(o.mode));
    auto s3 = f.stats();
    CHECK(s3.errors == 0, "mode %s zero io errors (got %llu)", ms::engram_mode_name(o.mode), (unsigned long long)s3.errors);
    printf("mode %-5s: decode %zu rows -> %llu unique, %llu reads; batch 20000 rows -> %llu reads, %.1f MB read, %.2f ms\n",
           ms::engram_mode_name(o.mode), rows.size(), s1.unique, s1.reads, s3.reads - s2.reads, (s3.bytes_read - s2.bytes_read) / 1e6, t.latency_ms());
  }
  // final-row EOF clamp: aligned 4K/16K reads at file tail must clamp hi to file_size with zero IoPool errors
  {
    const uint64_t fsize = BASE + NR * RB;
    const uint64_t last_off = BASE + (NR - 1) * RB;
    const uint64_t aligns[3] = {1, 4096, 16384};
    for (int mode = 0; mode < 3; mode++) {
      ms::EngramOptions o; o.threads = 2; o.mode = (ms::EngramReadMode)mode; o.cache_bytes = 0;
      ms::EngramFetcher f(fd, BASE, RB, NR, o);
      std::vector<uint64_t> tail_rows = {NR - 1};
      std::vector<uint8_t> out(RB, 0);
      f.fetch_sync(tail_rows.data(), tail_rows.size(), out.data());
      CHECK(check_rows(tail_rows, out), "eof clamp mode %s data", ms::engram_mode_name(o.mode));
      auto s = f.stats();
      const uint64_t lo = last_off / aligns[mode] * aligns[mode];
      const uint64_t expect_len = fsize - lo;
      CHECK(s.errors == 0, "eof clamp mode %s errors %llu", ms::engram_mode_name(o.mode), (unsigned long long)s.errors);
      CHECK(s.bytes_read == expect_len, "eof clamp mode %s bytes_read %llu != %llu",
            ms::engram_mode_name(o.mode), (unsigned long long)s.bytes_read, (unsigned long long)expect_len);
      if (aligns[mode] > 1) CHECK(expect_len < aligns[mode], "eof clamp mode %s actually clamped", ms::engram_mode_name(o.mode));

      // Merged last two rows at EOF also clamp cleanly with zero errors
      f.reset_stats();
      std::vector<uint64_t> pair_rows = {NR - 2, NR - 1};
      std::vector<uint8_t> pair_out(2 * RB, 0);
      f.fetch_sync(pair_rows.data(), pair_rows.size(), pair_out.data());
      CHECK(check_rows(pair_rows, pair_out), "eof clamp pair mode %s data", ms::engram_mode_name(o.mode));
      auto sp = f.stats();
      CHECK(sp.errors == 0, "eof clamp pair mode %s errors %llu", ms::engram_mode_name(o.mode), (unsigned long long)sp.errors);
    }
  }
  // no cache
  {
    ms::EngramOptions o; o.threads = 4; o.cache_bytes = 0;
    ms::EngramFetcher f(fd, BASE, RB, NR, o);
    std::vector<uint64_t> rows = {5, 5, 7};
    std::vector<uint8_t> out(3 * RB);
    f.fetch_sync(rows.data(), 3, out.data());
    f.fetch_sync(rows.data(), 3, out.data());
    CHECK(check_rows(rows, out) && f.stats().cache_hits == 0 && f.stats().reads == 4, "no-cache");
  }
  // zero row_bytes must throw std::runtime_error instead of dividing by zero
  {
    ms::EngramOptions o; o.threads = 1; o.cache_bytes = 1 << 20;
    bool threw = false;
    try {
      ms::EngramFetcher f(fd, BASE, 0, NR, o);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw, "zero row_bytes throws");
  }
  close(fd);
  unlink(path.c_str());

  // ExpertLayout::from_gguf must reject zero n_experts or negative n_layers
  {
    auto make_layout_gguf = [&](const std::string& p, int64_t n_layers, int64_t n_experts) {
      std::vector<uint8_t> b;
      auto put = [&](const void* ptr, size_t n) { const auto* s = (const uint8_t*)ptr; b.insert(b.end(), s, s + n); };
      auto put_u32 = [&](uint32_t v) { put(&v, 4); };
      auto put_u64 = [&](uint64_t v) { put(&v, 8); };
      auto put_i64 = [&](int64_t v) { put(&v, 8); };
      auto put_str = [&](const std::string& s) { put_u64(s.size()); put(s.data(), s.size()); };
      put("GGUF", 4); put_u32(3); put_u64(0); put_u64(2);
      put_str("deepseek41.block_count"); put_u32((uint32_t)ms::KvType::I64); put_i64(n_layers);
      put_str("deepseek41.expert_count"); put_u32((uint32_t)ms::KvType::I64); put_i64(n_experts);
      std::ofstream out(p, std::ios::binary | std::ios::trunc);
      out.write((const char*)b.data(), (std::streamsize)b.size());
      return out.good();
    };
    std::string gp = std::string(tmp ? tmp : "/tmp") + "/ms_test_bad_experts_" + std::to_string((long long)getpid()) + ".gguf";
    for (auto [nl, ne] : std::vector<std::pair<int64_t, int64_t>>{{1, 0}, {-1, 8}, {1, -4}}) {
      CHECK(make_layout_gguf(gp, nl, ne), "write bad expert layout gguf");
      ms::Gguf g(std::vector<std::string>{gp});
      bool threw = false;
      try {
        (void)ms::ExpertLayout::from_gguf(g);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw, "ExpertLayout::from_gguf rejects n_layers=%lld n_experts=%lld", (long long)nl, (long long)ne);
      unlink(gp.c_str());
    }
  }

  // IoPool::run must flag short reads near EOF in r->errors without corrupting bytes_ or skipping callbacks
  {
    std::string sp = std::string(tmp ? tmp : "/tmp") + "/ms_test_short_read_" + std::to_string((long long)getpid()) + ".bin";
    std::vector<uint8_t> data(100);
    for (size_t i = 0; i < data.size(); i++) data[i] = (uint8_t)(i * 3 + 1);
    {
      FILE* f = fopen(sp.c_str(), "wb");
      fwrite(data.data(), 1, data.size(), f);
      fclose(f);
    }
    int sfd = open(sp.c_str(), O_RDONLY);
    ms::IoPool pool(2, 4096);
    std::vector<uint8_t> dst(256, 0xAA);
    auto req = std::make_shared<ms::IoRequest>();
    req->chunks.push_back({sfd, 60, 256, (char*)dst.data(), 0});
    std::mutex mu; std::condition_variable cv; bool done = false; long long chunk_got = -1;
    req->on_chunk = [&](ms::IoRequest&, size_t, const char*, long long got) { chunk_got = got; };
    req->on_done = [&](ms::IoRequest&) { std::lock_guard<std::mutex> lk(mu); done = true; cv.notify_all(); };
    pool.submit(req);
    { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return done; }); }
    CHECK(chunk_got == 40, "short read on_chunk got %lld", chunk_got);
    CHECK(req->errors.load() == 1, "short read errors %d", req->errors.load());
    CHECK(req->bytes.load() == 40 && pool.bytes() == 40, "short read bytes %llu / %llu",
          (unsigned long long)req->bytes.load(), (unsigned long long)pool.bytes());
    CHECK(memcmp(dst.data(), data.data() + 60, 40) == 0, "short read prefix bytes intact");
    close(sfd);
    unlink(sp.c_str());
  }

  // real table: a few rows vs plain pread
  std::string mp = ms::Gguf::default_model_path();
  if (ms::Gguf::exists(mp)) {
    ms::Gguf g(mp);
    const ms::TensorInfo& t = g.at("per_layer_token_embd.weight");
    const uint32_t rrb = (uint32_t)t.row_bytes();
    for (int mode = 0; mode < 3; mode++) {
      ms::EngramOptions o; o.threads = 16; o.mode = (ms::EngramReadMode)mode; o.cache_bytes = 1 << 20;
      ms::EngramFetcher f(g, o);
      CHECK(f.row_bytes() == rrb && f.n_rows() == 768022850ull, "real geometry");
      std::vector<uint64_t> rows = {0, 1, 768022849ull, 16000057ull, 123456789ull};
      for (int i = 0; i < 43; i++) rows.push_back(rng() % f.n_rows());
      std::vector<uint8_t> out(rows.size() * rrb), ref(rrb);
      f.fetch_sync(rows.data(), rows.size(), out.data());
      bool ok = true;
      for (size_t i = 0; i < rows.size(); i++) {
        ms::pread_full(g.fd(t.split), ref.data(), rrb, t.offset + rows[i] * rrb);
        ok &= memcmp(ref.data(), &out[i * rrb], rrb) == 0;
      }
      CHECK(ok, "real rows mode %s", ms::engram_mode_name(o.mode));
    }
  } else {
    printf("real-model part skipped\n");
  }
  printf("test_store_engram: %s\n", fails ? "FAILED" : "OK");
  return fails ? 1 : 0;
}
