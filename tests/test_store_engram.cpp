// EngramFetcher tests: synthetic 144 B-row table (all read modes, dedupe, cache, async) + real rows from the GGUF.
#include "store/engram.hpp"
#include "store/io_pool.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static inline uint8_t pat(uint64_t x) { x ^= x >> 7; x *= 0x9E3779B97F4A7C15ULL; return (uint8_t)(x >> 56); }

namespace ms {
struct EngramFetcherTestPeer {
  static constexpr size_t stripe_align() { return alignof(EngramFetcher::Stripe); }
  static constexpr size_t stripe_size() { return sizeof(EngramFetcher::Stripe); }
  static uintptr_t stripes_addr(const EngramFetcher& f) { return reinterpret_cast<uintptr_t>(f.stripes_.get()); }
  static void set_stripe_clock(EngramFetcher& f, size_t stripe, uint32_t v) { f.stripes_[stripe].clock = v; }
  static void put(EngramFetcher& f, uint64_t row, const char* data) { f.cache_put(row, data); }
  static void clear_cache(EngramFetcher& f) {
    for (int i = 0; i < EngramFetcher::kStripes; i++) f.stripes_[i].mu.lock();
    std::fill(f.keys_.begin(), f.keys_.end(), 0);
    for (int i = 0; i < EngramFetcher::kStripes; i++) f.stripes_[i].mu.unlock();
  }
};
}  // namespace ms

struct ScopedEnv {
  std::string name;
  std::optional<std::string> prev;
  ScopedEnv(const char* n, const char* v) : name(n) {
    if (const char* cur = getenv(n)) prev = std::string(cur);
    if (v) setenv(n, v, 1);
    else unsetenv(n);
  }
  ~ScopedEnv() {
    if (prev) setenv(name.c_str(), prev->c_str(), 1);
    else unsetenv(name.c_str());
  }
};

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
#ifdef F_NOCACHE
  fcntl(fd, F_NOCACHE, 1);
#endif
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
    CHECK(s1.rows == rows.size() && s1.unique < rows.size() && s1.cache_hits == 0, "dedupe: rows %llu unique %llu",
          (unsigned long long)s1.rows, (unsigned long long)s1.unique);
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
           ms::engram_mode_name(o.mode), rows.size(), (unsigned long long)s1.unique, (unsigned long long)s1.reads,
           (unsigned long long)(s3.reads - s2.reads), (s3.bytes_read - s2.bytes_read) / 1e6, t.latency_ms());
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
  // exact cache_sets() for 144 B (IQ4_NL) and 272 B (Q8_0) rows, MACSEEK_ENGRAM_CACHE_OPT rollback,
  // 128-byte Stripe alignment, and sub-set budget disabling
  {
    static_assert(ms::EngramFetcherTestPeer::stripe_align() == 128, "Stripe must be 128-byte aligned");
    static_assert(ms::EngramFetcherTestPeer::stripe_size() % 128 == 0, "Stripe size must be a multiple of 128 bytes");

    {
      ScopedEnv g("MACSEEK_ENGRAM_CACHE_OPT", nullptr);
      CHECK(ms::EngramOptions::from_env().cache_opt == true, "MACSEEK_ENGRAM_CACHE_OPT default true");
      ScopedEnv g0("MACSEEK_ENGRAM_CACHE_OPT", "0");
      CHECK(ms::EngramOptions::from_env().cache_opt == false, "MACSEEK_ENGRAM_CACHE_OPT=0 rollback");
      ScopedEnv g1("MACSEEK_ENGRAM_CACHE_OPT", "1");
      CHECK(ms::EngramOptions::from_env().cache_opt == true, "MACSEEK_ENGRAM_CACHE_OPT=1 enabled");
    }

    const uint32_t row_sizes[2] = {144, 272};
    const size_t budgets[2] = {2ull << 20, 4ull << 20};
    for (uint32_t rb : row_sizes) {
      for (size_t budget : budgets) {
        const size_t expect_exact = budget / (8ull * rb);
        size_t expect_pow2 = 1;
        while (expect_pow2 * 2 <= expect_exact) expect_pow2 *= 2;

        ms::EngramOptions o_opt;
        o_opt.threads = 1; o_opt.cache_bytes = budget; o_opt.cache_opt = true;
        ms::EngramFetcher f_opt(fd, BASE, rb, NR, o_opt);
        CHECK(f_opt.cache_sets() == expect_exact, "exact cache_sets rb=%u budget=%zu: got %zu != %zu",
              rb, budget, f_opt.cache_sets(), expect_exact);
        CHECK(f_opt.cache_sets() * 8ull * rb <= budget, "exact allocation within cache_bytes");
        CHECK(f_opt.cache_sets() > expect_pow2, "exact cache_sets exceeds pow2 for rb=%u", rb);
        CHECK((ms::EngramFetcherTestPeer::stripes_addr(f_opt) % 128) == 0, "stripes_ 128-byte aligned");

        ScopedEnv rollback_env("MACSEEK_ENGRAM_CACHE_OPT", "0");
        ms::EngramOptions o_old = ms::EngramOptions::from_env();
        o_old.threads = 1; o_old.cache_bytes = budget;
        CHECK(o_old.cache_opt == false, "rollback option parsed from env");
        ms::EngramFetcher f_old(fd, BASE, rb, NR, o_old);
        CHECK(f_old.cache_sets() == expect_pow2, "rollback cache_sets rb=%u budget=%zu: got %zu != %zu",
              rb, budget, f_old.cache_sets(), expect_pow2);

        // Bit-exact cached row bytes for both 144 B and 272 B rows in both opt and rollback modes
        std::vector<char> in(rb), out(rb, 0);
        for (uint64_t r : {0ull, 1ull, 42ull, 99999ull}) {
          for (uint32_t j = 0; j < rb; j++) in[j] = (char)pat(r * 1000 + j);
          ms::EngramFetcherTestPeer::put(f_opt, r, in.data());
          std::fill(out.begin(), out.end(), 0);
          CHECK(f_opt.cached(r, out.data()) && memcmp(in.data(), out.data(), rb) == 0,
                "opt bit-exact cached row rb=%u row=%llu", rb, (unsigned long long)r);

          ms::EngramFetcherTestPeer::put(f_old, r, in.data());
          std::fill(out.begin(), out.end(), 0);
          CHECK(f_old.cached(r, out.data()) && memcmp(in.data(), out.data(), rb) == 0,
                "rollback bit-exact cached row rb=%u row=%llu", rb, (unsigned long long)r);
        }
      }

      // Edge case: cache_bytes < 8 * row_bytes keeps n_sets_ == 0 and disables caching cleanly
      ms::EngramOptions o_tiny;
      o_tiny.threads = 1; o_tiny.cache_bytes = 8ull * rb - 1; o_tiny.cache_opt = true;
      ms::EngramFetcher f_tiny(fd, BASE, rb, NR, o_tiny);
      CHECK(f_tiny.cache_sets() == 0, "sub-set budget disables cache for rb=%u", rb);
      std::vector<char> row_buf(rb, 0x5A), out_buf(rb, 0);
      ms::EngramFetcherTestPeer::put(f_tiny, 7, row_buf.data());
      CHECK(!f_tiny.cached(7, out_buf.data()), "disabled cache never hits");
      ms::EngramFetcherTestPeer::clear_cache(f_tiny);

      ms::EngramOptions o_one;
      o_one.threads = 1; o_one.cache_bytes = 8ull * rb; o_one.cache_opt = true;
      ms::EngramFetcher f_one(fd, BASE, rb, NR, o_one);
      CHECK(f_one.cache_sets() == 1, "exact 1-set budget yields cache_sets()==1 for rb=%u", rb);
    }
  }
  // LRU eviction across uint32_t per-stripe clock wraparound (UINT32_MAX -> 0)
  for (bool cache_opt : {true, false}) {
    const uint32_t rb = 144;
    ms::EngramOptions o;
    o.threads = 1;
    o.cache_bytes = 8ull * rb;   // n_sets_ == 1 -> all rows map to set 0, stripe 0
    o.cache_opt = cache_opt;
    ms::EngramFetcher f(fd, BASE, rb, NR, o);
    CHECK(f.cache_sets() == 1, "clock-wrap test single set (opt=%d)", (int)cache_opt);
    ms::EngramFetcherTestPeer::set_stripe_clock(f, 0, std::numeric_limits<uint32_t>::max() - 2);

    auto make_row = [&](uint64_t r) {
      std::vector<char> buf(rb);
      for (uint32_t j = 0; j < rb; j++) buf[j] = (char)pat(0xABCD0000ULL + r * 257 + j);
      return buf;
    };
    // Insert 8 rows across UINT32_MAX wrap: ages become MAX-1, MAX, 0, 1, 2, 3, 4, 5
    for (uint64_t r = 0; r < 8; r++) {
      auto buf = make_row(r);
      ms::EngramFetcherTestPeer::put(f, r, buf.data());
    }
    // Touch row 0 -> age becomes 6, leaving row 1 (age UINT32_MAX) as the true LRU entry
    std::vector<char> out(rb, 0);
    auto r0 = make_row(0);
    CHECK(f.cached(0, out.data()) && memcmp(out.data(), r0.data(), rb) == 0,
          "clock-wrap hit row 0 (opt=%d)", (int)cache_opt);
    // Insert row 8 -> now=7; wrap-safe age(row 1)=8 > age(row 2)=7 -> row 1 must be evicted
    auto r8 = make_row(8);
    ms::EngramFetcherTestPeer::put(f, 8, r8.data());

    CHECK(!f.cached(1, out.data()), "clock-wrap evicts true LRU row 1 (opt=%d)", (int)cache_opt);
    for (uint64_t r : {0ull, 2ull, 3ull, 4ull, 5ull, 6ull, 7ull, 8ull}) {
      auto expect = make_row(r);
      std::fill(out.begin(), out.end(), 0);
      CHECK(f.cached(r, out.data()) && memcmp(out.data(), expect.data(), rb) == 0,
            "clock-wrap retains bit-exact row %llu (opt=%d)", (unsigned long long)r, (int)cache_opt);
    }
  }
  // 16-thread concurrent cached() and cache_put() stress test
  {
    const uint32_t rb = 144;
    ms::EngramOptions o;
    o.threads = 4;
    o.cache_bytes = 256ull << 10;   // 227 exact sets (non-power-of-two)
    o.cache_opt = true;
    ms::EngramFetcher f(fd, BASE, rb, NR, o);
    CHECK(f.cache_sets() == (256ull << 10) / (8ull * rb), "stress exact sets");

    constexpr int kThreads = 16;
    constexpr int kIters = 4000;
    constexpr uint64_t kRowSpace = 512;
    std::vector<std::vector<char>> table(kRowSpace, std::vector<char>(rb));
    for (uint64_t r = 0; r < kRowSpace; r++)
      for (uint32_t j = 0; j < rb; j++)
        table[r][j] = (char)pat(0x13579ULL + r * 513 + j);

    std::atomic<int> bad_bytes{0};
    std::atomic<uint64_t> total_hits{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int tid = 0; tid < kThreads; tid++) {
      workers.emplace_back([&, tid]() {
        std::mt19937_64 trng(1000 + (uint64_t)tid * 97);
        std::vector<char> out(rb);
        for (int it = 0; it < kIters; it++) {
          uint64_t r = trng() % kRowSpace;
          if ((it & 3) == 0) {
            ms::EngramFetcherTestPeer::put(f, r, table[r].data());
          } else if (f.cached(r, out.data())) {
            total_hits.fetch_add(1, std::memory_order_relaxed);
            if (memcmp(out.data(), table[r].data(), rb) != 0)
              bad_bytes.fetch_add(1, std::memory_order_relaxed);
          } else {
            ms::EngramFetcherTestPeer::put(f, r, table[r].data());
          }
          if (tid == 0 && it == kIters / 2) ms::EngramFetcherTestPeer::clear_cache(f);
        }
      });
    }
    for (auto& th : workers) th.join();
    CHECK(bad_bytes.load() == 0, "16-thread stress bit-exact hits (bad=%d)", bad_bytes.load());
    CHECK(total_hits.load() > 0, "16-thread stress recorded cache hits (%llu)", (unsigned long long)total_hits.load());
  }
  close(fd);
  unlink(path.c_str());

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
