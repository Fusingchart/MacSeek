// CPU-only unit test for independent EngramFetcher::Ticket (tk0 and tk1) completion ordering on a synthetic table.
// Verifies that two concurrent tickets writing to disjoint slices of a shared row buffer (mirroring P.erow_b[b])
// can be waited independently in either order (tk0 then tk1, or tk1 then tk0) with bit-exact results across all
// EngramReadModes, with and without row cache, and across repeated buffer reuse.
#include "store/engram.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static inline uint8_t pat(uint64_t x) {
  x ^= x >> 7;
  x *= 0x9E3779B97F4A7C15ULL;
  return (uint8_t)(x >> 56);
}

int main() {
  const uint32_t RB = 144;
  const uint64_t NR = 32768;
  const uint64_t BASE = 192;
  const char* tmp = getenv("TMPDIR");
  std::string path = std::string(tmp ? tmp : "/tmp") + "/ms_test_engram_tickets_" + std::to_string((long)getpid()) + ".bin";
  {
    std::vector<uint8_t> b(BASE + NR * RB);
    for (size_t i = 0; i < b.size(); i++) b[i] = pat(i);
    FILE* f = fopen(path.c_str(), "wb");
    CHECK(f != nullptr, "create synthetic table %s", path.c_str());
    if (!f) return 1;
    CHECK(fwrite(b.data(), 1, b.size(), f) == b.size(), "write synthetic table");
    fclose(f);
  }
  int fd = open(path.c_str(), O_RDONLY);
  CHECK(fd >= 0, "open synthetic table");
  if (fd < 0) { unlink(path.c_str()); return 1; }
#ifdef F_NOCACHE
  fcntl(fd, F_NOCACHE, 1);
#endif

  auto check_slice = [&](const std::vector<uint64_t>& rows, const uint8_t* out) {
    for (size_t i = 0; i < rows.size(); i++)
      for (uint32_t j = 0; j < RB; j++)
        if (out[i * RB + j] != pat(BASE + rows[i] * RB + j)) return false;
    return true;
  };

  std::mt19937_64 rng(2026);
  const size_t cache_sizes[2] = {0, 1ull << 20};
  for (int mode = 0; mode < 3; mode++) {
    for (size_t cache_bytes : cache_sizes) {
      ms::EngramOptions o;
      o.threads = 8;
      o.mode = (ms::EngramReadMode)mode;
      o.cache_bytes = cache_bytes;
      ms::EngramFetcher f(fd, BASE, RB, NR, o);

      // Exercise both wait orders (tk0->tk1 and tk1->tk0) across several chunk sizes (decode n=1, verify n=8, prefill n=64)
      const int ns[3] = {1, 8, 64};
      for (int iter = 0; iter < 6; iter++) {
        const int n = ns[iter % 3];
        const size_t half = (size_t)n * 24;
        std::vector<uint64_t> r0(half), r1(half);
        for (size_t i = 0; i < half; i++) {
          // Include overlapping row IDs between tk0 and tk1 as well as boundary rows (0, NR-1)
          r0[i] = (i == 0) ? 0 : (i == half - 1 ? NR - 1 : (rng() % (NR / 2)));
          r1[i] = (i % 5 == 0) ? r0[i] : ((NR / 2) + (rng() % (NR / 2)));
        }
        std::vector<uint8_t> shared_buf(2 * half * RB, 0xA5);
        uint8_t* dst0 = shared_buf.data();
        uint8_t* dst1 = shared_buf.data() + half * RB;

        ms::EngramFetcher::Ticket tk0 = f.fetch(r0.data(), r0.size(), dst0);
        ms::EngramFetcher::Ticket tk1 = f.fetch(r1.data(), r1.size(), dst1);

        const bool reverse_wait = (iter % 2) == 1;
        if (reverse_wait) {
          tk1.wait();
          CHECK(tk1.ready() && tk1.latency_ms() >= 0.0, "mode %s cache %zu iter %d tk1 ready", ms::engram_mode_name(o.mode), cache_bytes, iter);
          CHECK(check_slice(r1, dst1), "mode %s cache %zu iter %d tk1 data before tk0.wait", ms::engram_mode_name(o.mode), cache_bytes, iter);
          tk0.wait();
          CHECK(tk0.ready() && tk0.latency_ms() >= 0.0, "mode %s cache %zu iter %d tk0 ready", ms::engram_mode_name(o.mode), cache_bytes, iter);
          CHECK(check_slice(r0, dst0), "mode %s cache %zu iter %d tk0 data", ms::engram_mode_name(o.mode), cache_bytes, iter);
        } else {
          tk0.wait();
          CHECK(tk0.ready() && tk0.latency_ms() >= 0.0, "mode %s cache %zu iter %d tk0 ready", ms::engram_mode_name(o.mode), cache_bytes, iter);
          CHECK(check_slice(r0, dst0), "mode %s cache %zu iter %d tk0 data before tk1.wait", ms::engram_mode_name(o.mode), cache_bytes, iter);
          tk1.wait();
          CHECK(tk1.ready() && tk1.latency_ms() >= 0.0, "mode %s cache %zu iter %d tk1 ready", ms::engram_mode_name(o.mode), cache_bytes, iter);
          CHECK(check_slice(r1, dst1), "mode %s cache %zu iter %d tk1 data", ms::engram_mode_name(o.mode), cache_bytes, iter);
        }
        // Calling wait() a second time on already-completed tickets must be a safe no-op
        tk0.wait();
        tk1.wait();
        CHECK(check_slice(r0, dst0) && check_slice(r1, dst1), "mode %s cache %zu iter %d post-rewait", ms::engram_mode_name(o.mode), cache_bytes, iter);
      }
    }
  }

  close(fd);
  unlink(path.c_str());
  printf("test_store_engram_tickets: %s\n", fails ? "FAILED" : "OK");
  return fails ? 1 : 0;
}
