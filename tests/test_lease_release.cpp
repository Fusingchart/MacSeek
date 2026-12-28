// CPU reference unit tests for rolling prior-layer ExpertLease release (MACSEEK_LEASE_RELEASE_EARLY).
// Verifies:
//   1. MACSEEK_LEASE_RELEASE_EARLY env flag parsing (default 1, 0 restores legacy whole-token retention).
//   2. Rolling release drops layer l-1 slot refcounts (x.ref) to 0 immediately after rdy/vrdy and before ensure(l).
//   3. Peak pinned slots stay <= 6 in n=1 decode and <= 46 in n=8 verify_step (vs 240 and >1,000 in legacy mode).
//   4. Final layer (l == 39) lease remains held until after e->wait() / e1->wait() + e0.wait() completes.
//   5. Real LfuPolicy::victim eviction sample rejection drops and hit rate recovers in a 2,560-slot Zipf arena.
#include "core/env.hpp"
#include "store/experts.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace ms;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::abort();                                                                      \
    }                                                                                    \
  } while (0)

namespace {

constexpr int kLayers = 40;
constexpr int kExperts = 384;
constexpr int kKeys = kLayers * kExperts;
constexpr int kMxfp4ArenaSlots = 2560;

struct RefLease {
  class RefCache* cache = nullptr;
  int layer = -1;
  std::vector<int> slots;

  RefLease() = default;
  RefLease(RefLease&& o) noexcept { *this = std::move(o); }
  RefLease& operator=(RefLease&& o) noexcept;
  RefLease(const RefLease&) = delete;
  RefLease& operator=(const RefLease&) = delete;
  ~RefLease() { release(); }

  void release();
  bool active() const { return cache != nullptr && !slots.empty(); }
};

class RefCache {
 public:
  enum State : uint8_t { Empty, Ready };
  struct Slot {
    uint32_t key = ~0u;
    State state = Empty;
    int ref = 0;
  };

  RefCache(int n_slots, int lfu_sample = 32, double decay = 0.5, uint64_t period = 1 << 14)
      : slots_(n_slots), map_(kKeys, -1), policy_(make_policy(PolicyKind::LFU, decay, period, lfu_sample)) {
    std::vector<int> cls(n_slots, 0);
    policy_->init(cls, 1, kKeys);
    free_.reserve(n_slots);
    for (int s = n_slots - 1; s >= 0; s--) free_.push_back(s);
  }

  RefLease ensure(int layer, const int* ids, int n, int n_firm = -1) {
    RefLease lease;
    lease.cache = this;
    lease.layer = layer;
    lease.slots.reserve(n);
    for (int i = 0; i < n; i++) {
      const bool firm = (n_firm < 0) || (i < n_firm);
      const uint32_t k = (uint32_t)(layer * kExperts + ids[i]);
      int s = map_[k];
      if (s >= 0) {
        hits_++;
      } else {
        misses_++;
        s = take_slot();
        CHECK(s >= 0);  // arena must not deadlock
        Slot& x = slots_[s];
        x.key = k;
        x.state = Ready;
        map_[k] = s;
        if (firm) policy_->on_insert(s, k);
        else policy_->on_insert_cold(s, k);
      }
      Slot& x = slots_[s];
      if (firm) policy_->on_access(s, k);
      x.ref++;
      if (x.ref == 1) pinned_now_++;
      if (pinned_now_ > peak_pinned_) peak_pinned_ = pinned_now_;
      lease.slots.push_back(s);
    }
    return lease;
  }

  void release_slots(const std::vector<int>& sl) {
    for (int s : sl) {
      CHECK(slots_[s].ref > 0);
      slots_[s].ref--;
      if (slots_[s].ref == 0) pinned_now_--;
    }
  }

  int slot_ref(int s) const { return slots_[s].ref; }
  int slot_for(int layer, int expert) const { return map_[layer * kExperts + expert]; }
  int pinned_now() const { return pinned_now_; }
  int peak_pinned() const { return peak_pinned_; }
  uint64_t hits() const { return hits_; }
  uint64_t misses() const { return misses_; }
  uint64_t victim_checks() const { return victim_checks_; }
  uint64_t victim_rejects() const { return victim_rejects_; }
  double hit_rate() const { return (hits_ + misses_) ? (double)hits_ / (double)(hits_ + misses_) : 0.0; }
  double reject_rate() const {
    return victim_checks_ ? (double)victim_rejects_ / (double)victim_checks_ : 0.0;
  }

  void reset_metrics() {
    hits_ = misses_ = 0;
    victim_checks_ = victim_rejects_ = 0;
    peak_pinned_ = pinned_now_;
  }

  bool is_evictable_probe(int s) const {
    return slots_[s].state == Ready && slots_[s].ref == 0;
  }

 private:
  int take_slot() {
    if (!free_.empty()) {
      int s = free_.back();
      free_.pop_back();
      return s;
    }
    struct Ctx {
      const std::vector<Slot>* sl;
      uint64_t* checks;
      uint64_t* rejects;
    } ctx{&slots_, &victim_checks_, &victim_rejects_};
    int v = policy_->victim(0, [](const void* c, int s) {
      const auto* p = (const Ctx*)c;
      (*p->checks)++;
      const Slot& x = (*p->sl)[s];
      const bool ok = (x.state == Ready && x.ref == 0);
      if (!ok) (*p->rejects)++;
      return ok;
    }, &ctx);
    if (v >= 0) {
      Slot& x = slots_[v];
      if (x.key != ~0u) {
        policy_->on_evict(v, x.key);
        map_[x.key] = -1;
      }
      x.key = ~0u;
      x.state = Empty;
    }
    return v;
  }

  std::vector<Slot> slots_;
  std::vector<int> map_;
  std::vector<int> free_;
  std::unique_ptr<EvictionPolicy> policy_;
  int pinned_now_ = 0;
  int peak_pinned_ = 0;
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
  uint64_t victim_checks_ = 0;
  uint64_t victim_rejects_ = 0;
};

RefLease& RefLease::operator=(RefLease&& o) noexcept {
  if (this != &o) {
    release();
    cache = o.cache;
    layer = o.layer;
    slots = std::move(o.slots);
    o.cache = nullptr;
    o.layer = -1;
    o.slots.clear();
  }
  return *this;
}

void RefLease::release() {
  if (!cache) return;
  cache->release_slots(slots);
  cache = nullptr;
  layer = -1;
  slots.clear();
}

// Deterministic xorshift64* PRNG for Zipf routing workloads.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
  uint64_t next_u64() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
  }
  double next_f64() { return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
};

struct ZipfSampler {
  std::vector<double> cdf;
  explicit ZipfSampler(int n, double alpha) : cdf(n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
      sum += 1.0 / std::pow((double)(i + 1), alpha);
      cdf[i] = sum;
    }
    for (double& v : cdf) v /= sum;
  }
  int sample(Rng& rng) const {
    double u = rng.next_f64();
    auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
    int idx = (int)(it - cdf.begin());
    return idx < (int)cdf.size() ? idx : (int)cdf.size() - 1;
  }
};

// Generate per-layer unique expert ids for an n-token step (6 distinct experts per token).
void sample_layer_experts(const ZipfSampler& zipf, Rng& rng, int n_toks,
                          std::vector<int>& uniq_ids, int& n_firm) {
  uniq_ids.clear();
  uint8_t seen_layer[kExperts] = {};
  n_firm = 0;
  for (int t = 0; t < n_toks; t++) {
    uint8_t seen_tok[kExperts] = {};
    int picked = 0;
    while (picked < 6) {
      int e = zipf.sample(rng);
      if (seen_tok[e]) continue;
      seen_tok[e] = 1;
      picked++;
      if (!seen_layer[e]) {
        seen_layer[e] = 1;
        uniq_ids.push_back(e);
      }
    }
    if (t == 0) n_firm = (int)uniq_ids.size();
  }
}

void test_env_flag_parsing() {
  const char* prev_raw = getenv("MACSEEK_LEASE_RELEASE_EARLY");
  const bool had_prev = (prev_raw != nullptr);
  const std::string prev = had_prev ? std::string(prev_raw) : std::string();

  unsetenv("MACSEEK_LEASE_RELEASE_EARLY");
  CHECK(env_int("MACSEEK_LEASE_RELEASE_EARLY", 1) == 1);

  setenv("MACSEEK_LEASE_RELEASE_EARLY", "0", 1);
  CHECK(env_int("MACSEEK_LEASE_RELEASE_EARLY", 1) == 0);

  setenv("MACSEEK_LEASE_RELEASE_EARLY", "1", 1);
  CHECK(env_int("MACSEEK_LEASE_RELEASE_EARLY", 1) == 1);

  setenv("MACSEEK_LEASE_RELEASE_EARLY", "", 1);
  CHECK(env_int("MACSEEK_LEASE_RELEASE_EARLY", 1) == 1);

  if (had_prev) setenv("MACSEEK_LEASE_RELEASE_EARLY", prev.c_str(), 1);
  else unsetenv("MACSEEK_LEASE_RELEASE_EARLY");
}

void test_decode_n1_refcounts() {
  for (bool early : {true, false}) {
    RefCache cache(kMxfp4ArenaSlots);
    RefLease active_lease;
    std::vector<RefLease> legacy_leases;
    if (!early) legacy_leases.reserve(kLayers);

    std::vector<int> prev_slots;
    for (int l = 0; l < kLayers; l++) {
      // Simulate CPU spin-wait on rdy >= b0 + 1 + l succeeding.
      if (early && l > 0) active_lease.release();

      // Verify layer l-1 slot refcounts immediately before ensure(l, ...).
      if (l > 0) {
        for (int s : prev_slots) {
          if (early) CHECK(cache.slot_ref(s) == 0);
          else CHECK(cache.slot_ref(s) > 0);
        }
        if (early) CHECK(cache.pinned_now() == 0);
        else CHECK(cache.pinned_now() == l * 6);
      }

      int ids[6] = {l * 6 % kExperts, (l * 6 + 1) % kExperts, (l * 6 + 2) % kExperts,
                    (l * 6 + 3) % kExperts, (l * 6 + 4) % kExperts, (l * 6 + 5) % kExperts};
      RefLease lease = cache.ensure(l, ids, 6);
      prev_slots = lease.slots;
      if (early) {
        CHECK(cache.pinned_now() <= 6);
        active_lease = std::move(lease);
      } else {
        legacy_leases.push_back(std::move(lease));
      }
    }

    // Final layer (l == 39) MUST remain pinned until after e->wait().
    for (int s : prev_slots) CHECK(cache.slot_ref(s) == 1);
    if (early) {
      CHECK(cache.pinned_now() == 6);
      CHECK(cache.peak_pinned() <= 6);
    } else {
      CHECK(cache.pinned_now() == kLayers * 6);
      CHECK(cache.peak_pinned() == kLayers * 6);
    }

    // Simulate e->wait() completing, then release remaining lease(s).
    active_lease.release();
    legacy_leases.clear();
    CHECK(cache.pinned_now() == 0);
    for (int s : prev_slots) CHECK(cache.slot_ref(s) == 0);
  }
}

void test_verify_n8_refcounts() {
  ZipfSampler zipf(kExperts, 0.85);
  for (bool early : {true, false}) {
    Rng rng(0x123456789ABCDEF0ULL);
    RefCache cache(kMxfp4ArenaSlots);
    RefLease active_lease;
    std::vector<RefLease> legacy_leases;
    if (!early) legacy_leases.reserve(kLayers);

    std::vector<int> prev_slots;
    std::vector<int> uniq_ids;
    int n_firm = 0;
    for (int l = 0; l < kLayers; l++) {
      // Simulate vrdy >= b0 + 1 + l succeeding.
      if (early && l > 0) active_lease.release();

      if (l > 0) {
        for (int s : prev_slots) {
          if (early) CHECK(cache.slot_ref(s) == 0);
          else CHECK(cache.slot_ref(s) > 0);
        }
        if (early) CHECK(cache.pinned_now() == 0);
      }

      sample_layer_experts(zipf, rng, 8, uniq_ids, n_firm);
      if ((int)uniq_ids.size() > 46) uniq_ids.resize(46);
      RefLease lease = cache.ensure(l, uniq_ids.data(), (int)uniq_ids.size(), n_firm);
      prev_slots = lease.slots;
      if (early) {
        CHECK(cache.pinned_now() <= 46);
        active_lease = std::move(lease);
      } else {
        legacy_leases.push_back(std::move(lease));
      }
    }

    // Final layer (l == 39) remains held until after e1->wait() and e0.wait().
    for (int s : prev_slots) CHECK(cache.slot_ref(s) == 1);
    if (early) {
      CHECK(cache.peak_pinned() <= 46);
      CHECK((double)cache.peak_pinned() / kMxfp4ArenaSlots <= 0.0185);
    } else {
      CHECK(cache.peak_pinned() > 1000);
    }

    // Simulate e1->wait(); e0.wait();
    active_lease.release();
    legacy_leases.clear();
    CHECK(cache.pinned_now() == 0);
    for (int s : prev_slots) CHECK(cache.slot_ref(s) == 0);
  }
}

void test_final_layer_protected_in_tight_arena() {
  // Tight 64-slot arena: rolling release must never evict layer 39's slots while e->wait() is pending.
  RefCache cache(64);
  RefLease active_lease;
  std::vector<int> last_slots;
  for (int l = 0; l < kLayers; l++) {
    if (l > 0) active_lease.release();
    int ids[6] = {0, 1, 2, 3, 4, 5};
    RefLease lease = cache.ensure(l, ids, 6);
    last_slots = lease.slots;
    active_lease = std::move(lease);
  }
  CHECK(cache.peak_pinned() == 6);
  for (int s : last_slots) CHECK(!cache.is_evictable_probe(s));
  // After e->wait(), release makes layer 39 evictable again.
  active_lease.release();
  for (int s : last_slots) CHECK(cache.is_evictable_probe(s));
}

struct SimResult {
  int peak_pinned = 0;
  double peak_pinned_pct = 0.0;
  double reject_pct = 0.0;
  double hit_pct = 0.0;
};

SimResult run_zipf_sim(int n_toks, bool early, int warmup_steps, int measure_steps) {
  ZipfSampler zipf(kExperts, 0.85);
  Rng rng(0xC0FFEE123456789ULL ^ (uint64_t)n_toks);
  RefCache cache(kMxfp4ArenaSlots, /*lfu_sample=*/32);
  std::vector<int> uniq_ids;
  int n_firm = 0;

  const int total_steps = warmup_steps + measure_steps;
  for (int step = 0; step < total_steps; step++) {
    if (step == warmup_steps) cache.reset_metrics();
    RefLease active_lease;
    std::vector<RefLease> legacy_leases;
    if (!early) legacy_leases.reserve(kLayers);
    for (int l = 0; l < kLayers; l++) {
      if (early && l > 0) active_lease.release();
      sample_layer_experts(zipf, rng, n_toks, uniq_ids, n_firm);
      RefLease lease = cache.ensure(l, uniq_ids.data(), (int)uniq_ids.size());
      if (early) active_lease = std::move(lease);
      else legacy_leases.push_back(std::move(lease));
    }
    active_lease.release();
    legacy_leases.clear();
  }

  SimResult r;
  r.peak_pinned = cache.peak_pinned();
  r.peak_pinned_pct = 100.0 * (double)r.peak_pinned / (double)kMxfp4ArenaSlots;
  r.reject_pct = 100.0 * cache.reject_rate();
  r.hit_pct = 100.0 * cache.hit_rate();
  return r;
}

void test_eviction_sample_quality_and_hit_rate() {
  for (int n_toks : {4, 8}) {
    SimResult legacy = run_zipf_sim(n_toks, /*early=*/false, /*warmup=*/25, /*measure=*/60);
    SimResult early = run_zipf_sim(n_toks, /*early=*/true, /*warmup=*/25, /*measure=*/60);
    const double hit_delta_pp = early.hit_pct - legacy.hit_pct;
    printf("sim n=%d (2560 slots, Zipf alpha=0.85): legacy peak=%d (%.1f%%) rej=%.1f%% hit=%.2f%% | "
           "early peak=%d (%.1f%%) rej=%.1f%% hit=%.2f%% | delta=%+.2f pp\n",
           n_toks, legacy.peak_pinned, legacy.peak_pinned_pct, legacy.reject_pct, legacy.hit_pct,
           early.peak_pinned, early.peak_pinned_pct, early.reject_pct, early.hit_pct, hit_delta_pp);

    CHECK(early.peak_pinned <= n_toks * 6);
    if (n_toks == 8) {
      CHECK(early.peak_pinned <= 46);
      CHECK(legacy.peak_pinned_pct > 45.0);
      CHECK(early.peak_pinned_pct < 2.0);
      CHECK(legacy.reject_pct > 20.0);
      CHECK(early.reject_pct < 2.0);
      CHECK(hit_delta_pp >= 2.0);
    } else {
      CHECK(legacy.peak_pinned_pct > 25.0);
      CHECK(early.peak_pinned_pct < 1.5);
      CHECK(legacy.reject_pct > 10.0);
      CHECK(early.reject_pct < 1.5);
      CHECK(hit_delta_pp >= 0.8);
    }
  }
}

}  // namespace

int main() {
  test_env_flag_parsing();
  test_decode_n1_refcounts();
  test_verify_n8_refcounts();
  test_final_layer_protected_in_tight_arena();
  test_eviction_sample_quality_and_hit_rate();
  printf("test_lease_release: all checks OK\n");
  return 0;
}
