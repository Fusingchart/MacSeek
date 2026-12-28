// Pure-CPU unit tests for ExpertCache eviction policies (src/store/policy.cpp):
// policy_name(), make_policy(), LruPolicy, and LfuPolicy (ranking, tie-breaking, aging,
// sampled probing + full-scan fallback, layer/bulk weights, cold inserts, and empty/non-evictable paths).
#include "store/experts.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

static int fails = 0;
#define CHECK(c, ...)                                                                        \
  do {                                                                                       \
    if (!(c)) {                                                                              \
      fails++;                                                                               \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                   \
      fprintf(stderr, __VA_ARGS__);                                                          \
      fprintf(stderr, "\n");                                                                 \
    }                                                                                        \
  } while (0)

namespace {

using ms::EvictionPolicy;
using ms::PolicyKind;

bool allow_all(const void*, int) { return true; }
bool allow_none(const void*, int) { return false; }

bool allow_mask(const void* ctx, int slot) {
  const auto* mask = static_cast<const std::vector<uint8_t>*>(ctx);
  return slot >= 0 && static_cast<size_t>(slot) < mask->size() && (*mask)[slot] != 0;
}

bool allow_only(const void* ctx, int slot) {
  return slot == *static_cast<const int*>(ctx);
}

void test_policy_name() {
  CHECK(std::strcmp(ms::policy_name(PolicyKind::LRU), "lru") == 0, "policy_name(LRU)");
  CHECK(std::strcmp(ms::policy_name(PolicyKind::LFU), "lfu") == 0, "policy_name(LFU)");
  CHECK(std::strcmp(ms::policy_name(PolicyKind::Static), "static") == 0, "policy_name(Static)");
  CHECK(std::strcmp(ms::policy_name(static_cast<PolicyKind>(99)), "?") == 0, "policy_name(99)");
  CHECK(std::strcmp(ms::policy_name(static_cast<PolicyKind>(-1)), "?") == 0, "policy_name(-1)");
}

void test_make_policy_static_is_lru() {
  // Static uses LRU for dynamic slots (unlike LFU, high access frequency does not beat recency).
  auto p = ms::make_policy(PolicyKind::Static, 0.5, 16384, 64);
  CHECK(p != nullptr, "make_policy(Static) non-null");
  p->init({0, 0}, 1, 16);
  p->on_insert(0, 0);
  p->on_insert(1, 1);
  // Hammer slot 0, then touch slot 1 once: LRU evicts slot 0, whereas LFU would evict slot 1.
  for (int i = 0; i < 10; i++) p->on_access(0, 0);
  p->on_access(1, 1);
  CHECK(p->victim(0, allow_all, nullptr) == 0, "Static policy should behave as LRU");
}

void test_lru_empty_and_non_evictable() {
  auto p = ms::make_policy(PolicyKind::LRU, 0.5, 16384, 64);
  p->init({0, 0, 0}, 1, 16);

  // Empty class returns -1.
  CHECK(p->victim(0, allow_all, nullptr) == -1, "empty LRU class victim");

  // Optional base methods are safe no-ops on LRU.
  p->set_layer_weight(0, 5.0);
  p->add_weight(0, 10.0);

  p->on_insert(0, 0);
  p->on_insert(1, 1);
  p->on_insert(2, 2);

  // All non-evictable returns -1.
  CHECK(p->victim(0, allow_none, nullptr) == -1, "all non-evictable LRU victim");

  // Skip non-evictable tail (slot 0) and middle (slot 1) to select head (slot 2).
  std::vector<uint8_t> mask = {0, 1, 1};
  CHECK(p->victim(0, allow_mask, &mask) == 1, "skip tail in LRU");
  mask = {0, 0, 1};
  CHECK(p->victim(0, allow_mask, &mask) == 2, "skip tail+middle in LRU");
}

void test_lru_promotion_and_cold_insert() {
  auto p = ms::make_policy(PolicyKind::LRU, 0.5, 16384, 64);
  p->init({0, 0, 0, 0}, 1, 16);

  // Cold insert into empty class sets both head and tail.
  p->on_insert_cold(0, 0);
  CHECK(p->victim(0, allow_all, nullptr) == 0, "cold insert into empty class");

  // Normal inserts go to MRU (head): order head->tail is [2, 1, 0].
  p->on_insert(1, 1);
  p->on_insert(2, 2);
  CHECK(p->victim(0, allow_all, nullptr) == 0, "tail is still 0");

  // Cold insert into non-empty class goes directly to tail: [2, 1, 0, 3].
  p->on_insert_cold(3, 3);
  CHECK(p->victim(0, allow_all, nullptr) == 3, "cold insert becomes immediate victim");

  // Promoting tail (slot 3) via on_access moves it to head: [3, 2, 1, 0].
  p->on_access(3, 3);
  CHECK(p->victim(0, allow_all, nullptr) == 0, "promoted cold slot no longer tail");

  // Promoting middle (slot 1) moves it to head: [1, 3, 2, 0].
  p->on_access(1, 1);
  // Promoting head (slot 1) is idempotent: [1, 3, 2, 0].
  p->on_access(1, 1);
  // Cold-inserting already-resident head (slot 1) moves it to tail: [3, 2, 0, 1].
  p->on_insert_cold(1, 1);
  CHECK(p->victim(0, allow_all, nullptr) == 1, "re-cold-inserted slot moves to tail");

  // Promote slot 0 (next-to-tail) and evict slot 1 -> order [0, 3, 2].
  p->on_access(0, 0);
  p->on_evict(1, 1);
  CHECK(p->victim(0, allow_all, nullptr) == 2, "tail after evicting 1 is 2");
}

void test_lru_unlink_positions_and_duplicate_evict() {
  auto p = ms::make_policy(PolicyKind::LRU, 0.5, 16384, 64);
  p->init({0, 0, 0, 0}, 1, 16);

  // Duplicate evict on never-inserted slot is a safe no-op.
  p->on_evict(0, 0);
  CHECK(p->victim(0, allow_all, nullptr) == -1, "evict non-resident no-op");

  // Insert 0, 1, 2, 3 -> head->tail is [3, 2, 1, 0].
  for (int s = 0; s < 4; s++) p->on_insert(s, static_cast<uint32_t>(s));

  // Unlink middle (slot 2) -> [3, 1, 0].
  p->on_evict(2, 2);
  // Duplicate evict of slot 2 is a no-op.
  p->on_evict(2, 2);
  CHECK(p->victim(0, allow_all, nullptr) == 0, "tail after middle unlink");

  // Unlink head (slot 3) -> [1, 0].
  p->on_evict(3, 3);
  CHECK(p->victim(0, allow_all, nullptr) == 0, "tail after head unlink");

  // Unlink tail (slot 0) -> [1].
  p->on_evict(0, 0);
  CHECK(p->victim(0, allow_all, nullptr) == 1, "singleton remaining after tail unlink");

  // Unlink singleton (slot 1) -> empty.
  p->on_evict(1, 1);
  CHECK(p->victim(0, allow_all, nullptr) == -1, "empty after singleton unlink");

  // Re-insert after full drain works cleanly.
  p->on_insert(2, 2);
  CHECK(p->victim(0, allow_all, nullptr) == 2, "re-insert after drain");
}

void test_lru_multi_class_isolation() {
  auto p = ms::make_policy(PolicyKind::LRU, 0.5, 16384, 64);
  // Interleaved classes: class 0 = {0, 3}, class 1 = {1, 4}, class 2 = {2, 5}.
  p->init({0, 1, 2, 0, 1, 2}, 3, 16);

  p->on_insert(0, 0);
  p->on_insert(3, 3);
  p->on_insert(1, 1);
  p->on_insert_cold(4, 4);
  // Class 2 remains empty.

  CHECK(p->victim(0, allow_all, nullptr) == 0, "class 0 victim is 0");
  CHECK(p->victim(1, allow_all, nullptr) == 4, "class 1 cold victim is 4");
  CHECK(p->victim(2, allow_all, nullptr) == -1, "class 2 empty");

  // Accessing/evicting in class 0 must not perturb class 1.
  p->on_access(0, 0);
  p->on_evict(3, 3);
  CHECK(p->victim(0, allow_all, nullptr) == 0, "class 0 after evict 3");
  CHECK(p->victim(1, allow_all, nullptr) == 4, "class 1 unaffected by class 0");

  p->on_evict(4, 4);
  CHECK(p->victim(1, allow_all, nullptr) == 1, "class 1 after evict 4");
  CHECK(p->victim(0, allow_all, nullptr) == 0, "class 0 unaffected by class 1");
}

void test_lfu_frequency_and_tie_breaking() {
  auto p = ms::make_policy(PolicyKind::LFU, 0.5, 10000, 0);
  p->init({0, 0, 0, 0}, 1, 16);

  // Insert 4 slots with 0 accesses: ticks are 1, 2, 3, 4 -> tie-break evicts oldest (slot 0).
  for (int s = 0; s < 4; s++) p->on_insert(s, static_cast<uint32_t>(s));
  CHECK(p->victim(0, allow_all, nullptr) == 0, "LFU zero-count tie-break picks oldest");

  // Give counts: slot 0 -> 3, slot 1 -> 2, slot 2 -> 2 (more recent than 1), slot 3 -> 1.
  p->on_access(0, 0);
  p->on_access(0, 0);
  p->on_access(0, 0);
  p->on_access(1, 1);
  p->on_access(1, 1);
  p->on_access(2, 2);
  p->on_access(2, 2);
  p->on_access(3, 3);

  // Lowest frequency (slot 3, count 1) is evicted even though it was accessed most recently.
  CHECK(p->victim(0, allow_all, nullptr) == 3, "LFU evicts lowest frequency over recency");

  // Evict slot 3 -> slots 1 and 2 tie at count 2; slot 1 has smaller last_ tick -> evicts slot 1.
  p->on_evict(3, 3);
  CHECK(p->victim(0, allow_all, nullptr) == 1, "LFU equal-count tie-break picks older last_");

  // Touch slot 1 via on_insert (updates last_ without adding count) -> now slot 2 is older at count 2.
  p->on_insert(1, 1);
  CHECK(p->victim(0, allow_all, nullptr) == 2, "LFU tie-break updates after last_ refresh");
}

void test_lfu_aging_and_zero_period_clamp() {
  // Exponential aging with period = 4, decay = 0.5.
  {
    auto p = ms::make_policy(PolicyKind::LFU, 0.5, 4, 0);
    p->init({0, 0}, 1, 16);
    p->on_insert(0, 0);
    p->on_insert(1, 1);

    // 3 accesses on key 0 -> count[0] = 3.0, accesses_ = 3.
    p->on_access(0, 0);
    p->on_access(0, 0);
    p->on_access(0, 0);
    // Access key 1 once -> count[1] = 1.0, accesses_ = 4 -> decay fires: count[0] = 1.5, count[1] = 0.5.
    p->on_access(1, 1);
    CHECK(p->victim(0, allow_all, nullptr) == 1, "after 1st decay, key 0 (1.5) still beats key 1 (0.5)");

    // Two more accesses on key 1 -> count[1] = 2.5 > count[0] = 1.5.
    p->on_access(1, 1);
    p->on_access(1, 1);
    CHECK(p->victim(0, allow_all, nullptr) == 0, "aged key 0 (1.5) now loses to key 1 (2.5)");
  }

  // period == 0 must clamp to 1 (aging triggers on every on_access).
  {
    auto p = ms::make_policy(PolicyKind::LFU, 0.5, 0, 0);
    p->init({0, 0}, 1, 16);
    p->on_insert(0, 0);
    p->on_insert(1, 1);

    // Access key 0 twice:
    //   1st: (0 + 1) * 0.5 = 0.5
    //   2nd: (0.5 + 1) * 0.5 = 0.75
    p->on_access(0, 0);
    p->on_access(0, 0);
    // Access key 1 once:
    //   3rd: key 0 decays to 0.375; key 1 becomes (0 + 1) * 0.5 = 0.5 > 0.375.
    // Without period==0 clamping to 1, key 0 would still beat key 1.
    p->on_access(1, 1);
    CHECK(p->victim(0, allow_all, nullptr) == 0, "period=0 clamps to 1 and decays every access");
  }
}

void test_lfu_sampled_and_full_scan_fallback() {
  // Boundary: mem.size() == 2 * sample_ uses exact full scan (condition is strict >).
  {
    const int sample = 4;
    const int n_slots = 2 * sample;  // 8
    auto p = ms::make_policy(PolicyKind::LFU, 0.5, 100000, sample);
    p->init(std::vector<int>(n_slots, 0), 1, n_slots);
    for (int s = 0; s < n_slots; s++) {
      p->on_insert(s, static_cast<uint32_t>(s));
      p->add_weight(static_cast<uint32_t>(s), s == 5 ? 1.0 : 50.0);
    }
    CHECK(p->victim(0, allow_all, nullptr) == 5, "mem.size() == 2*sample uses exact scan");
  }

  // Sampled mode active: mem.size() > 2 * sample_.
  {
    const int sample = 4;
    const int n_slots = 32;  // > 2 * 4
    auto p = ms::make_policy(PolicyKind::LFU, 0.5, 100000, sample);
    p->init(std::vector<int>(n_slots, 0), 1, n_slots);
    for (int s = 0; s < n_slots; s++) {
      p->on_insert(s, static_cast<uint32_t>(s));
      p->on_access(s, static_cast<uint32_t>(s));
    }

    // All slots evictable: must return a valid slot in [0, n_slots).
    int v = p->victim(0, allow_all, nullptr);
    CHECK(v >= 0 && v < n_slots, "sampled LFU returns valid slot, got %d", v);

    // Mask to a subset of evictable slots: must return one of the allowed slots.
    std::vector<uint8_t> mask(n_slots, 0);
    std::set<int> allowed = {3, 11, 19, 27};
    for (int s : allowed) mask[s] = 1;
    int vm = p->victim(0, allow_mask, &mask);
    CHECK(allowed.count(vm) == 1, "sampled LFU respects evictable predicate, got %d", vm);

    // All non-evictable in sampled mode: probes miss all and fallback full scan returns -1.
    CHECK(p->victim(0, allow_none, nullptr) == -1, "sampled LFU all non-evictable returns -1");
  }

  // Full-scan fallback when random probes (8 * sample_ = 16) miss a lone evictable slot in a large class.
  {
    const int sample = 2;
    const int n_slots = 2000;  // 16 probes out of 2000 slots almost always miss, hitting fallback scan
    auto p = ms::make_policy(PolicyKind::LFU, 0.5, 100000, sample);
    p->init(std::vector<int>(n_slots, 0), 1, n_slots);
    for (int s = 0; s < n_slots; s++) p->on_insert(s, static_cast<uint32_t>(s));

    for (int target : {0, 42, 777, 1337, 1999}) {
      int got = p->victim(0, allow_only, &target);
      CHECK(got == target, "sampled LFU fallback finds lone evictable slot %d, got %d", target, got);
    }
  }
}

void test_lfu_layer_weights_and_n_exp() {
  // Case 1: n_keys % 40 == 0 -> n_exp_ = n_keys / 40.
  {
    const int n_keys = 400;  // 40 layers * 10 experts/layer -> n_exp_ = 10
    auto p = ms::make_policy(PolicyKind::LFU, 0.5, 100000, 0);
    p->init({0, 0, 0}, 1, n_keys);

    // Negative layer is safely ignored.
    p->set_layer_weight(-1, 100.0);
    p->set_layer_weight(-100, 100.0);
    // Boost layer 1 (keys 10..19) to weight 5.0; layer 0 (keys 0..9) stays 1.0.
    p->set_layer_weight(1, 5.0);

    // Slot 0 holds key 9 (layer 0), slot 1 holds key 10 (layer 1), slot 2 holds key 20 (layer 2).
    p->on_insert(0, 9);
    p->on_insert(1, 10);
    p->on_insert(2, 20);

    // Access key 9 three times (score 3.0), key 10 once (score 5.0), key 20 twice (score 2.0).
    p->on_access(0, 9);
    p->on_access(0, 9);
    p->on_access(0, 9);
    p->on_access(1, 10);
    p->on_access(2, 20);
    p->on_access(2, 20);

    CHECK(p->victim(0, allow_all, nullptr) == 2, "layer 2 (score 2.0) evicted first");
    p->on_evict(2, 20);
    CHECK(p->victim(0, allow_all, nullptr) == 0, "layer 0 (score 3.0) evicted before weighted layer 1 (5.0)");
  }

  // Case 2: n_keys % 40 != 0 -> n_exp_ = 384, plus layer >= 64 dynamic resize and out-of-range fallback to 1.0.
  {
    const int n_keys = 72 * 384 + 1;  // 27649 (% 40 != 0) -> n_exp_ = 384
    auto p = ms::make_policy(PolicyKind::LFU, 0.5, 100000, 0);
    p->init({0, 0, 0, 0}, 1, n_keys);

    // Layer 70 >= initial layer_w_.size() (64) triggers resize to 71.
    p->set_layer_weight(70, 10.0);
    // Layer 1 (keys 384..767) gets weight 4.0.
    p->set_layer_weight(1, 4.0);

    const uint32_t k_l0 = 383;          // layer 0 (weight 1.0)
    const uint32_t k_l1 = 384;          // layer 1 (weight 4.0)
    const uint32_t k_l70 = 70u * 384u;  // layer 70 (weight 10.0, resized)
    const uint32_t k_l71 = 71u * 384u;  // layer 71 (>= layer_w_.size() == 71, falls back to 1.0)

    p->on_insert(0, k_l0);
    p->on_insert(1, k_l1);
    p->on_insert(2, k_l70);
    p->on_insert(3, k_l71);

    // Give k_l71 two accesses (2 * 1.0 = 2.0), k_l0 three accesses (3.0), k_l1 one access (4.0), k_l70 one (10.0).
    p->on_access(3, k_l71);
    p->on_access(3, k_l71);
    p->on_access(0, k_l0);
    p->on_access(0, k_l0);
    p->on_access(0, k_l0);
    p->on_access(1, k_l1);
    p->on_access(2, k_l70);

    CHECK(p->victim(0, allow_all, nullptr) == 3, "layer 71 fallback weight 1.0 (score 2.0) evicted first");
    p->on_evict(3, k_l71);
    CHECK(p->victim(0, allow_all, nullptr) == 0, "layer 0 (score 3.0) evicted second");
    p->on_evict(0, k_l0);
    CHECK(p->victim(0, allow_all, nullptr) == 1, "layer 1 (score 4.0) evicted before resized layer 70 (10.0)");
    p->on_evict(1, k_l1);
    CHECK(p->victim(0, allow_all, nullptr) == 2, "resized layer 70 remains last");
  }
}

void test_lfu_add_weight() {
  const int n_keys = 16;
  auto p = ms::make_policy(PolicyKind::LFU, 0.5, 100000, 0);
  p->init({0, 0, 0}, 1, n_keys);

  p->on_insert(0, 0);
  p->on_insert(1, 1);
  p->on_insert(2, 2);

  // Out-of-bounds keys are safely ignored.
  p->add_weight(static_cast<uint32_t>(n_keys), 999.0);
  p->add_weight(~0u, 999.0);

  // Bulk weights determine victim order without on_access().
  p->add_weight(0, 5.5);
  p->add_weight(1, 2.5);
  p->add_weight(2, 10.0);
  CHECK(p->victim(0, allow_all, nullptr) == 1, "add_weight lowest (slot 1, 2.5) evicted first");

  // Incremental add_weight pushes slot 1 above slot 0 (2.5 + 4.0 = 6.5 > 5.5).
  p->add_weight(1, 4.0);
  CHECK(p->victim(0, allow_all, nullptr) == 0, "incremental add_weight changes victim to slot 0");
}

void test_lfu_cold_inserts_and_unlink() {
  auto p = ms::make_policy(PolicyKind::LFU, 0.5, 100000, 0);
  p->init({0, 0, 0, 0}, 1, 16);

  // Warm slot 0 has count 0.0 (never accessed).
  p->on_insert(0, 0);
  // Give key 1 a huge weight, then insert cold -> cold score (-1.0) must still beat warm 0.0.
  p->add_weight(1, 100.0);
  p->on_insert_cold(1, 1);
  p->on_insert_cold(2, 2);
  p->on_insert_cold(3, 3);

  // All 3 cold slots score -1.0; tie-break by last_ evicts earliest cold insert (slot 1).
  CHECK(p->victim(0, allow_all, nullptr) == 1, "cold slot 1 (-1.0, oldest) beats warm slot 0 (0.0)");

  // Re-inserting an already-cold slot (slot 1) unlinks and relinks it at tail with newer last_ tick.
  p->on_insert_cold(1, 1);
  CHECK(p->victim(0, allow_all, nullptr) == 2, "re-cold-inserted slot 1 now newer than cold slot 2");

  // Unlink middle of cold list (slot 3, list is [2, 3, 1]) via on_access -> becomes warm (count 1.0).
  p->on_access(3, 3);
  CHECK(p->victim(0, allow_all, nullptr) == 2, "cold slot 2 still victim after slot 3 promoted");

  // Unlink head of cold list (slot 2, list is [2, 1]) via on_insert -> becomes warm (count 0.0).
  p->on_insert(2, 2);
  // Only slot 1 remains cold (-1.0), so it is evicted before warm slots 0 and 2 (count 0.0).
  CHECK(p->victim(0, allow_all, nullptr) == 1, "remaining cold slot 1 evicted before warm slots");

  // Promote slot 1 via on_access -> unlinks singleton cold list, now uses its weight 100.0 + 1.0 = 101.0.
  p->on_access(1, 1);
  // Warm slots: slot 0 (0.0, tick 1), slot 2 (0.0, newer), slot 3 (1.0), slot 1 (101.0).
  CHECK(p->victim(0, allow_all, nullptr) == 0, "after cold promotion, warm slot 0 (0.0) is victim");

  // Cold-insert slot 0 and evict it via on_evict (tests unlink_cold on evict + duplicate evict no-op).
  p->on_insert_cold(0, 0);
  CHECK(p->victim(0, allow_all, nullptr) == 0, "cold slot 0 is victim");
  p->on_evict(0, 0);
  p->on_evict(0, 0);  // duplicate evict is a safe no-op
  CHECK(p->victim(0, allow_all, nullptr) == 2, "after evicting cold slot 0, warm slot 2 (0.0) is victim");
}

void test_lfu_empty_non_evictable_and_multi_class() {
  auto p = ms::make_policy(PolicyKind::LFU, 0.5, 100000, 0);
  p->init({0, 1, 0, 1}, 2, 16);

  // All slots empty (~0u) -> -1 for both classes.
  CHECK(p->victim(0, allow_all, nullptr) == -1, "empty LFU class 0");
  CHECK(p->victim(1, allow_all, nullptr) == -1, "empty LFU class 1");

  p->on_insert(0, 0);
  p->on_insert(2, 2);
  p->on_access(0, 0);
  // Class 0 has slots {0, 2}; class 1 is still empty.
  CHECK(p->victim(0, allow_all, nullptr) == 2, "class 0 victim is 2");
  CHECK(p->victim(1, allow_all, nullptr) == -1, "class 1 still empty");

  // All resident slots rejected by evictable() -> -1.
  CHECK(p->victim(0, allow_none, nullptr) == -1, "LFU all non-evictable returns -1");

  // Evict all slots in class 0 -> returns to -1.
  p->on_evict(0, 0);
  p->on_evict(2, 2);
  CHECK(p->victim(0, allow_all, nullptr) == -1, "LFU class 0 empty after evicting all");

  // n_keys == 0 initializes cleanly (falls back to n_exp_ = 384) and guards add_weight().
  auto p0 = ms::make_policy(PolicyKind::LFU, 0.5, 100000, 0);
  p0->init({0}, 1, 0);
  p0->add_weight(0, 1.0);
  CHECK(p0->victim(0, allow_all, nullptr) == -1, "LFU n_keys == 0 empty victim");
}

}  // namespace

int main() {
  test_policy_name();
  test_make_policy_static_is_lru();
  test_lru_empty_and_non_evictable();
  test_lru_promotion_and_cold_insert();
  test_lru_unlink_positions_and_duplicate_evict();
  test_lru_multi_class_isolation();
  test_lfu_frequency_and_tie_breaking();
  test_lfu_aging_and_zero_period_clamp();
  test_lfu_sampled_and_full_scan_fallback();
  test_lfu_layer_weights_and_n_exp();
  test_lfu_add_weight();
  test_lfu_cold_inserts_and_unlink();
  test_lfu_empty_non_evictable_and_multi_class();

  printf("test_store_policy: %s\n", fails ? "FAILED" : "OK");
  return fails ? 1 : 0;
}
