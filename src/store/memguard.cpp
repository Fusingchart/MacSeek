#include "store/memguard.hpp"

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <cstdio>
#include <limits>

namespace ms {

namespace {
constexpr uint64_t sat_add(uint64_t a, uint64_t b) {
  return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}
constexpr uint64_t sat_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }
}  // namespace

MemStatus mem_status() {
  MemStatus m;
#ifdef __APPLE__
  size_t len = sizeof(m.total);
  sysctlbyname("hw.memsize", &m.total, &len, nullptr, 0);
  xsw_usage sw{}; len = sizeof sw;
  if (sysctlbyname("vm.swapusage", &sw, &len, nullptr, 0) == 0) { m.swap_total = sw.xsu_total; m.swap_used = sw.xsu_used; }
  vm_size_t page = 0; host_page_size(mach_host_self(), &page);
  vm_statistics64_data_t vs{}; mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &cnt) == KERN_SUCCESS) {
    m.free = (uint64_t)vs.free_count * page;
    m.inactive = (uint64_t)vs.inactive_count * page;
    m.speculative = (uint64_t)vs.speculative_count * page;
    m.purgeable = (uint64_t)vs.purgeable_count * page;
    m.file_backed = (uint64_t)vs.external_page_count * page;
    m.active = (uint64_t)vs.active_count * page;
    m.wired = (uint64_t)vs.wire_count * page;
    m.compressed = (uint64_t)vs.compressor_page_count * page;
  }
  m.available = m.free + m.inactive + m.speculative + m.purgeable;
  task_vm_info_data_t ti{}; cnt = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&ti, &cnt) == KERN_SUCCESS) {
    m.self_rss = ti.resident_size;
    m.self_footprint = ti.phys_footprint;
  }
#endif
  return m;
}

std::string MemStatus::str() const {
  char b[320];
  const double G = 1024.0 * 1024 * 1024;
  snprintf(b, sizeof b,
           "total %.1f GiB | avail %.1f (free %.1f inactive %.1f spec %.1f purg %.1f) | active %.1f wired %.1f "
           "compressed %.1f | swap %.2f/%.2f | self rss %.2f footprint %.2f",
           total / G, available / G, free / G, inactive / G, speculative / G, purgeable / G, active / G, wired / G,
           compressed / G, swap_used / G, swap_total / G, self_rss / G, self_footprint / G);
  return b;
}

uint64_t recommend_arena_bytes(uint64_t planned_other, uint64_t headroom, uint64_t cap) {
  MemStatus m = mem_status();
  // Pages this process already owns are not in `available`; arena memory not yet touched is not counted either, so
  // the caller should ask BEFORE allocating the arena.
  uint64_t r = sat_sub(m.available, sat_add(headroom, planned_other));
  return r < cap ? r : cap;
}

bool swap_grew(const MemStatus& a, const MemStatus& b, uint64_t slack) { return b.swap_used > a.swap_used + slack; }

ArenaBudgetResult compute_arena_budget(const ArenaBudgetRequest& req) {
  ArenaBudgetResult res;
  res.model_working_set = req.model_working_set;
  res.host_allowed = sat_sub(req.mem.available, sat_add(req.headroom, req.planned_other));

  if (req.auto_arena) {
    if (req.explicit_gpu_budget > 0) {
      res.gpu_budget = req.explicit_gpu_budget;
      res.has_gpu_budget = true;
    } else if (req.recommended_working_set > 0) {
      res.gpu_budget = sat_sub(req.recommended_working_set, req.gpu_margin);
      res.has_gpu_budget = true;
    }
  } else {
    res.gpu_budget = req.explicit_gpu_budget > 0 ? req.explicit_gpu_budget : kLegacyGpuBudgetBytes;
    res.has_gpu_budget = true;
  }

  if (res.has_gpu_budget) {
    res.gpu_allowed = sat_sub(res.gpu_budget, sat_add(req.mem.self_footprint, req.planned_other));
  }

  if (req.explicit_arena > 0) {
    res.arena_bytes = req.explicit_arena;
    res.explicit_override = true;
    return res;
  }

  const uint64_t cap = req.auto_arena ? req.explicit_cap
                                      : (req.explicit_cap > 0 ? req.explicit_cap : kLegacyArenaCapBytes);

  uint64_t non_host_limit = std::numeric_limits<uint64_t>::max();
  if (cap > 0) non_host_limit = std::min(non_host_limit, cap);
  if (res.has_gpu_budget) non_host_limit = std::min(non_host_limit, res.gpu_allowed);
  if (req.auto_arena && req.model_working_set > 0) {
    non_host_limit = std::min(non_host_limit, req.model_working_set);
  }

  res.host_clamped = res.host_allowed < non_host_limit;

  uint64_t arena = res.host_allowed;
  if (cap > 0 && cap < arena) arena = cap;
  if (res.has_gpu_budget && res.gpu_allowed < arena) {
    arena = res.gpu_allowed;
    res.gpu_clamped = true;
  }
  if (req.auto_arena && req.model_working_set > 0 && req.model_working_set < arena) {
    arena = req.model_working_set;
    res.gpu_clamped = false;
    res.model_clamped = true;
  }
  res.arena_bytes = arena;
  return res;
}

}  // namespace ms
