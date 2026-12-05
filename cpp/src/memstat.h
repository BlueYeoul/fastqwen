#pragma once
// Process and system memory statistics (macOS / Mach).
#include <mach/mach.h>
#include <sys/sysctl.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace fq {

struct ProcMem {
  size_t resident = 0;    // pages in this process's CPU page tables (GPU-only accesses to mmap'd weights not included)
  size_t footprint = 0;   // phys_footprint: memory charged to the process (what Activity Monitor shows as "Memory")
  size_t peak_footprint = 0;
  size_t sys_total = 0;
  size_t sys_used = 0;       // Activity Monitor "Memory Used": app (anonymous - purgeable) + wired + compressed
  size_t sys_available = 0;  // total - used (includes the reclaimable file cache)
  size_t sys_cached = 0;     // file-backed pages (page cache; holds the mmap'd weights)
  int pressure = 0;          // kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical
};

inline ProcMem proc_mem() {
  ProcMem m;
  task_vm_info_data_t vi;
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &n) == KERN_SUCCESS) {
    m.resident = vi.resident_size;
    m.footprint = vi.phys_footprint;
    m.peak_footprint = vi.ledger_phys_footprint_peak;
  }
  uint64_t total = 0;
  size_t len = sizeof total;
  if (sysctlbyname("hw.memsize", &total, &len, nullptr, 0) == 0) m.sys_total = total;
  vm_statistics64_data_t vs;
  mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
  vm_size_t page = 0;
  host_page_size(mach_host_self(), &page);
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &c) == KERN_SUCCESS) {
    uint64_t app = vs.internal_page_count > vs.purgeable_count ? vs.internal_page_count - vs.purgeable_count : 0;
    m.sys_used = (size_t)(app + vs.wire_count + vs.compressor_page_count) * page;
    m.sys_available = m.sys_total > m.sys_used ? m.sys_total - m.sys_used : 0;
    m.sys_cached = (size_t)vs.external_page_count * page;
  }
  int lvl = 0;
  len = sizeof lvl;
  if (sysctlbyname("kern.memorystatus_vm_pressure_level", &lvl, &len, nullptr, 0) == 0) m.pressure = lvl;
  return m;
}

inline const char* pressure_name(int p) { return p >= 4 ? "critical" : p >= 2 ? "warning" : p == 1 ? "normal" : "?"; }

inline std::string fmt_bytes(size_t b) {
  char buf[32];
  if (b >= (1ull << 30)) snprintf(buf, sizeof buf, "%.1f GB", b / 1073741824.0);
  else if (b >= (1ull << 20)) snprintf(buf, sizeof buf, "%.0f MB", b / 1048576.0);
  else snprintf(buf, sizeof buf, "%.0f KB", b / 1024.0);
  return buf;
}

}  // namespace fq
