#pragma once
// src/program/generate_diag.hpp - Cold-path diagnostics, platform probes, and startup reporting (W33-BLD-01).

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::program::diag {

struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;   // faults: hard (Linux) / all (Windows)
};

MemSample mem_sample();
uint64_t file_tier_activity();
std::string stage_text();
#if !defined(_WIN32)
int on_rotational_disk(const std::string& path, std::string& dev);
void disk_wait_threads(std::FILE* f);
#endif
double drive_read_gbps(const std::string& path, std::string& why);
bool launch_blocking();
void print_startup_gpu_report(const std::vector<int>& devices);

extern double g_last_h2d_gbps;
double probe_pcie_h2d_gbps(std::string* samples = nullptr);
double pcie_frac_for_gbps(double gbps, double base);

#if defined(STRATA_USE_HIP)
void prime_hw_queues();
#endif

[[noreturn]] void exit_gpu_fatal(const std::string& what);
void exit_if_gpu_fatal(const std::string& err);

}  // namespace strata::program::diag
