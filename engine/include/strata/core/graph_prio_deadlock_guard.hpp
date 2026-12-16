#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core::graph_prio_guard {

/// Default batch threshold at or above which STRATA_GRAPH_PRIO=1 is always disabled
/// to prevent Turing (sm_75) k0-split / multi-stream priority-inversion doorbell deadlocks
/// (observed in W25-C6 B=6 SP16K and W23-C8 B=8 SP8K: 420s hang, GPU 97-100%, Mem 1%, 0.4W).
inline constexpr int kHighBatchThreshold = 6;

/// Batch threshold at or above which STRATA_GRAPH_PRIO=1 is disabled whenever single-GPU
/// dual-verifier ping-pong (`ver` + `ver_pp`) can activate on the same device.
inline constexpr int kPingPongBatchThreshold = 4;

/// Number of idle host spin iterations in the ping-pong polling loop between watchdog
/// polls of `batch_poll_slot_rows()` (zero overhead on active paths, guarantees 20s
/// stall detection even if neither verifier rings its doorbell).
inline constexpr uint32_t kPingPongWatchdogIdleMask = 1023u;

enum class GraphPrioDecisionReason : uint8_t {
    Allowed = 0,
    EnvDisabled,
    HighBatchDeadlockGuard,
    PingPongDeadlockGuard,
    PingPongPeerVerifier,
    GuardDisabledByKillSwitch,
};

inline constexpr const char* graph_prio_reason_str(GraphPrioDecisionReason r) noexcept {
    switch (r) {
        case GraphPrioDecisionReason::Allowed:                   return "allowed";
        case GraphPrioDecisionReason::EnvDisabled:               return "env_disabled";
        case GraphPrioDecisionReason::HighBatchDeadlockGuard:    return "high_batch_deadlock_guard";
        case GraphPrioDecisionReason::PingPongDeadlockGuard:     return "pingpong_deadlock_guard";
        case GraphPrioDecisionReason::PingPongPeerVerifier:      return "pingpong_peer_verifier";
        case GraphPrioDecisionReason::GuardDisabledByKillSwitch: return "guard_killswitch_off";
    }
    return "unknown";
}

inline bool parse_bool_env_default_on(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
        std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
        std::strcmp(v, "OFF") == 0 || std::strcmp(v, "no") == 0 ||
        std::strcmp(v, "NO") == 0) {
        return false;
    }
    return true;
}

/// Kill-switch: STRATA_GRAPH_PRIO_DEADLOCK_GUARD (default ON = 1; set to 0/false/off/no to revert).
inline bool graph_prio_deadlock_guard_enabled() noexcept {
    static const bool on = parse_bool_env_default_on(std::getenv("STRATA_GRAPH_PRIO_DEADLOCK_GUARD"));
    return on;
}

struct GraphPrioPolicyInput {
    int max_batch = 1;
    bool pingpong_eager = false;
    bool pingpong_auto = false;
    int pingpong_min_batch = 4;
    bool is_pingpong_peer = false;
    bool guard_enabled = true;
};

struct GraphPrioPolicyResult {
    bool disable_graph_prio = false;
    GraphPrioDecisionReason reason = GraphPrioDecisionReason::Allowed;
};

/// Pure policy resolver: decides whether a Verifier instance must disable STRATA_GRAPH_PRIO
/// (both stream creation priorities and cudaGraphInstantiateFlagUseNodePriority) to prevent
/// priority-inversion doorbell deadlocks. 100% lossless / 0-ULP (only affects GPU stream scheduling).
inline constexpr GraphPrioPolicyResult resolve_graph_prio_policy(const GraphPrioPolicyInput& in) noexcept {
    if (!in.guard_enabled) {
        return {false, GraphPrioDecisionReason::GuardDisabledByKillSwitch};
    }
    if (in.is_pingpong_peer) {
        return {true, GraphPrioDecisionReason::PingPongPeerVerifier};
    }
    if (in.max_batch >= kHighBatchThreshold) {
        return {true, GraphPrioDecisionReason::HighBatchDeadlockGuard};
    }
    const bool pp_can_activate =
        in.pingpong_eager || (in.pingpong_auto && in.max_batch >= in.pingpong_min_batch);
    if (in.max_batch >= kPingPongBatchThreshold && pp_can_activate) {
        return {true, GraphPrioDecisionReason::PingPongDeadlockGuard};
    }
    return {false, GraphPrioDecisionReason::Allowed};
}

/// Defense-in-depth check at batch graph capture time: even if a Verifier was initialized without
/// calling set_graph_prio_disabled(), never apply cudaGraphInstantiateFlagUseNodePriority when
/// batch slot count >= kHighBatchThreshold (6) and the guard is active.
inline constexpr bool should_apply_batch_graph_prio(
    bool verifier_effective_graph_prio, int slot_count, bool guard_enabled) noexcept {
    if (!verifier_effective_graph_prio) return false;
    if (guard_enabled && slot_count >= kHighBatchThreshold) return false;
    return true;
}

/// Returns true periodically during idle spin cycles of the dual-verifier ping-pong loop
/// so `batch_poll_slot_rows()`'s built-in cudaStreamQuery + 20s stall detector runs.
inline constexpr bool should_poll_pingpong_watchdog(uint32_t idle_spins) noexcept {
    return idle_spins != 0u && (idle_spins & kPingPongWatchdogIdleMask) == 0u;
}

}   // namespace strata::core::graph_prio_guard
