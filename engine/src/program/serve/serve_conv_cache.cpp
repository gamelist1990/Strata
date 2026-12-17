// src/program/serve/serve_conv_cache.cpp - Conversation cache, spill, parking, checkpoint & slot KV ops (C18).
#include "serve_conv_cache.hpp"

namespace strata::program::serve_mode {
using strata::program::prompt_part::SharedPrefixAnchor;
using strata::program::decode::BSlot;
using strata::program::conversation::ParkSource;

namespace {

size_t resolve_conv_cache_bytes(ServeRunner& r) {
        if (r.o.conversation_cache_mib < 0) {
            if (r.o.serve && r.o.prompt_cache > 0 && r.o.conversation_cache_slots > 0) {
                auto cache_room = strata::core::available_host_bytes();
                // #4518: the residency policy locked the PLE table before it knew what the rest of the load would take; if the lock is what
                // leaves the automatic cache too little (or none), the lock is given back (the pages stay cached, the OS may reclaim them)
                // and the cache is sized again.  --ple-io ram asked for by hand and --conversation-cache-mib N are never touched.
                if (r.ple_lock_by_policy && r.ple_table.locked() &&
                    strata::core::ple_lock_blocks_cache(cache_room, r.ple_table.table_bytes(), r.o.conversation_cache_min_free_mib)) {
                    const auto before = cache_room;
                    if (r.ple_table.unlock()) {
                        strata::core::set_locked_own_file_bytes(0);
                        cache_room = strata::core::available_host_bytes();
                        std::fprintf(stderr, "strata serve: PLE table lock given back: the lock left %.1f GiB of RAM for the conversation cache, "
                                             "%.1f GiB without it (the table stays cached; --conversation-cache-mib N and --ple-io ram are kept as asked)\n",
                                     before ? (double) *before / (1ull << 30) : 0.0, cache_room ? (double) *cache_room / (1ull << 30) : 0.0);
                    }
                }
                r.o.conversation_cache_mib = strata::core::auto_conversation_cache_mib(cache_room, r.o.conversation_cache_min_free_mib);
                {
                    const uint64_t mem_total = strata::core::shmem_compact::read_mem_total_bytes();
                    const int64_t override_cap = []() -> int64_t {
                        const char* v = std::getenv("STRATA_W48_CONV_CACHE_CAP_MIB");
                        return (v != nullptr && *v != '\0') ? std::max<int64_t>(0, std::atoll(v)) : -1;
                    }();
                    const int64_t capped_mib = strata::core::ram_tuner::w48_cap_auto_conv_cache_mib(
                        mem_total, r.o.conversation_cache_mib, /*was_auto=*/true, override_cap);
                    if (capped_mib != r.o.conversation_cache_mib) {
                        std::fprintf(stderr, "strata serve: conversation cache capped from %lld MiB to %lld MiB on constrained host (W48)\n",
                                     (long long) r.o.conversation_cache_mib, (long long) capped_mib);
                        r.o.conversation_cache_mib = capped_mib;
                    }
                }
                if (r.o.conversation_cache_mib > 0)
                    std::fprintf(stderr, "strata serve: conversation cache sized from the free RAM: %lld MiB for up to %d parked "
                                         "conversations, so an agent's next turn reuses its prompt (--conversation-cache-mib N sets it, 0 turns it off)\n",
                                 (long long) r.o.conversation_cache_mib, r.o.conversation_cache_slots);
                else
                    std::fprintf(stderr, "strata serve: conversation cache off: not enough free RAM to park conversations "
                                         "(--conversation-cache-mib N asks for one anyway)\n");
            } else {
                r.o.conversation_cache_mib = 0;
            }
        } else if (r.o.conversation_cache_mib > 0 && r.o.serve && r.o.prompt_cache > 0 && r.o.conversation_cache_slots > 0) {
            const uint64_t mem_total = strata::core::shmem_compact::read_mem_total_bytes();
            const int64_t override_cap = []() -> int64_t {
                const char* v = std::getenv("STRATA_W48_CONV_CACHE_CAP_MIB");
                return (v != nullptr && *v != '\0') ? std::max<int64_t>(0, std::atoll(v)) : -1;
            }();
            const int64_t capped_mib = strata::core::ram_tuner::w49_cap_conv_cache_mib(
                mem_total, r.o.conversation_cache_mib, /*was_auto=*/false, override_cap);
            if (capped_mib != r.o.conversation_cache_mib) {
                std::fprintf(stderr, "strata serve: explicit conversation cache capped from %lld MiB to %lld MiB on <=17 GiB host (W49)\n",
                             (long long) r.o.conversation_cache_mib, (long long) capped_mib);
                r.o.conversation_cache_mib = capped_mib;
            }
        }

    return r.o.prompt_cache > 0 ? (size_t) r.o.conversation_cache_mib * 1024 * 1024 : 0;
}

void trim_conv_cache_under_pressure(strata::core::ConversationCache& conversations,
                                    const std::function<size_t()>& spill_reclaim,
                                    std::atomic<size_t>& segpool_allow,
                                    int64_t min_free_mib) {
    if (!conversations.enabled()) return;
    static const auto early_cfg = strata::core::ram_tuner::W48ZeroSwapEarlyConfig::from_env();
    auto snap = strata::core::ram_tuner::read_host_mem_snapshot();
    if (!snap.valid || snap.mem_total_bytes == 0 ||
        snap.mem_total_bytes >= strata::core::ram_tuner::kConstrainedHostThresholdBytes) {
        return;
    }
    const uint64_t avail_floor = (uint64_t) std::max<int64_t>(min_free_mib, 0) << 20;
    const auto under_pressure = [&](const strata::core::ram_tuner::HostMemSnapshot& s) {
        const bool free_low = s.mem_free_bytes > 0 && early_cfg.memfree_trigger_bytes > 0 &&
                              s.mem_free_bytes < early_cfg.memfree_trigger_bytes;
        const bool avail_low = avail_floor > 0 && s.mem_avail_bytes < avail_floor;
        return free_low || avail_low;
    };
    if (!under_pressure(snap)) return;

    segpool_allow.store(0, std::memory_order_relaxed);
    if (spill_reclaim) (void) spill_reclaim();
    if (conversations.retained_bytes() > 0) (void) conversations.take_reuse();

    const size_t max_evict = conversations.slots();
    size_t evicted = 0;
    while (evicted < max_evict && conversations.evictable_bytes() > 0) {
        snap = strata::core::ram_tuner::read_host_mem_snapshot();
        if (snap.valid && !under_pressure(snap)) break;
        if (!conversations.evict_oldest()) break;
        ++evicted;
    }
    if (evicted > 0) {
        std::fprintf(stderr, "strata serve: conversation cache: proactively evicted %zu cold entry(ies) under memory pressure (W48)\n",
                     evicted);
    }
}

}  // namespace

ServeConvCache::ServeConvCache(ServeRunner& runner)
    : r(runner),
      ckpt_pool(ckpt_pool_env() || slot_ckpt_move_env(), ckpt_pool_cap_env()),
      conversations(resolve_conv_cache_bytes(r),
                    (size_t) r.o.conversation_cache_slots,
                    r.o.conversation_cache_min_tokens),
      pools_budget(nullptr, &ckpt_pool),
      parking{
          .o = r.o,
          .err = r.err,
          .g = r.g,
          .ss = r.ss,
          .srcp = r.srcp,
          .kvg = r.kvg,
          .ckpt_pool = ckpt_pool,
          .conversations = conversations,
          .segpool = segpool,
          .pools_budget = pools_budget,
          .park_ckpt_bytes = park_ckpt_bytes,
          .spill = spill,
          .spill_writer = spill_writer,
          .park_drops = park_drops,
          .pool_refill = pool_refill,
          .ck_from_pool = ck_from_pool,
          .stage_count = park_stage_count,
          .stage_device = park_stage_device,
          .segpool_kick = segpool_kick,
          .spill_ready = spill_ready,
          .spill_put = spill_put,
          .spill_reclaim = spill_reclaim,
          .ckpt_pool_ready_env = &ckpt_pool_ready_env,
          .ckpt_pool_env_state = &ckpt_pool_env_state,
          .conv_state_sizes = &conv_state_sizes,
          .ram_note = &ram_note,
      },
      part_next(r.stages.size() + 1, INT64_MAX),
      checkpoint_runtime{
          .park = parking,
          .cur = r.cur,
          .req_imgs = req_imgs,
          .checks = checks,
          .check_clock = check_clock,
          .tail_ckpt_len = tail_ckpt_len,
          .seg_plan = seg_plan,
          .ck_fresh = ck_fresh,
          .ckpt_why = ckpt_why,
          .ckpt_trace = ckpt_trace,
          .req_times = req_times,
          .ckpt_threads = ckpt_threads,
          .stage_session = checkpoint_session,
          .imgs_below = imgs_below,
          .gpu_sync_ok = gpu_sync_ok,
          .ckpt_threads_env = &ckpt_threads_env,
          .checkpoint_save = &checkpoint_save,
      } {
#ifdef STRATA_WITH_LOOP
    loop_key_cached = strata::kernels::loop_cache_key(
        strata::kernels::loop_adapter().num_passes, strata::kernels::loop_adapter().cd_omega,
        strata::kernels::loop_adapter().cd_thinking);
#endif
    park_stage_count = [this] { return r.stages.size(); };
    park_stage_device = [this](size_t k) { return r.stages[k]->dev; };
    pool_topup = [this] { parking.pool_topup(); };
    checkpoint_session = [this](size_t k) -> strata::core::SessionState& { return r.stages[k]->ss; };
    max_prefix_anchors = [] {
        const char* v = std::getenv("STRATA_SHARED_PREFIX_ANCHORS");
        if (v != nullptr && v[0] != '\0') return (size_t) std::max<int64_t>(0, std::atoll(v));
        return (size_t) 4;
    }();
        // --short-read's default (64) is a class default where the staged fused entry takes the pieces the windows would otherwise read (Prefill::short_read_default); the user's own value wins
        if (!r.o.short_read_set) r.o.short_read = strata::prefill::Prefill::short_read_default(r.o.short_read);
        // KVA: which prefixes of token ids a KVA read approximated, so the draft layer knows, for whatever state a request
        // continues from, the first cell built from a real row (kva_floor.hpp).  Empty without KVA.
        // STRATA_CKPT_POOL: the dropped checkpoints' storage, reused.  STRATA_SLOT_CKPT_MOVE turns it on too: a moved
        // checkpoint frees nothing at the next prune, so every save would fault in fresh pages (17 -> 40-60 ms)
        // --prefill-pipe: the plan of the prompt segment being read (read_part sets it around its runs), for the
        // checkpoints taken inside it
        // without --mtp the conversation cache stays on: a parked image carries the draft layer's K/V only when there is one
        // (the snapshots accept a null draft)
        // #3493: no --conversation-cache-mib given: size the cache for agent use from the RAM that is free now that the model is
        // loaded (an agent Harness alternates a long main conversation with shorter ones; with the cache off every request read
        // its whole prompt again, Reused 0 on 12 of 12).  An explicit value, 0 included, is never touched.
        // The park pools (park_pool_policy.hpp): memory held idle between parks so a park does not pay the first touch of fresh pages.
        //   * the segment pool: one arena for the K/V buffers of parked conversations (STRATA_PARK_SEGPOOL_MIB=N sets its size, 0 turns it
        //     off; unset: min(2 GiB, a quarter of the cache); Linux only, the OS layer of Windows and macOS is not written yet: inert there);
        //   * the checkpoint pool with ready checkpoints (STRATA_CKPT_POOL=0 turns it off; STRATA_CKPT_POOL_READY=N sets the count; unset:
        //     as many as fit in a twelfth of the cache, at most 4; a single-stage serve only, not in the Metal build).
        // Both count against the cache's budget (ConversationCache::set_pool) and are given back before any parked conversation is evicted
        // and before the RAM floor is reached; their top-up runs in the background and only while the budget and the RAM floor plus 1 GiB
        // leave room.  The arena is never destroyed (a buffer made from it may outlive this scope's objects).
        {
            const ConvStateSizes z = conv_state_sizes(r.g, r.ss);
            if (z.gdn > 0) {
                const uint64_t layers = (uint64_t) std::max<int64_t>(r.ss.qsa_alloc, 0);
                park_ckpt_bytes = (size_t) (z.gdn + (r.ss.ple_hist != nullptr ? z.ple : 0) + layers * ((uint64_t) z.tail + z.dead + z.block_pos));
            }
        }
        // the checkpoint pool: on by default in a single-stage serve with a cache (STRATA_CKPT_POOL=0 turns it off), as before when asked for
        // or when STRATA_SLOT_CKPT_MOVE needs it; the count of ready checkpoints is the plan's unless STRATA_CKPT_POOL_READY says
#if defined(STRATA_GPU_METAL)
        constexpr bool ckpt_default_build = false;   // (the Mac engine keeps its own behaviour: not gated there, so not changed by the default)
#else
        constexpr bool ckpt_default_build = true;
#endif
        const bool ckpt_default_on = ckpt_default_build && ckpt_pool_env_state() == -1 && cache_mib_now > 0 && r.stages.empty() && park_ckpt_bytes > 0;
        if (ckpt_default_on) ckpt_pool_ready_default().store(park_plan.ckpt_ready);
        ckpt_pool.configure(ckpt_pool_env() || slot_ckpt_move_env() || ckpt_default_on, ckpt_pool_cap_env());
        segpool_kick = [this] {
            if (segpool == nullptr || !segpool_filler) return;
            const size_t budget = r.o.prompt_cache > 0 ? (size_t) r.o.conversation_cache_mib * 1024 * 1024 : 0;
            const size_t used = conversations.resident_bytes();
            segpool_allow.store(budget > used ? budget - used : 0);
            segpool_filler->kick();
        };
        {
            const long long env_mib = park_segpool_env_mib();   // -1 unset
            const size_t want_mib = env_mib >= 0 ? (size_t) env_mib : park_plan.segpool_mib;
            if (want_mib > 0 && conversations.enabled()) {
                const size_t budget = (size_t) r.o.conversation_cache_mib * 1024 * 1024;
                const size_t bytes = std::min(want_mib * 1024 * 1024, budget / 4);   // never more than a quarter of the cache
                segpool = new strata::core::SegmentPool(strata::core::segment_pool_os(), bytes);
                if (segpool->active() && strata::core::segment_pool_install(segpool)) {
                    pools_budget = ParkPoolsBudget(segpool, &ckpt_pool);
                    const uint64_t floor = (uint64_t) r.o.conversation_cache_min_free_mib * 1024 * 1024;
                    segpool_filler = std::make_unique<strata::core::SegmentPoolFiller>(*segpool,
                        [this, floor](size_t step) -> size_t {
                            // upkeep only while the engine is idle (park_pool_policy.hpp): no page population beside a request's GPU work
                            const size_t a = strata::core::park_pool_permit(strata::core::progress().busy.load(),
                                                                            std::min(step, segpool_allow.load()));
                            if (a == 0) return 0;
                            const auto mem = strata::core::sample_host_memory();   // the floor and one more GiB of RAM must stay free
                            if (!mem || mem->available < floor + ((uint64_t) 1 << 30) + a) return 0;
                            segpool_allow.fetch_sub(std::min(a, segpool_allow.load()));
                            return a;
                        },
                        [] { StageThreads::spread_current_thread(); });
                    if (std::getenv("STRATA_PARK_TRACE"))
                        std::fprintf(stderr, "strata parktrace: segpool %zu MiB reserved (%s %zu MiB, cache %lld MiB)\n",
                                     segpool->capacity() >> 20, env_mib >= 0 ? "asked" : "default", want_mib, (long long) r.o.conversation_cache_mib);
                } else {
                    if (std::getenv("STRATA_PARK_TRACE")) std::fprintf(stderr, "strata parktrace: segpool not reserved (%zu MiB wanted)\n", want_mib);
                    segpool = nullptr;   // (the object stays allocated, inert)
                }
            }
        }
        if (conversations.enabled() && (segpool != nullptr || ckpt_pool.on())) conversations.set_pool(&pools_budget);
        if (std::getenv("STRATA_PARK_TRACE"))
            std::fprintf(stderr, "strata parktrace: park pools: segment pool %zu MiB, checkpoint pool %s (ready %zu, cap %zu, %zu MiB each), cache %zu MiB, stages %zu\n",
                         segpool != nullptr ? segpool->capacity() >> 20 : (size_t) 0, ckpt_pool.on() ? "on" : "off", ckpt_pool_ready_env(),
                         ckpt_pool.cap(), park_ckpt_bytes >> 20, cache_mib_now, r.stages.size());
        segpool_kick();
        // Disk sessions: what a session file is bound to.  The model fingerprint samples every model input this
        // engine loaded, by role (conversation_file.hpp), once; the config fingerprint covers the RESOLVED settings
        // that change what the saved bytes mean - the rope (K is cached post-RoPE), the loaded control vector, the
        // K/V format and the arithmetic switches.  Sampling, seeds, draft tuning and the expert tier are not in it.
        session_identity = [this, model_fp = std::optional<uint64_t>{}, config_fp = std::optional<uint64_t>{}](
                                    strata::core::SessionFileIdentity& id, std::string& e,
                                    const std::function<void()>& next_file) mutable -> bool {
            if (!model_fp) {
                // what the loaders actually resolved: the CLI inputs, the pack's files and - from the expert source
                // itself - every file its experts were read from (native_experts.txt can name GGUFs per layer/role)
                strata::core::SessionInputs in;
                in.native_shards = r.o.native_shards;
                in.native_dense = r.o.native_dense_gguf;
                in.native_head = r.o.native_head_shards;
                in.embedding = r.o.embd_gguf;
                in.ple = r.o.ple_gguf;
                in.pack = r.o.pack;
                in.mtp = r.o.mtp;
                if (r.srcp != nullptr) in.experts = r.srcp->model_inputs();
                std::vector<strata::core::SessionModelFile> files = strata::core::session_model_inputs(in);
                // the pack's other files the loader reads (weights.cpp, expert_layout.cpp)
                if (!r.o.pack.empty()) {
                    for (const char* n : {"index.txt", "dense.bin"}) files.push_back({std::string("pack ") + n, r.o.pack + "/" + n});
                    for (const char* n : {"embd.bin", "extra.bin", "manifest.json"})
                        files.push_back({std::string("pack ") + n, r.o.pack + "/" + n, true});
                    if (r.srcp == nullptr) files.push_back({"pack experts.bin", r.o.pack + "/experts.bin", true});
                }
                // resolved like the Metal loader (window.cpp): STRATA_METAL_MTP_GGUF overrides the GGUF beside an rt dir
                const char* mtp_gguf_env = std::getenv("STRATA_METAL_MTP_GGUF");
                for (auto& m : strata::core::session_mtp_pack_files(r.o.mtp, r.o.mtp_draft_vocab,
                                                                    mtp_gguf_env ? mtp_gguf_env : ""))
                    files.push_back(std::move(m));
                uint64_t fp = 0;
                // each file is one blocking read of at most 2 MiB (head and tail): announced before it starts
                if (next_file) next_file();
                if (!strata::core::session_model_fingerprint(files, fp, e, next_file))
                    return false;
                model_fp = fp;
            }
            if (!config_fp) {
                strata::core::SessionConfig c;
                c.engine_version = STRATA_VERSION;
#if defined(STRATA_USE_HIP)
                c.backend = "hip";
#else
                c.backend = "cuda";
#endif
                c.kv = r.o.kv;
                c.max_context = r.o.max_context;
                c.kv_resident = r.o.kv_resident;
                c.mtp_window = r.o.mtp.empty() ? -1 : r.o.mtp_window;
                const char* rot = std::getenv("STRATA_KV_ROT");
                c.kv_rot = rot != nullptr && rot[0] == '1';
                c.rope = {(int64_t) r.rope_cfg.type, r.rope_cfg.freq_base, r.rope_cfg.factor, r.rope_cfg.freq_scale(),
                          r.rope_cfg.orig_ctx, r.rope_cfg.ext_factor, r.rope_cfg.attn_factor, r.rope_cfg.beta_fast,
                          r.rope_cfg.beta_slow};
                c.cvec = r.cvec_digest;
                c.switches = {
                    {"no_ple", r.o.no_ple}, {"native_bf16", r.o.native_bf16}, {"native_bf16_extra", r.o.native_bf16_extra},
                    {"native_ple_key", r.o.native_ple_key}, {"native_moe_combine", r.o.native_moe_combine},
                    {"native_gdn", r.o.native_gdn}, {"native_flash_attn_short", r.o.native_flash_attn_short},
                    {"native_qsa_indexer", r.o.native_qsa_indexer}, {"native_qsa", r.o.native_qsa},
                    {"native_rope", r.o.native_rope}, {"native_ple_postops", r.o.native_ple_postops},
                    {"native_router", r.o.native_router}, {"cpu_oracle_q8_0", r.o.cpu_oracle_q8_0},
                    {"gr_fp32_activations", r.o.gr_fp32_activations}, {"gr_native_mmvf", r.o.gr_native_mmvf},
                    {"native_preset", !r.o.native_preset.empty()}, {"shared_late", r.o.shared_late},
                    {"keep_canonical", r.o.keep_canonical}, {"no_fused_gr", r.o.no_fused_gr},
                    {"no_fast_attn", r.o.no_fast_attn}, {"no_fused_gdn", r.o.no_fused_gdn},
                    {"no_fast_select", r.o.no_fast_select}, {"vision", r.o.vision}};
#ifdef STRATA_WITH_LOOP
                if (strata::kernels::loop_adapter().loaded()) {
                    const auto& lad = strata::kernels::loop_adapter();
                    c.switches.push_back({"loop_passes", lad.num_passes});
                    c.switches.push_back({"loop_core_start", lad.core_start});
                    c.switches.push_back({"loop_core_end", lad.core_end});
                }
#endif
                config_fp = strata::core::session_config_fingerprint(c);
            }
            id.model = *model_fp;
            id.config = *config_fp;
            return true;
        };
        // The conversation cache's SSD tier (P2 of the cache admission design; conversation_spill.hpp).  A parked conversation the
        // RAM tier evicts (its byte budget, its slot count, the RAM gate) or a captured one the RAM floor refuses is written as a
        // session file into this process's own folder under the data folder, instead of being dropped; a later request whose
        // prompt it serves best reads it back.  Only on pressure: a park that fits in RAM never touches the disk.  A single-stage
        // serve only (a layer split's stage images are not written).  The file format, its identity and its read limits are the
        // session SAVE / RESTORE's.
        if (conversations.enabled() && r.stages.empty() && r.o.conversation_spill_mib != 0) {
            std::filesystem::path root;
            if (!r.o.conversation_spill_dir.empty()) {
                root = r.o.conversation_spill_dir;
            } else if (!r.o.pack.empty()) {
                std::filesystem::path p = std::filesystem::path(r.o.pack).lexically_normal();
                if (p.filename().empty()) p = p.parent_path();   // (a trailing separator)
                if (p.parent_path().filename() == "packs") root = p.parent_path().parent_path() / "conversation-spill";
            }
            std::string why;
            uint64_t cap = 0;
            if (root.empty()) {
                why = "no data folder (--pack is not under <data>/packs; --conversation-spill-dir sets one)";
            } else {
                std::error_code ec;
                std::filesystem::create_directories(root, ec);
                const std::filesystem::space_info sp = std::filesystem::space(root, ec);
                const uint64_t floor = (uint64_t) std::max<int64_t>(r.o.session_min_free_mib, 0) << 20;
                if (ec) why = "its disk cannot be read (" + ec.message() + ")";
                else if (r.o.conversation_spill_mib > 0) cap = std::min<uint64_t>((uint64_t) r.o.conversation_spill_mib << 20,
                                                                                 sp.available > floor ? sp.available - floor : 0);
                else cap = strata::core::spill_default_budget(sp.available, floor);
                if (!ec && cap < (uint64_t(64) << 20)) { why = "the disk is full"; cap = 0; }
            }
            size_t cleaned = 0;
            size_t adopted = 0;
            std::optional<strata::core::SessionFileIdentity> persist_id;
            if (cap > 0 && r.o.conversation_spill_persist) {   // the stable folder is named by the model's fingerprint: known before the first spill
                try {
                    std::string e;
                    strata::core::SessionFileIdentity id;
                    if (session_identity(id, e, {})) { persist_id = id; spill_id = id; }
                    else std::fprintf(stderr, "strata serve: conversation cache: --conversation-spill-persist: the model cannot be fingerprinted (%s); "
                                              "a folder of this process is used\n", e.c_str());
                } catch (...) {}
            }
            if (cap > 0 && !spill.open(root, cap, why, &cleaned, persist_id ? &*persist_id : nullptr, &adopted)) cap = 0;
            if (cap > 0) {
                std::fprintf(stderr, "strata serve: conversation cache: SSD tier in %s, up to %llu MiB%s%s\n", spill.dir().string().c_str(),
                             (unsigned long long) (cap >> 20),
                             cleaned ? (", " + std::to_string(cleaned) + " folder" + (cleaned == 1 ? "" : "s") +
                                        (persist_id ? " of other models or ended engines removed" : " of ended engines removed")).c_str() : "",
                             spill.persistent() ? (", kept across restarts: " + std::to_string(adopted) + " conversation" +
                                                   (adopted == 1 ? "" : "s") + " adopted from the last run, " +
                                                   std::to_string(spill.bytes() >> 20) + " MiB").c_str() : "");
                const char* ssd_draft_env = std::getenv("STRATA_SSD_DRAFT");
                const bool ssd_draft_on = (ssd_draft_env == nullptr || ssd_draft_env[0] == '\0' || ssd_draft_env[0] != '0');
                if (ssd_draft_on && g_ssd_draft_src == nullptr) {
                    auto ssd_src = std::make_unique<SsdCacheDraftSource>();
                    for (size_t i = 0; i < spill.size(); ++i) {
                        ssd_src->index_tokens(spill.entry(i).live.ids);
                    }
                    std::fprintf(stderr, "strata serve: SSD draft source: indexed %zu tokens from %zu SSD cache entries\n",
                                 ssd_src->tokens_indexed(), ssd_src->entries_indexed());
                    g_ssd_draft_src = ssd_src.get();
                    strata::spec::extra_draft_sources().push_back(std::move(ssd_src));
                }
            } else {
                std::fprintf(stderr, "strata serve: conversation cache: no SSD tier: %s\n", why.c_str());
            }
        }
        // On the serve thread: whether `img` goes to the SSD tier at all - the tier is on, one stage, the cost rule says it pays -
        // and the model's identity is known (it is fingerprinted once, here, never on the writer thread).
        spill_ready = [this](const strata::core::SavedConversation& img, const char* why) -> bool {
            if (!spill.enabled() || !img.stage_images.empty()) return false;
            const int64_t tokens = (int64_t) img.live.ids.size();
            const uint64_t bytes = (uint64_t) img.bytes();
            {
                std::lock_guard<std::mutex> lk(spill_cost_mu);
                if (!spill_cost.worth(tokens, bytes)) {
                    std::fprintf(stderr, "strata serve: conversation cache: not spilling %lld tokens (%s): reading them again "
                                         "(about %.0f ms here) costs less than the SSD round trip of %llu MiB (about %.0f ms)\n",
                                 (long long) tokens, why, spill_cost.reread_ms(tokens), (unsigned long long) (bytes >> 20),
                                 spill_cost.round_trip_ms(bytes));
                    return false;
                }
            }
            if (!spill_id) {
                try {
                    std::string e;
                    strata::core::SessionFileIdentity id;
                    if (!session_identity(id, e, {})) {
                        std::fprintf(stderr, "strata serve: conversation cache: no SSD tier from now on: the model cannot be "
                                             "fingerprinted (%s)\n", e.c_str());
                        spill.close();
                        return false;
                    }
                    spill_id = id;
                } catch (...) {
                    return false;
                }
            }
            return true;
        };
        // Writes one parked conversation to the SSD tier (on either thread, once spill_ready said yes); its SSD serial, 0 when it
        // could not be written.  Never throws.
        spill_write = [this](const strata::core::SavedConversation& img, const char* why,
                               const strata::core::SessionWriteOptions& options = {}) -> uint64_t {
            try {
                std::string e;
                uint64_t serial = 0;
                const auto t0 = Clock::now();
                const size_t tokens = img.live.ids.size();
                std::vector<int32_t> draft_ids;
                if (options.cancel && g_ssd_draft_src != nullptr) draft_ids = img.live.ids;
                const bool ok = spill_id && spill.put(img, *spill_id, e, &serial, options);
                strata::core::session_detail::UnlockImageForIo unlocked(options.image_lock);
                if (options.cancel && options.cancel->load(std::memory_order_relaxed)) return serial;
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                if (ok) {
                    if (const auto en = spill.find(serial)) {
                        std::lock_guard<std::mutex> lk(spill_cost_mu);
                        spill_cost.saw_write(en->bytes, ms);
                    }
                    if (g_ssd_draft_src != nullptr) {
                        g_ssd_draft_src->index_tokens(options.cancel ? draft_ids : img.live.ids);
                    }
                    std::fprintf(stderr, "strata serve: conversation cache: spilled %zu tokens to the SSD tier (%s) in %.1f ms; "
                                         "on SSD %zu, %llu MiB\n", tokens, why, ms, spill.size(),
                                 (unsigned long long) (spill.bytes() >> 20));
                } else {
                    std::fprintf(stderr, "strata serve: conversation cache: could not spill %zu tokens to the SSD tier (%s): %s\n",
                                 tokens, why, e.c_str());
                }
                return ok ? serial : 0;
            } catch (...) {
                std::fprintf(stderr, "strata serve: conversation cache: could not spill to the SSD tier (%s): out of memory\n", why);
                return 0;
            }
        };
        // writes it now, on this thread (the RAM floor after a capture needs the memory back at once)
        spill_put = [this](const strata::core::SavedConversation& img, const char* why) -> bool {
            return spill_ready(img, why) && spill_write(img, why, strata::core::SessionWriteOptions{}) != 0;
        };
        // P2 step 2c: an evicted conversation is written by a background writer, so the request that evicted it does not wait
        // for the disk.  It stays in RAM (and the physical-RAM gate sees it) until this thread takes it back from the writer:
        // freed (spill_reclaim), or reused as it is when the next request wants it (the restore below).  The RAM gate's own
        // evictions wait for the writer, so the memory they free shows up in the reading.
        if (spill.enabled()) {
            auto lower_priority = [] { strata::core::spill_detail::lower_thread_priority(); };
            if (spill_cancel) {
                spill_writer.emplace([this](const strata::core::SavedConversation& s, const strata::core::SessionWriteOptions& opt) {
                    return spill_write(s, "evicted from RAM, written in the background", opt);
                }, [this](uint64_t serial) { spill.drop_serial(serial); }, lower_priority);
            } else {
                spill_writer.emplace([this](const strata::core::SavedConversation& s) {
                    return spill_write(s, "evicted from RAM, written in the background", strata::core::SessionWriteOptions{});
                }, lower_priority);
            }
            conversations.set_evict_sink([this](strata::core::SavedConversation&& v) {
                if (spill_ready && spill_ready(v, "evicted from RAM")) spill_writer->push(std::move(v));
            });
        }
        // the writer's written images, freed here (they are on the SSD tier); the bytes freed
        spill_reclaim = [this]() -> size_t {
            if (!spill_writer) return 0;
            size_t n = 0;
            for (auto& d : spill_writer->take_done()) n += d.item.bytes();
            return n;
        };
        // #879: nothing parked is kept - the SSD tier's entries and what the writer holds (queued ones unwritten, the one in
        // flight once written).  How many conversations went.
        spill_clear = [this]() -> size_t {
            size_t n = 0;
            if (spill_writer) {
                n += spill_writer->take_queued().size();
                spill_writer->wait_idle();
                for (auto& d : spill_writer->take_done()) n += d.serial == 0 ? 1 : 0;   // (a written one is counted below)
            }
            return n + spill.clear();
        };
        // What a park captures: the main session's conversation (park_current) or an idle batch slot's (park_slot:
        // the reply it decoded, before an admission overwrites it).  One budget / admission / snapshot path for both.
        using strata::program::conversation::ParkSource;
        // Save only on a switch/rewind, not on each continuing request. No graph
        // addresses change: all parked images live in ordinary host vectors.
        // STRATA_PARK_ASYNC: set by the request around its park - the live checkpoints it drops right after (they move
        // into the parked image instead of being copied); a background allocation then refills STRATA_CKPT_POOL
        // STRATA_CKPT_POOL_READY=N (with STRATA_CKPT_POOL): the pool holds N checkpoints whose vectors already have the
        // session's sizes (the ones conversation_checkpoint_save resizes to, so a pooled one is never resized) with their
        // pages in: a fresh 118 MB vector costs ~40 ms of page faults at a save.  Topped up on a background thread, off the
        // host's core, whenever a take leaves it short; one top-up at a time.  Allocation only: a save overwrites every byte.
        // Not with a layer split (its checkpoints carry stage parts; saved as before).  Unset: no ready checkpoints, nothing
        // allocated ahead of time.
        // Upkeep only while the engine is idle (park_pool_policy.hpp): while a request is in flight (progress().busy) this returns and a
        // take that finds the pool short gets fresh vectors; the serve loop calls it again between requests.  Counters for the
        // request log line: checkpoints taken ready from the pool and allocated fresh.
        pool_topup();   // the first request's checkpoints find the pool full
        park_current_body = [this](size_t held) -> bool {
            if (!conversations.enabled() || !live_ok || live.empty()) return true;
            const size_t n_st = r.stages.size();
#ifdef STRATA_WITH_LOOP
            ParkSource src{live, live_imgs, checks, cvec_cached, loop_key_cached, r.ss, {},
#else
            ParkSource src{live, live_imgs, checks, cvec_cached, r.ss, {},
#endif
                           (n_st > 0 && !r.mtp_first) || !r.use_mtp || !r.mtp.has_snapshot_kv() ? nullptr : &r.mtp.kv_state(),
                           r.use_mtp && r.mtp.has_snapshot_kv() && !r.mtp_first && n_st > 0 ? &r.mtp.kv_state() : nullptr, true, ""};
            for (auto& st : r.stages) src.stage_sessions.push_back(&st->ss);
            return parking.park_source(src, held);
        };
        // #752: the whole park (the checkpoint split included) is under one try, so a host OOM skips parking instead of
        // ending the server
        park_current = [this](size_t held) -> bool {
            trim_conv_cache_under_pressure(conversations, spill_reclaim, segpool_allow, r.o.conversation_cache_min_free_mib);
            {
                const auto snap = strata::core::ram_tuner::read_host_mem_snapshot();
                if (snap.valid && strata::core::ram_tuner::w49_should_skip_conv_park(
                        snap.mem_total_bytes, snap.mem_avail_bytes, snap.mem_free_bytes)) {
                    std::fprintf(stderr, "strata serve: conversation cache: skipping park_current under memory pressure "
                                         "(MemFree=%llu MiB, MemAvail=%llu MiB) (W49)\n",
                                 (unsigned long long) (snap.mem_free_bytes >> 20),
                                 (unsigned long long) (snap.mem_avail_bytes >> 20));
                    return true;
                }
            }
            try {
                const bool ok = park_current_body(held);
                trim_conv_cache_under_pressure(conversations, spill_reclaim, segpool_allow, r.o.conversation_cache_min_free_mib);
                return ok;
            }
            catch (const std::bad_alloc&) {
                std::fprintf(stderr, "strata serve: conversation cache: allocation failed; skip parking\n");
                return true;
            }
        };
        // #471: the position the prompt pass has read up to (a chunk's or a window's end): what a request cancelled
        // mid-read reports as read, instead of the whole prompt
        // #1620: the session holds exactly the tokens [0, pp_reached) of the prompt (no chunk or window is in flight, none
        // failed): a request cancelled here keeps them as the live conversation instead of dropping what it restored
        // #879: this request met a window whose head logits were not all finite (nonfinite_hit): it ends with
        // DONE ... nonfinite, emitting none of that window's tokens
        nonfinite_hit = [this](const strata::core::Verifier& v, const char* what) -> bool {
            const int row = v.nonfinite_row();
            if (row < 0) return false;
            std::fprintf(stderr, "strata serve: non-finite logits (#879) in a %s window at position %lld (row %d): its "
                                 "tokens are not emitted, the request ends (DONE nonfinite) and the next request reads "
                                 "its prompt from token 0\n", what, (long long) v.nonfinite_pos(), row);
            std::fflush(stderr);
            nf_hit = true;
            nan_flush = true;
            if (std::strcmp(what, "prompt") == 0) nf_prompt_windows = true;
            return true;
        };
        imgs_below = [this](const std::vector<ImgKey>& all, int64_t L) {
            std::vector<ImgKey> v;
            for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
            return v;
        };
        // a checkpoint of the state after `cur[0, L)`; false only when the copy itself failed
        // A layer split's mid-prompt checkpoints: when the last stage reports a chunk, the earlier ones already read
        // the next, so each stage saves its own part when IT reaches a checkpoint position (the same rule as below:
        // every `prompt_cache_every` tokens from where the request resumed), and the last stage puts them together.
        // a checkpoint of the state after `cur[0, L)`; false only when the copy itself failed.  `parts`: the stages'
        // states saved at L (a split's mid-prompt checkpoint); without, they are read now (everything is at L)
        // #613: why the last checkpoint_at failed - a failed device sync is the GPU itself (a hang Windows then resets),
        // not the checkpoint, and the error says so
        // STRATA_TRACE: what each checkpoint cost - the device syncs, the copies into RAM (the vectors' first fill
        // included), the eviction that frees one - one line per checkpoint; with the prompt's read parts summed per
        // request for a batch admission's line (below, at BADM)
        gpu_sync_ok = [this]() -> bool {
            const cudaError_t e = cudaDeviceSynchronize();
            if (e == cudaSuccess) return true;
            ckpt_why = std::string(": the GPU stopped responding before it (") + cudaGetErrorString(e) +
                       ") - a GPU hang; on Windows the driver is then reset";
            return false;
        };
        static const bool split_mtp_batch = strata::program::draft_kv::split_env_on(std::getenv("STRATA_SPLIT_MTP_BATCH"));
        r.sp.on_chunk = [this](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {
            // KVA: a chunk the late layers did not compute has no real final rows: its draft cells are neither built
            // nor read (the floor rises before the cells are built, so they are skipped)
            if (r.use_mtp && r.mtp.cell_floor_enabled() && r.sp.kva_floor() > r.mtp.cell_floor()) r.mtp.set_cell_floor(r.sp.kva_floor());
            // A client cancel ends the read at the next chunk (the engine half of #962/#3675): on Metal the prompt
            // read runs through prompt_run's chunk loop, which only aborts when this returns false, and the decode
            // loop's own stop check is the first to see it otherwise - after the whole prompt has been read.
            if (r.g_prompt_stop_req.load()) { e = "cancelled"; return false; }
            std::vector<int32_t> nxt((size_t) T);
            for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = (int32_t) r.cur[(size_t) (p0 + t + 1)];
            // E-9: batched through the prompt path when it can (a layer split: only with STRATA_SPLIT_MTP_BATCH=1)
            bool batched = false;
            const strata::program::draft_kv::Plan dkv = strata::program::draft_kv::plan(
                r.use_mtp, r.multi_gpu, split_mtp_batch && !r.mtp_first, strata::core::native_embed() != nullptr);
            if (dkv.try_batched || dkv.why != nullptr) {
                strata::prefill::Prefill& dsp = r.multi_gpu ? r.stages.back()->sp : r.sp;   // the drafter's stage
                const char* why = dkv.why;
                if (dkv.try_batched) batched = dsp.draft_kv(r.mtp, R_rows, nxt.data(), T, p0, e, &why);
                if (r.multi_gpu) {   // once per process: what this env did
                    static bool said = false;
                    if (!said && (batched || (e.empty() && why != nullptr))) {
                        said = true;
                        if (batched)
                            std::fprintf(stderr, "strata serve: draft layer prompt K/V batched on CUDA%d (E-9 on the layer "
                                                 "split, K/V mode %d)\n", r.stages.back()->dev, r.mtp.kv_state().kv_mode);
                        else
                            std::fprintf(stderr, "strata serve: STRATA_SPLIT_MTP_BATCH=1 declined, the drafter's own pass "
                                                 "runs: %s\n", why);
                    }
                }
            }
            if (!e.empty() || (r.use_mtp && !batched && !r.mtp.prefill(R_rows, nxt.data(), T, p0, e))) return false;
#if defined(STRATA_HAVE_DFLASH2)
            if (r.use_df2) {
                std::vector<int32_t> tk((size_t) T);
                for (int64_t t = 0; t < T; ++t) tk[(size_t) t] = (int32_t) r.cur[(size_t) (p0 + t)];
                r.df2.note_rows(tk.data(), T, p0);
            }
#endif
            if (r.use_mtp && std::getenv("STRATA_SNAPSHOT_VERIFY") != nullptr)
                std::fprintf(stderr, "strata serve: DRAFT_PREFILL path=%s mode=%d cells=%lld\n",
                             batched ? "batched" : "token", r.mtp.kv_state().kv_mode, (long long) T);
            // progress for the server window: PP <position reached> <prompt tokens> <ms> <fresh tokens/s>
            const int64_t done = p0 + T;
            pp_reached = done;
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) pp_total, ms,
                        ms > 0.0 ? 1000.0 * (double) (done - pp_from) / ms : 0.0);
            strata::core::progress_at("reading the prompt (batched), done up to token", done);
            strata::core::progress_beat();
            std::fflush(stdout);
            // layer-major prefill: a sub-chunk before its super-chunk's end has the super-chunk's state - the
            // checkpoint is taken at that end instead
            const bool periodic_checkpoint = r.o.prompt_cache_every > 0 && done >= pp_next_check && !r.sp.layer_major_mid();
            // Keep the prefill's existing chunk geometry. One extra near-tail checkpoint
            // can serve a branch whose shared prefix ends before the final cached state.
            const bool tail_checkpoint = r.o.prompt_cache_tail && r.o.prompt_cache > 0 && r.o.prompt_cache_every > 0 &&
                !r.multi_gpu && !pp_tail_saved && pp_total - done > std::max<int64_t>(1, r.o.short_read) &&
                pp_total - done <= T &&   // this chunk's real size (--prefill auto chunks differ from o.prefill_chunk)
                !r.sp.layer_major_mid();
            if (periodic_checkpoint || tail_checkpoint) {
                bool saved = false;
                if (r.multi_gpu) {   // the stages' parts, saved when each of them read this chunk
                    std::vector<ConvCheckpoint> parts;
                    {
                        std::lock_guard<std::mutex> lk(part_mu);
                        auto it = part_at.find(done);
                        if (it != part_at.end()) parts = std::move(it->second);
                        part_at.erase(part_at.begin(), part_at.upper_bound(done));
                    }
                    bool complete = parts.size() == r.stages.size() + 1;
#ifdef STRATA_WITH_LOOP
                    // a saved part holds the prefix's ids (a stage of QSA layers only has no GDN bytes); a failed copy left it empty
                    for (const ConvCheckpoint& k : parts) complete = complete && (int64_t) k.ids.size() == done;
#else
                    for (const ConvCheckpoint& k : parts) complete = complete && !k.gdn.empty();
#endif
                    saved = !complete || checkpoint_runtime.checkpoint_at(done, &parts);   // an incomplete set: no checkpoint here
                } else {
                    saved = checkpoint_runtime.checkpoint_at(done, nullptr, tail_checkpoint && !periodic_checkpoint);
                }
                if (!saved) {
                    // #3350: only a GPU that is unwell ends the request; a copy that ran out of memory skips this checkpoint
                    if (!ckpt_why.empty() || !checkpoint_failure_is_survivable()) {
                        e = "saving a conversation checkpoint failed" + ckpt_why;
                        return false;
                    }
                    std::fprintf(stderr, "strata serve: checkpoint at %lld skipped: its state could not be copied out (see "
                                         "above); the request goes on without it\n", (long long) done);
                }
                if (periodic_checkpoint) pp_next_check = strata::core::next_periodic_checkpoint(pp_check_anchor, done, r.o.prompt_cache_every);
                if (tail_checkpoint) pp_tail_saved = true;
            }
            return true;
        };
        if (r.multi_gpu) {   // the batched prompt is reported by its last stage (the drafter's rows are there)
            r.stages.back()->sp.on_chunk = std::move(r.sp.on_chunk);
            r.sp.on_chunk = nullptr;
            for (size_t i = 0; i <= r.stages.size(); ++i) {
                strata::prefill::Prefill& stage_sp = i == 0 ? r.sp : r.stages[i - 1]->sp;
                strata::core::SessionState& stage_ss = i == 0 ? r.ss : r.stages[i - 1]->ss;
                stage_sp.on_stage_chunk = [this, i](int64_t done, std::string& e) -> bool {
                    strata::core::SessionState& stage_ss = i == 0 ? r.ss : r.stages[i - 1]->ss;
                    if (r.o.prompt_cache <= 0 || r.o.prompt_cache_every <= 0 || done < part_next[i]) return true;
                    part_next[i] = strata::core::next_periodic_checkpoint(pp_check_anchor, done, r.o.prompt_cache_every);
                    ConvCheckpoint part;   // this stage's state at `done` (its stream is synchronized)
                    part.ids.assign(r.cur.begin(), r.cur.begin() + done);
                    if (!checkpoint_save(part, stage_ss, r.g)) {
                        // #3350: the copy ran out of memory (not the GPU): leave this part out. The set at `done` is then
                        // incomplete and the checkpoint is skipped below, as for a part that was never made
                        if (!checkpoint_failure_is_survivable()) { e = "saving a checkpoint part failed"; return false; }
                        std::fprintf(stderr, "strata serve: checkpoint at %lld skipped: stage %zu's state could not be copied "
                                             "out (see above); the request goes on without it\n", (long long) done, i);
                        std::lock_guard<std::mutex> lk(part_mu);
                        part_at[done].resize(r.stages.size() + 1);   // (marks the set as seen; its empty parts make it incomplete)
                        return true;
                    }
                    std::lock_guard<std::mutex> lk(part_mu);
                    auto& v = part_at[done];
                    v.resize(r.stages.size() + 1);
                    v[i] = std::move(part);
                    return true;
                };
            }
        }

        compute_block_hashes_i64 = [this](const int64_t* tok, int64_t n) -> std::vector<uint64_t> {
            const int64_t nb = n / kLcpBlock;
            std::vector<uint64_t> h((size_t) nb);
            for (int64_t bi = 0; bi < nb; ++bi) {
                uint64_t acc = 14695981039346656037ull;
                const int64_t* p = tok + bi * kLcpBlock;
                for (int64_t i = 0; i < kLcpBlock; ++i) {
                    acc ^= (uint64_t) (uint32_t) p[i];
                    acc *= 1099511628211ull;
                }
                h[(size_t) bi] = acc;
            }
            return h;
        };
        compute_block_hashes_i32 = [this](const int32_t* tok, int64_t n) -> std::vector<uint64_t> {
            const int64_t nb = n / kLcpBlock;
            std::vector<uint64_t> h((size_t) nb);
            for (int64_t bi = 0; bi < nb; ++bi) {
                uint64_t acc = 14695981039346656037ull;
                const int32_t* p = tok + bi * kLcpBlock;
                for (int64_t i = 0; i < kLcpBlock; ++i) {
                    acc ^= (uint64_t) (uint32_t) p[i];
                    acc *= 1099511628211ull;
                }
                h[(size_t) bi] = acc;
            }
            return h;
        };
        fast_lcp_aligned4_i64 = [this](const int64_t* a, const std::vector<uint64_t>& ha,
                                         const int64_t* b, const std::vector<uint64_t>& hb,
                                         int64_t max_n) -> int64_t {
            const int64_t max_blk = std::min<int64_t>({(int64_t) ha.size(), (int64_t) hb.size(), max_n / kLcpBlock});
            int64_t blk = 0;
            while (blk < max_blk && ha[(size_t) blk] == hb[(size_t) blk]) ++blk;
            // Verify matched blocks (lossless collision immunity) and find exact divergence inside block `blk`.
            int64_t pos = 0;
            for (int64_t bi = 0; bi < blk; ++bi) {
                const int64_t base = bi * kLcpBlock;
                if (std::memcmp(a + base, b + base, (size_t) kLcpBlock * sizeof(int64_t)) != 0) {
                    pos = base;
                    while (pos < base + kLcpBlock && a[pos] == b[pos]) ++pos;
                    return (pos / 4) * 4;
                }
            }
            pos = blk * kLcpBlock;
            while (pos < max_n && a[pos] == b[pos]) ++pos;
            return (pos / 4) * 4;
        };
        fast_lcp_aligned4_i64_i32 = [this](const int64_t* a, const std::vector<uint64_t>& ha,
                                             const int32_t* b, const std::vector<uint64_t>& hb,
                                             int64_t max_n) -> int64_t {
            const int64_t max_blk = std::min<int64_t>({(int64_t) ha.size(), (int64_t) hb.size(), max_n / kLcpBlock});
            int64_t blk = 0;
            while (blk < max_blk && ha[(size_t) blk] == hb[(size_t) blk]) ++blk;
            for (int64_t bi = 0; bi < blk; ++bi) {
                const int64_t base = bi * kLcpBlock;
                for (int64_t i = 0; i < kLcpBlock; ++i) {
                    if (a[base + i] != (int64_t) b[base + i]) return ((base + i) / 4) * 4;
                }
            }
            int64_t pos = blk * kLcpBlock;
            while (pos < max_n && a[pos] == (int64_t) b[pos]) ++pos;
            return (pos / 4) * 4;
        };
        save_prefix_anchor = [this](const std::vector<int32_t>& p_ids, const strata::core::SessionState& from_ss) {
            if (max_prefix_anchors == 0 || p_ids.size() < 256 || (p_ids.size() & 3) != 0) return;
            const std::vector<uint64_t> bh = compute_block_hashes_i32(p_ids.data(), (int64_t) p_ids.size());
            for (auto& a : prefix_anchors) {
                if (a.ids.size() == p_ids.size() && a.block_hashes == bh && a.ids == p_ids) {
                    a.used = ++prefix_anchor_clock;
                    return;
                }
            }
            SharedPrefixAnchor na;
            na.ids = p_ids;
            na.block_hashes = bh;
            na.ck.ids = p_ids;
            std::string ae;
            if (!strata::core::conversation_checkpoint_save(na.ck, from_ss, r.g, ae)) return;
            na.used = ++prefix_anchor_clock;
            if (prefix_anchors.size() >= max_prefix_anchors) {
                auto lru = std::min_element(prefix_anchors.begin(), prefix_anchors.end(),
                                            [](const SharedPrefixAnchor& x, const SharedPrefixAnchor& y) {
                                                return x.used < y.used;
                                            });
                *lru = std::move(na);
            } else {
                prefix_anchors.push_back(std::move(na));
            }
        };
        // Fixed graph padding is opt-in and only applies to self-committing, one-row-per-slot windows.

}

ServeConvCache::~ServeConvCache() {
    r.kvg.reclaim_idle_slots = nullptr;
}

void ServeConvCache::bind_slot_ops(ServeConvSlotOpsDeps deps) {
    bs_ = &deps.bs;
    adapt_quiesce_ = &deps.adapt_quiesce;
    finish_df2_slot_ = std::move(deps.finish_df2_slot);
    finish_all_df2_ = std::move(deps.finish_all_df2);
        r.kvg.reclaim_idle_slots = [this](const strata::core::SessionState* keep_ss) -> int64_t {
            if (!r.kvg.on || r.bslot_ss.empty()) return 0;
            int64_t reclaimed = 0;
            for (int b = 0; b < r.o.batch && (size_t) b < r.bslot_ss[0].size(); ++b) {
                if (!(*bs_)[(size_t) b].active && !(*bs_)[(size_t) b].cached && r.bslot_ss[0][(size_t) b]) {
                    const strata::core::SessionState* slot_ss = r.bslot_ss[0][(size_t) b].get();
                    if (slot_ss == keep_ss) continue;
                    if (strata::core::session_kv_elastic_cells(*slot_ss) > 0) {
                        const size_t before = r.kvg.spare.size();
                        strata::core::session_kv_elastic_shrink(*slot_ss, 0, [&](strata::core::VmmChunk h) {
                            r.kvg.spare.push_back(h);
                        });
                        reclaimed += (int64_t) (r.kvg.spare.size() - before);
                    }
                    // Wave 24 (W24-V6): also reclaim idle batch-slot GDN VMM chunks (+64 MiB/slot) on pressure.
                    if (strata::core::gdn_vmm::should_unmap_idle_batch_slot_gdn(
                            r.o.serve, r.o.batch, (*bs_)[(size_t) b].active, (*bs_)[(size_t) b].cached,
                            (*bs_)[(size_t) b].partial, /*slot_co_held=*/false, /*slot_co_in_progress=*/false) &&
                        r.bslot_ss[0][(size_t) b]->gdn_vmm && r.bslot_ss[0][(size_t) b]->gdn_vmm_mapped) {
                        reclaimed += strata::core::session_gdn_vmm_unmap(
                            *r.bslot_ss[0][(size_t) b], [&](strata::core::VmmChunk h) { r.kvg.spare.push_back(h); });
                    }
                }
            }
            if (reclaimed > 0) r.kvg.cells = strata::core::qsa_kv_elastic_cells();
            return reclaimed;
        };
        static const bool slot_copy_direct = [] {
            const char* v = std::getenv("STRATA_SLOT_COPY_DIRECT");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        direct_slot_copy = [this](bool into_slot, int b, const std::vector<int32_t>& ids, std::string& e) -> bool {
            const int64_t upto = (int64_t) ids.size();
            auto sync_all = [&]() {
                bool ok = true;
                for (size_t k = 0; k < r.bslot_ss.size(); ++k) {
                    const strata::core::OnDevice on_k(k == 0 ? 0 : r.stages[k - 1]->dev);
                    ok = cudaDeviceSynchronize() == cudaSuccess && ok;
                }
                return ok;
            };
            // a copy that fails part-way leaves earlier residency refreshes queued on the legacy stream: drain them
            // before the caller reuses the sessions (its zeroing runs on non-blocking streams, not ordered against these)
            auto failed = [&]() { (void) sync_all(); return false; };
            if (!sync_all()) { e = "batch slot copy: device sync failed"; return false; }
            // STRATA_SLOT_COPY_BATCHSYNC: every copy is only queued, and the sync_all below is the one wait per device
            const bool queued = slot_copy_batchsync_env();
            for (size_t k = 0; k < r.bslot_ss.size(); ++k) {
                strata::core::SessionState& main_ss = k == 0 ? r.ss : r.stages[k - 1]->ss;
                strata::core::SessionState& slot_ss = *r.bslot_ss[k][(size_t) b];
                strata::core::SessionState& from = into_slot ? main_ss : slot_ss;
                strata::core::SessionState& to = into_slot ? slot_ss : main_ss;
                const strata::core::OnDevice on_k(k == 0 ? 0 : r.stages[k - 1]->dev);
                if (!strata::core::conversation_checkpoint_copy(from, to, ids, r.g, e, queued)) return failed();
                for (int64_t j = 0; j < from.qsa_alloc; ++j)
                    if (!strata::core::conversation_kv_copy(from.qsa_states[from.qsa_ord0 + j],
                                                            to.qsa_states[to.qsa_ord0 + j], r.g, upto, true, e, queued))
                        return failed();
            }
            if (!sync_all()) { e = "batch slot copy: device sync failed"; return false; }
            return true;
        };
        copy_to_slot = [this](int b, const std::vector<int32_t>& ids, std::string& e) -> bool {
            trim_conv_cache_under_pressure(conversations, spill_reclaim, segpool_allow, r.o.conversation_cache_min_free_mib);
            if (finish_all_df2_ && !finish_all_df2_(e)) return false;
            const int64_t upto = (int64_t) ids.size();
            bool cow_copied = false;
            if (r.kvg.on && !r.bslot_ss.empty() && b >= 0 && b < (int) r.bslot_ss[0].size()) {
                strata::core::SessionState* slot_ss = r.bslot_ss[0][(size_t) b].get();
                (*adapt_quiesce_)();
                // Wave 24 (W24-V6): transparently remap idle batch-slot GDN VMM at its fixed VA before zero/copy.
                if (!r.kvg_ensure_session_gdn(*slot_ss, nullptr, (*adapt_quiesce_))) {
                    e = "batch admission: slot GDN VMM remap declined (no VRAM left)";
                    return false;
                }
                // Zero-duplicate Lead admission: when `ss` already holds PROT_READ CoW-shared prefix chunks,
                // RO-alias those physical chunks into `slot_ss` instead of allocating 180-240 MiB duplicate KV VRAM.
                static const bool shared_prefix_vmm_admit = [] {
                    const char* v = std::getenv("STRATA_SHARED_PREFIX_VMM");
                    return v == nullptr || v[0] == '\0' || v[0] != '0';
                }();
                const int64_t safe_ro = (upto / 4) * 4;
                if (shared_prefix_vmm_admit && r.bslot_ss.size() == 1 && slot_copy_direct &&
                    safe_ro >= 256 && strata::core::session_kv_elastic_ro_chunks(r.ss) > 0) {
                    strata::core::session_kv_elastic_shrink(
                        *slot_ss, 0, [&](strata::core::VmmChunk h) { r.kvg.spare.push_back(h); });
                    strata::core::session_zero(*slot_ss, r.g, nullptr, nullptr);
                    cudaDeviceSynchronize();
                    const int64_t cow_need = strata::core::session_kv_elastic_cow_need_chunks(r.ss, *slot_ss, safe_ro, upto);
                    auto take_chunk = [&]() -> strata::core::VmmChunk {
                        if (r.kvg.spare.empty()) return 0;
                        const strata::core::VmmChunk h = r.kvg.spare.back();
                        r.kvg.spare.pop_back();
                        return h;
                    };
                    auto give_chunk = [&](strata::core::VmmChunk h) { r.kvg.spare.push_back(h); };
                    if (r.kvg_reserve_spare(cow_need, &r.ss, (*adapt_quiesce_)) &&
                        strata::core::session_kv_elastic_cow_alias(r.ss, *slot_ss, safe_ro, take_chunk, nullptr, give_chunk, upto) &&
                        r.kvg_ensure_session(slot_ss, upto + 256, (*adapt_quiesce_)) &&
                        strata::core::conversation_checkpoint_copy(r.ss, *slot_ss, ids, r.g, e, false) &&
                        cudaDeviceSynchronize() == cudaSuccess) {
                        cow_copied = true;
                    }
                }
                if (!cow_copied) {
                    strata::core::session_kv_elastic_shrink(
                        *slot_ss, 0, [&](strata::core::VmmChunk h) { r.kvg.spare.push_back(h); });
                    strata::core::session_zero(*slot_ss, r.g, nullptr, nullptr);
                    cudaDeviceSynchronize();
                    if (!r.kvg_ensure_session(slot_ss, upto + 256, (*adapt_quiesce_))) {
                        e = "batch admission: the slot's elastic K/V could not grow (no VRAM left)";
                        return false;
                    }
                    if (strata::core::session_kv_elastic_cells(*slot_ss) >=
                        std::max<int64_t>(r.kvg.step, (upto + 256 + r.kvg.step - 1) / r.kvg.step * r.kvg.step) + 2 * r.kvg.step) {
                        (*adapt_quiesce_)();
                        (void) r.kvg_trim_session(slot_ss, upto + 256, 0, false);
                    }
                }
            }
#if defined(STRATA_GPU_METAL)
            // the running state and the K/V of the Metal window, not the session's device buffers
            return strata::metal_engine::window_slot_copy_main(true, b, upto, false, e);
#endif
            if (!cow_copied) {
            if (slot_copy_direct) {
                if (!direct_slot_copy(true, b, ids, e)) return false;
            } else
            for (size_t k = 0; k < r.bslot_ss.size(); ++k) {
                strata::core::SessionState& from = k == 0 ? r.ss : r.stages[k - 1]->ss;
                strata::core::SessionState& to = *r.bslot_ss[k][(size_t) b];
                const strata::core::OnDevice on_k(k == 0 ? 0 : r.stages[k - 1]->dev);
                if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
                strata::core::ConversationCheckpoint ck;
                ck.ids = ids;
                if (!strata::core::conversation_checkpoint_save(ck, from, r.g, e) ||
                    !strata::core::conversation_checkpoint_restore(ck, to, r.g, e))
                    return false;
                for (int64_t j = 0; j < from.qsa_alloc; ++j) {
                    strata::core::ConversationKv img;
                    if (!strata::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], r.g, upto, true, e))
                        return false;
                    if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
                    if (!strata::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], r.g, upto, true, e))
                        return false;
                }
                if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
            }
            }
            if (r.batch_df2) {
                // The solo drafter's ring holds the prompt (its taps came with the prompt read): the slot's drafter starts from an exact copy of it.
#if defined(STRATA_HAVE_DFLASH2)
                if (finish_df2_slot_ && !finish_df2_slot_(b, e)) return false;
                if (!r.slot_df2[(size_t) b]->copy_state_from(r.df2, e)) return false;
#endif
            } else
            if (r.batch_mtp) {
                // Admission first builds the solo draft KV; copy it into the slot before drafting.  Both drafters' K/V
                // are on the drafter's device (the last stage's GPU with a layer split): the copy's ring refill is a
                // kernel launch there.
                const strata::core::OnDevice on_mtp(r.mtp.device());
                if (!r.mtp.idle(e) || !r.slot_mtp[(size_t) b]->idle(e)) return false;
                if (!r.mtp.has_snapshot_kv()) {
                    if (!r.slot_mtp[(size_t) b]->copy_ring_from(r.mtp, e) ||
                        cudaDeviceSynchronize() != cudaSuccess)
                        return false;
                } else {
                    strata::core::ConversationKv image;
                    if (!strata::core::conversation_kv_save(image, r.mtp.kv_state(), r.draft_geometry, upto, false, e) ||
                        !strata::core::conversation_kv_restore(image, r.slot_mtp[(size_t) b]->kv_state(),
                                                               r.draft_geometry, upto, false, e) ||
                        cudaDeviceSynchronize() != cudaSuccess)
                        return false;
                }
                r.slot_mtp[(size_t) b]->set_prompt_len(upto);
            }
            if (r.kvg.on) {
                (*adapt_quiesce_)();
                // Wave 17 (w17_09 K1): trim idle solo session `ss` KV to 0 cells (+60 MiB) and unmap idle GDN (+62 MiB).
                const int64_t solo_floor = strata::core::kv_compaction::solo_kv_trim_floor_cells(
                    r.o.batch, /*solo_req_active=*/false,
                    strata::core::kv_compaction::read_env_i64("STRATA_SOLO_KV_FLOOR", -1));
                r.kvg_trim_session(&r.ss, solo_floor, 0, false);
                if (strata::core::gdn_vmm::should_unmap_idle_gdn(
                        r.o.serve, r.o.batch, /*solo_req_active=*/false)) {
                    (void) r.kvg_unmap_session_gdn(r.ss, /*sync_refill=*/false);
                }
#if !defined(STRATA_GPU_METAL)
                if (r.use_df2 && strata::core::df2_vram::clone_vram_share_enabled()) {
                    (void) r.df2.unmap_idle_ring();
                }
#endif
                const int64_t ss_cells = strata::core::session_kv_elastic_cells(r.ss);
                if (ss_cells < (int64_t) live.size()) {
                    live_ok = false;
                }
                checks.erase(std::remove_if(checks.begin(), checks.end(), [&](const ConvCheckpoint& c) {
                    return (int64_t) c.ids.size() > ss_cells;
                }), checks.end());
            }
            return true;
        };
        // slot b's sessions -> the main ones (the reverse of copy_to_slot): a request that continues the
        // conversation an idle slot holds reads on from there.  Every stage, the same calls.
        // `at`: one of the slot's checkpoints - only the K/V up to it is copied and its state restored instead
        copy_from_slot = [this](int b, const ConvCheckpoint* at, std::string& e) -> bool {
            if (finish_all_df2_ && !finish_all_df2_(e)) return false;
            // the main session's K/V is replaced by the slot's: K/V retained from a restore described the old one
            conversations.take_reuse();
            const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) (*bs_)[(size_t) b].ids.size();
            if (r.kvg.on) {
                (*adapt_quiesce_)();
                if (!r.kvg_ensure_solo_gdn(nullptr, (*adapt_quiesce_))) {
                    e = "batch slot resume: solo GDN VMM remap declined (no VRAM left)";
                    return false;
                }
                strata::core::session_zero(r.ss, r.g, nullptr, nullptr);
                cudaDeviceSynchronize();
            }
            if (r.kvg.on && !r.kvg_ensure_session(&r.ss, upto + 256, (*adapt_quiesce_))) {
                e = "batch slot resume: the main session's elastic K/V could not grow (no VRAM left)";
                return false;
            }
            if (at != nullptr && at->stage_parts.size() != r.stages.size()) { e = "a checkpoint without its stage parts"; return false; }
#if defined(STRATA_GPU_METAL)
            if (!strata::metal_engine::window_slot_copy_main(false, b, upto, at != nullptr, e)) return false;
            return at == nullptr || strata::core::conversation_checkpoint_restore(*at, r.ss, r.g, e);   // (the checkpoint's running state)
#endif
            // (the turn checkpoint's hand-back - a client's next turn, rendered without the reply's thinking - moved the
            // K/V through a host image, which also empties a streamed state's residency: the turn then read every
            // block it attends to from RAM again.  The K/V up to the checkpoint is the same bytes straight from the
            // slot's pools, residency included; only the running state comes from the checkpoint.
            // Opt-in (#5864, off until the two-card measurement): STRATA_SLOT_CKPT_KV_DIRECT=1, with
            // STRATA_SLOT_COPY_DIRECT=1; unset, the image, as before.)
            static const bool ckpt_kv_direct = [] {
                const char* v = std::getenv("STRATA_SLOT_CKPT_KV_DIRECT");
                return v != nullptr && v[0] != '\0' && v[0] != '0';
            }();
            if (slot_copy_direct && at == nullptr) {
                if (!direct_slot_copy(false, b, (*bs_)[(size_t) b].ids, e)) return false;
            } else if (slot_copy_direct && ckpt_kv_direct) {
                for (size_t k = 0; k < r.bslot_ss.size(); ++k) {
                    strata::core::SessionState& from = *r.bslot_ss[k][(size_t) b];
                    strata::core::SessionState& to = k == 0 ? r.ss : r.stages[k - 1]->ss;
                    const strata::core::OnDevice on_k(k == 0 ? 0 : r.stages[k - 1]->dev);
                    if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
                    if (!strata::core::conversation_checkpoint_restore(k == 0 ? *at : at->stage_parts[k - 1], to, r.g, e))
                        return false;
                    for (int64_t j = 0; j < from.qsa_alloc; ++j)
                        if (!strata::core::conversation_kv_copy(from.qsa_states[from.qsa_ord0 + j],
                                                                to.qsa_states[to.qsa_ord0 + j], r.g, upto, true, e, false))
                            return false;
                    if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
                }
            } else
            for (size_t k = 0; k < r.bslot_ss.size(); ++k) {
                strata::core::SessionState& from = *r.bslot_ss[k][(size_t) b];
                strata::core::SessionState& to = k == 0 ? r.ss : r.stages[k - 1]->ss;
                const strata::core::OnDevice on_k(k == 0 ? 0 : r.stages[k - 1]->dev);
                if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
                if (at != nullptr) {
                    if (!strata::core::conversation_checkpoint_restore(k == 0 ? *at : at->stage_parts[k - 1], to, r.g, e))
                        return false;
                } else {
                    strata::core::ConversationCheckpoint ck;
                    ck.ids = (*bs_)[(size_t) b].ids;
                    if (!strata::core::conversation_checkpoint_save(ck, from, r.g, e) ||
                        !strata::core::conversation_checkpoint_restore(ck, to, r.g, e))
                        return false;
                }
                for (int64_t j = 0; j < from.qsa_alloc; ++j) {
                    strata::core::ConversationKv img;
                    if (!strata::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], r.g, upto, true, e))
                        return false;
                    if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
                    if (!strata::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], r.g, upto, true, e))
                        return false;
                }
                if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
            }
            if (r.batch_df2) {
#if defined(STRATA_HAVE_DFLASH2)
                if (finish_df2_slot_ && !finish_df2_slot_(b, e)) return false;
                if (!r.df2.copy_state_from(*r.slot_df2[(size_t) b], e)) return false;   // a returning solo request goes on from the slot's ring
#endif
            } else
            if (r.batch_mtp) {
                // A returning solo request resumes from its slot's draft KV (on the drafter's device, as above).
                const strata::core::OnDevice on_mtp(r.mtp.device());
                if (!r.slot_mtp[(size_t) b]->idle(e) || !r.mtp.idle(e)) return false;
                if (!r.mtp.has_snapshot_kv()) {
                    if (!r.mtp.copy_ring_from(*r.slot_mtp[(size_t) b], e) ||
                        cudaDeviceSynchronize() != cudaSuccess)
                        return false;
                } else {
                    strata::core::ConversationKv image;
                    if (!strata::core::conversation_kv_save(image, r.slot_mtp[(size_t) b]->kv_state(),
                                                            r.draft_geometry, upto, false, e) ||
                        !strata::core::conversation_kv_restore(image, r.mtp.kv_state(), r.draft_geometry, upto, false, e) ||
                        cudaDeviceSynchronize() != cudaSuccess)
                        return false;
                }
                r.mtp.set_prompt_len(upto);
            }
            return true;
        };
        stage_verifier = [this](int k) -> strata::core::Verifier& { return k == 0 ? r.ver : r.stages[(size_t) k - 1]->ver; };
        // What an idle slot holds (the conversation it decoded last: its sessions, its draft K/V and its checkpoints)
        // goes to the parked conversations before an admission overwrites it.  The main session was parked with that
        // conversation's prompt only (the admission's copy), so the reply the slot decoded lives nowhere else: without
        // this, the conversation's next turn finds its prompt-read state and reads the whole reply again (measured on
        // four 200K chats over two slots: 255 of a 256-token reply re-read, and a chat whose copies the cache had
        // evicted meanwhile read from token 0).  Nothing to do when the live main session or a parked conversation
        // already holds that state (or a continuation of it).
        // Parking is an optimization like a checkpoint (#3350): a skip and a failed snapshot (a host or device
        // allocation that ran out) are logged and the slot is overwritten as before.  Nothing here ends the request
        // or the engine.
        park_slot = [this](int b) {
            trim_conv_cache_under_pressure(conversations, spill_reclaim, segpool_allow, r.o.conversation_cache_min_free_mib);
            {
                const auto snap = strata::core::ram_tuner::read_host_mem_snapshot();
                if (snap.valid && strata::core::ram_tuner::w49_should_skip_conv_park(
                        snap.mem_total_bytes, snap.mem_avail_bytes, snap.mem_free_bytes)) {
                    std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked under memory pressure "
                                         "(MemFree=%llu MiB, MemAvail=%llu MiB) (W49)\n",
                                 b,
                                 (unsigned long long) (snap.mem_free_bytes >> 20),
                                 (unsigned long long) (snap.mem_avail_bytes >> 20));
                    return;
                }
            }
            BSlot& sl = (*bs_)[(size_t) b];
            if (!conversations.enabled() || sl.active || !sl.cached || sl.img || sl.ids.empty()) return;
            auto prefix_of = [&](const std::vector<int32_t>& whole) {
                return whole.size() >= sl.ids.size() && std::equal(sl.ids.begin(), sl.ids.end(), whole.begin());
            };
            const bool in_main = live_ok && cvec_cached == sl.cvec && prefix_of(live) &&
                                 imgs_below(live_imgs, (int64_t) sl.ids.size()).empty();
            if (in_main || conversations.holds(sl.ids, {}, sl.cvec)) return;
            if (conversations.supersedes_richer(sl.ids, {}, sl.checks, sl.cvec)) {
                // its park would drop (as superseded) the main session's copy of this conversation, and with it the checkpoints the slot
                // does not hold - an agent's system-prompt root that the next requests borrow (#4420, as 0.2.6 did: the slot is overwritten)
                std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (a parked copy of its "
                                     "conversation holds checkpoints the slot does not; it stays)\n", b);
                return;
            }
#if defined(STRATA_GPU_METAL)
            // #5401: a Metal batch slot's running state and K/V live in the decode window (its slot set), not in the slot's
            // SessionState, whose own device buffers the window never writes (and a streamed start gives back): parking it here
            // would copy those buffers (the streamed engine aborted on the given-back one).  Parking through the window is a later step.
            // (the slot is overwritten as after the other skips: each caller resets it, and nothing reaches the cache or its SSD tier;
            // the wording is the sibling returns', not "skip parking (": serve's #6081 counters read that as a refused park)
            std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (a Metal batch slot's state "
                                 "lives in the decode window, not in its sessions; #5401)\n", b);
            return;
#endif
            if (r.use_mtp && !r.batch_mtp) {   // no draft K/V of its own: an image without it would not restore beside the drafter
                std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (its %zu tokens "
                                     "have no per-slot draft K/V without --batch-mtp)\n", b, sl.ids.size());
                return;
            }
            {
                std::string df2_why;
                if (finish_all_df2_ && !finish_all_df2_(df2_why)) {
                    std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (%s)\n",
                                 b, df2_why.c_str());
                    return;
                }
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (device sync "
                                     "failed)\n", b);
                return;
            }
            std::string why;
            if (r.batch_mtp && !r.batch_df2 && !r.slot_mtp[(size_t) b]->idle(why)) {
                std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (%s)\n",
                             b, why.c_str());
                return;
            }
            const size_t n_st = r.stages.size();
            static const std::vector<ImgKey> no_imgs;
#ifdef STRATA_WITH_LOOP
            ParkSource src{sl.ids, no_imgs, sl.checks, sl.cvec, 0, *r.bslot_ss[0][(size_t) b], {},
#else
            ParkSource src{sl.ids, no_imgs, sl.checks, sl.cvec, *r.bslot_ss[0][(size_t) b], {},
#endif
                           (n_st > 0 && !r.mtp_first) || !r.batch_mtp || r.batch_df2 || !r.slot_mtp[(size_t) b]->has_snapshot_kv() ? nullptr : &r.slot_mtp[(size_t) b]->kv_state(),
                           r.batch_mtp && !r.batch_df2 && r.slot_mtp[(size_t) b]->has_snapshot_kv() && !r.mtp_first && n_st > 0 ? &r.slot_mtp[(size_t) b]->kv_state() : nullptr, false,
                           " from slot " + std::to_string(b)};
            for (size_t k = 1; k < r.bslot_ss.size(); ++k) src.stage_sessions.push_back(r.bslot_ss[k][(size_t) b].get());
            try {
                if (parking.park_source(src, 0)) return;
                // the snapshot failed (the copy's own memory, as in #3350): the slot is not touched, so go on without
                // the image; a non-sticky allocation error is cleared, a sticky one comes back from the next call
                std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (%s)\n",
                             b, r.err.empty() ? "the snapshot failed" : r.err.c_str());
                r.err.clear();
                (void) checkpoint_failure_is_survivable();
            } catch (const std::bad_alloc&) {
                std::fprintf(stderr, "strata serve: conversation cache: allocation failed; skip parking slot %d\n", b);
            }
        };

}

}  // namespace strata::program::serve_mode
