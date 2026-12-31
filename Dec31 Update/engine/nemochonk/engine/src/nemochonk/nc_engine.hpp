// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

struct NcSampleParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;
};

// Dynamic OOV ring tail + Auto-UTF-8 escalation for frequency-ranked ASCII draft vocabs (KL=0, +1 KiB VRAM).
struct NcDraftDynOov {
    int32_t vocab_size = 0;
    int32_t base_n = 0;
    int32_t cap = 0;
    int32_t count = 0;
    int32_t head = 0;
    int32_t utf8_esc_thresh = 3;
    int32_t non_ascii_seen = 0;
    bool has_non_ascii_map = false;
    bool escalated = false;
    bool dirty = false;
    std::vector<int32_t> ids;                // [0..base_n) immutable base, [base_n..base_n+count) active DynOOV ring
    std::vector<uint8_t> state;              // 0=absent, 1=in base shortlist, 2=in DynOOV ring
    std::vector<uint8_t> is_non_ascii;       // 1 iff token decoded raw bytes contain >= 0x80
    std::vector<uint8_t> non_ascii_counted;  // distinct non-ASCII tokens seen in current conversation
    std::vector<int32_t> non_ascii_seen_ids;

    void init(const std::vector<int32_t>& base_ids, int v_size, int oov_cap, int esc_thresh) {
        vocab_size = v_size;
        base_n = (int32_t)base_ids.size();
        cap = (oov_cap > 0) ? oov_cap : 0;
        utf8_esc_thresh = (esc_thresh > 0) ? esc_thresh : 0;
        count = 0;
        head = 0;
        non_ascii_seen = 0;
        escalated = false;
        dirty = false;
        ids.assign((size_t)(base_n + cap), 0);
        state.assign((size_t)std::max(0, v_size), 0);
        non_ascii_counted.assign((size_t)std::max(0, v_size), 0);
        non_ascii_seen_ids.clear();
        for (int32_t i = 0; i < base_n; ++i) {
            const int32_t tid = base_ids[(size_t)i];
            ids[(size_t)i] = tid;
            if (tid >= 0 && tid < vocab_size) state[(size_t)tid] = 1;
        }
    }

    void set_non_ascii_map(std::vector<uint8_t>&& map) {
        if ((int32_t)map.size() == vocab_size) {
            is_non_ascii = std::move(map);
            has_non_ascii_map = true;
        }
    }

    void reset_dynamic() noexcept {
        for (int32_t i = 0; i < count; ++i) {
            const int32_t tid = ids[(size_t)(base_n + i)];
            if (tid >= 0 && tid < vocab_size && state[(size_t)tid] == 2) state[(size_t)tid] = 0;
        }
        for (int32_t tid : non_ascii_seen_ids) {
            if (tid >= 0 && tid < vocab_size) non_ascii_counted[(size_t)tid] = 0;
        }
        non_ascii_seen_ids.clear();
        count = 0;
        head = 0;
        non_ascii_seen = 0;
        escalated = false;
        dirty = false;
    }

    void observe_token(int32_t tok_id) {
        if (base_n <= 0 || tok_id < 0 || tok_id >= vocab_size) return;
        if (state[(size_t)tok_id] == 1) return;
        if (has_non_ascii_map && is_non_ascii[(size_t)tok_id] && !non_ascii_counted[(size_t)tok_id]) {
            non_ascii_counted[(size_t)tok_id] = 1;
            non_ascii_seen_ids.push_back(tok_id);
            ++non_ascii_seen;
            if (utf8_esc_thresh > 0 && non_ascii_seen >= utf8_esc_thresh) escalated = true;
        }
        if (cap <= 0 || state[(size_t)tok_id] == 2) return;
        int32_t slot = 0;
        if (count < cap) {
            slot = count++;
        } else {
            slot = head;
            const int32_t old_id = ids[(size_t)(base_n + slot)];
            if (old_id >= 0 && old_id < vocab_size && state[(size_t)old_id] == 2) state[(size_t)old_id] = 0;
            head = (head + 1) % cap;
        }
        ids[(size_t)(base_n + slot)] = tok_id;
        state[(size_t)tok_id] = 2;
        dirty = true;
    }

    void observe_tokens(const int* toks, int n) {
        if (!toks || n <= 0 || base_n <= 0) return;
        for (int i = 0; i < n; ++i) observe_token((int32_t)toks[i]);
    }

    int32_t active_count() const noexcept { return base_n + count; }
    bool is_active() const noexcept { return base_n > 0 && !escalated; }

    void sync_tail_to_gpu(int32_t* d_ids, int32_t* h_pin, cudaStream_t stream) {
        if (!dirty || count <= 0 || !d_ids) return;
        const size_t nbytes = (size_t)count * sizeof(int32_t);
        if (h_pin) {
            std::memcpy(h_pin, ids.data() + base_n, nbytes);
            cudaMemcpyAsync(d_ids + base_n, h_pin, nbytes, cudaMemcpyHostToDevice, stream);
        } else {
            cudaMemcpyAsync(d_ids + base_n, ids.data() + base_n, nbytes, cudaMemcpyHostToDevice, stream);
        }
        dirty = false;
    }
};

struct NcShadowCodec {
    void* ctx = nullptr;
    bool (*piece)(void* ctx, int32_t id, const char** data, size_t* len) = nullptr;
    bool (*decode)(void* ctx, const int32_t* ids, size_t n, std::string& out) = nullptr;
    bool (*encode)(void* ctx, const char* data, size_t len, std::vector<int32_t>& out) = nullptr;
};

struct NcTokenConf {
    int token_id = -1;
    float logprob = 0.0f;   // log P(chosen token) under filtered target dist (<= 0, higher = more confident)
    float entropy = 0.0f;   // Shannon entropy H(p) in nats (>= 0, lower = sharper)
};

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom)
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    std::string draft_vocab_path;       // --draft-vocab PATH: binary uint32 shortlist for lossless fast drafting
    std::string dflash2_dir;            // --dflash2 DIR: load DFlash2 speculative drafter
    int dflash2_k = 8;                  // --dflash2-k N: draft length (1..15, default 8)
    float dflash2_min_p = 0.0f;         // --dflash2-min-p F: optional cumulative confidence cutoff (0 = off)
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    int conversation_cache_mib = 0;     // --conversation-cache-mib N: host-RAM multi-conversation KV+GDP cache (0=off)
    int conversation_cache_slots = 8;   // --conversation-cache-slots N: max parked conversations in RAM
    int conversation_cache_min_tokens = 1024; // --conversation-cache-min-tokens N: min tokens to park
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    bool quiet = false;
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;
    uint64_t tree_steps = 0;
    uint64_t tree_nodes_sum = 0;
    uint64_t tree_acc_sum = 0;
    uint64_t tree_b2_steps = 0;
    uint64_t tree_r3_steps = 0;
    uint64_t tree_sam_root_steps = 0;
    uint64_t tree_sam_br_steps = 0;

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = lru_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        elastic_borrows = elastic_returns = 0;
        tree_steps = tree_nodes_sum = tree_acc_sum = 0;
        tree_b2_steps = tree_r3_steps = tree_sam_root_steps = tree_sam_br_steps = 0;
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool dflash2_loaded = false;
    double dflash2_vram_gib = 0.0;
    bool eprof_loaded = false;
};


// Deterministic positive tag for a BF16 image embedding row, in [0x40000000, 0x7FFFFFFF]
// (disjoint from real vocab IDs and from the -1 sentinel). Lets prefix checkpoints and
// reuse_prefix() survive images in a conversation while still invalidating if an image changes.
inline int nc_img_token_tag(const uint16_t* emb_bf16_row, int n_embd) {
    if (!emb_bf16_row || n_embd <= 0) return -1;
    uint32_t h = 2166136261u;
    const size_t nbytes = (size_t)n_embd * sizeof(uint16_t);
    const auto* p = reinterpret_cast<const uint8_t*>(emb_bf16_row);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return (int)(0x40000000u | (h & 0x3FFFFFFFu));
}

// Tracks exact token IDs physically resident in trunk DSA KV caches and MTP KV cache so
// prefix checkpoints are provably invalidated whenever physical KV slots are overwritten.
struct NcPrefixKvTracker {
    std::vector<int> kv_tokens;
    std::vector<int> mtp_kv_tokens;

    void clear() {
        kv_tokens.clear();
        mtp_kv_tokens.clear();
    }

    template <typename CheckpointVec>
    void on_trunk_write(int write_pos, const int* token_ids, int T, CheckpointVec& checkpoints) {
        if (T <= 0 || write_pos < 0) return;
        const size_t w0 = (size_t)write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = kv_tokens.size();

        bool diverged = false;
        if (w0 > old_sz) {
            kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int new_tok = token_ids ? token_ids[i - w0] : -1;
            if (new_tok < 0 || kv_tokens[i] != new_tok) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.pos <= write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int new_tok = token_ids ? token_ids[i - w0] : -1;
                    if (new_tok < 0 || i >= c.tokens.size() || c.tokens[i] != new_tok) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || kv_tokens.size() < w1) {
            kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            kv_tokens[w0 + (size_t)j] = token_ids ? token_ids[j] : -1;
        }
    }

    template <typename CheckpointVec>
    void on_mtp_write(int mtp_write_pos, const int* tok_ids, int T, bool is_speculative_draft,
                      CheckpointVec& checkpoints) {
        if (T <= 0 || mtp_write_pos < 0) return;
        const size_t w0 = (size_t)mtp_write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = mtp_kv_tokens.size();

        auto encode_tag = [&](int raw_tok) -> int {
            if (raw_tok < 0) return -1;
            return is_speculative_draft ? -(raw_tok + 2) : raw_tok;
        };

        bool diverged = false;
        if (w0 > old_sz) {
            mtp_kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, mtp_kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
            if (tag == -1 || mtp_kv_tokens[i] != tag) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.mtp_pos <= mtp_write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.mtp_pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
                    if (tag == -1 || i >= c.mtp_tokens.size() || c.mtp_tokens[i] != tag) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || mtp_kv_tokens.size() < w1) {
            mtp_kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            mtp_kv_tokens[w0 + (size_t)j] = encode_tag(tok_ids ? tok_ids[j] : -1);
        }
    }

    template <typename Checkpoint>
    bool checkpoint_valid(const Checkpoint& cp, bool mtp_loaded, int mtp_ring_cap = 0) const {
        if (cp.pos <= 0 || (int)cp.tokens.size() != cp.pos) return false;
        if ((int)kv_tokens.size() < cp.pos) return false;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[(size_t)i] < 0 || kv_tokens[(size_t)i] != cp.tokens[(size_t)i]) return false;
        }
        if (mtp_loaded) {
            if (cp.mtp_pos < 0 || (int)cp.mtp_tokens.size() != cp.mtp_pos) return false;
            if ((int)mtp_kv_tokens.size() < cp.mtp_pos) return false;
            if (mtp_ring_cap > 0 && (int)mtp_kv_tokens.size() > cp.mtp_pos) {
                // Physical ring holds [mtp_pos - ring_cap, mtp_pos) when mtp_pos >= ring_cap,
                // or [0, mtp_pos) when mtp_pos < ring_cap. Any write past cp.mtp_pos wraps and
                // corrupts live slots iff cp.mtp_pos >= ring_cap OR total written > ring_cap.
                if (cp.mtp_pos >= mtp_ring_cap || (int)mtp_kv_tokens.size() > mtp_ring_cap) return false;
            }
            if (!std::equal(cp.mtp_tokens.begin(), cp.mtp_tokens.end(), mtp_kv_tokens.begin())) return false;
        }
        return true;
    }

    template <typename CheckpointVec>
    int find_best_checkpoint_idx(const int* token_ids, int max_match, bool mtp_loaded,
                                 const CheckpointVec& checkpoints, int mtp_ring_cap = 0) const {
        int best_idx = -1;
        int best_pos = 0;
        for (size_t idx = 0; idx < checkpoints.size(); ++idx) {
            const auto& cp = checkpoints[idx];
            if (cp.pos <= best_pos || cp.pos > max_match) continue;
            if (!checkpoint_valid(cp, mtp_loaded, mtp_ring_cap)) continue;
            bool match = true;
            for (int i = 0; i < cp.pos; ++i) {
                if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
            }
            if (match) {
                best_idx = (int)idx;
                best_pos = cp.pos;
            }
        }
        return best_idx;
    }
};

// Item C3a: NUMA-local pinned arena pool (default 64 MiB arenas, 64 KiB sub-chunks; STRATA_NC_PARK_ARENA_MIB=0 -> legacy 2 MiB).
inline size_t nc_park_arena_mib_from_env() noexcept {
    static const size_t mib = [] {
        const char* v = std::getenv("STRATA_NC_PARK_ARENA_MIB");
        if (!v) return static_cast<size_t>(64);
        const long parsed = std::strtol(v, nullptr, 10);
        if (parsed <= 0) return static_cast<size_t>(0);
        if (parsed < 2)  return static_cast<size_t>(2);
        if (parsed > 512) return static_cast<size_t>(512);
        return static_cast<size_t>(parsed);
    }();
    return mib;
}

struct NcPinnedBuf {
    std::vector<uint8_t*> chunks;
    std::vector<uint32_t> arena_ids;
    size_t size        = 0;
    size_t chunk_bytes = 65536;
    size_t alloc_bytes() const noexcept { return chunks.size() * chunk_bytes; }
    bool empty() const noexcept { return size == 0 || chunks.empty(); }
};

class NcPinnedSlabPool {
public:
    static constexpr size_t kLegacyChunkBytes = 2ULL * 1024 * 1024;
    static constexpr size_t kSubChunkBytes    = 64ULL * 1024;
    static constexpr size_t kChunkBytes       = kSubChunkBytes;
    static constexpr size_t kDefaultArenaMiB  = 64ULL;

    NcPinnedSlabPool() {
        configure(nc_park_arena_mib_from_env(), -1);
    }

    ~NcPinnedSlabPool() { release_all(); }

    NcPinnedSlabPool(const NcPinnedSlabPool&) = delete;
    NcPinnedSlabPool& operator=(const NcPinnedSlabPool&) = delete;

    void configure(size_t arena_mib, int numa_node) {
        if (!owned_.empty()) {
            numa_node_ = numa_node;
            return;
        }
        numa_node_ = numa_node;
        if (arena_mib == 0) {
            chunk_bytes_ = kLegacyChunkBytes;
            arena_bytes_ = kLegacyChunkBytes;
        } else {
            if (arena_mib < 2)   arena_mib = 2;
            if (arena_mib > 512) arena_mib = 512;
            chunk_bytes_ = kSubChunkBytes;
            arena_bytes_ = arena_mib * 1024ULL * 1024ULL;
        }
    }

    void set_numa_node(int numa_node) noexcept { numa_node_ = numa_node; }
    size_t chunk_bytes() const noexcept { return chunk_bytes_; }
    size_t arena_bytes() const noexcept { return arena_bytes_; }
    size_t total_bytes() const noexcept { return total_bytes_; }
    size_t used_bytes()  const noexcept { return used_bytes_; }
    size_t free_bytes()  const noexcept { return free_list_.size() * chunk_bytes_; }
    size_t free_chunks() const noexcept { return free_list_.size(); }
    size_t owned_arenas() const noexcept { return owned_.size(); }
    size_t round_up_bytes(size_t nbytes) const noexcept {
        if (nbytes == 0) return 0;
        return ((nbytes + chunk_bytes_ - 1) / chunk_bytes_) * chunk_bytes_;
    }

    bool alloc(size_t nbytes, NcPinnedBuf& out, size_t max_bytes = 0) {
        free(out);
        if (nbytes == 0) return true;
        const size_t n_chunks = (nbytes + chunk_bytes_ - 1) / chunk_bytes_;
        const size_t need_bytes = n_chunks * chunk_bytes_;
        if (max_bytes > 0 && used_bytes_ + need_bytes > max_bytes) {
            return false;
        }

        while (free_list_.size() < n_chunks) {
            size_t new_arena_bytes = arena_bytes_;
            if (max_bytes > 0) {
                if (total_bytes_ >= max_bytes) {
                    free(out);
                    return false;
                }
                const size_t room = ((max_bytes - total_bytes_) / chunk_bytes_) * chunk_bytes_;
                if (room == 0) {
                    free(out);
                    return false;
                }
                if (new_arena_bytes > room) new_arena_bytes = room;
            }
            if (!grow_arena(new_arena_bytes)) {
                free(out);
                return false;
            }
        }

        out.chunks.reserve(n_chunks);
        out.arena_ids.reserve(n_chunks);
        out.chunk_bytes = chunk_bytes_;
        for (size_t i = 0; i < n_chunks; ++i) {
            const FreeChunk fc = free_list_.back();
            free_list_.pop_back();
            out.chunks.push_back(fc.ptr);
            out.arena_ids.push_back(fc.arena_id);
        }
        out.size = nbytes;
        used_bytes_ += need_bytes;
        return true;
    }

    void free(NcPinnedBuf& buf) {
        if (!buf.chunks.empty()) {
            const size_t csz = buf.chunk_bytes ? buf.chunk_bytes : chunk_bytes_;
            const size_t rel = buf.chunks.size() * csz;
            used_bytes_ = (used_bytes_ >= rel) ? (used_bytes_ - rel) : 0;
            for (size_t i = 0; i < buf.chunks.size(); ++i) {
                const uint32_t aid = (i < buf.arena_ids.size()) ? buf.arena_ids[i] : 0xFFFFFFFFu;
                free_list_.push_back({buf.chunks[i], aid});
            }
        }
        buf.chunks.clear();
        buf.arena_ids.clear();
        buf.size = 0;
    }

    void release_all() {
        free_list_.clear();
        for (const auto& a : owned_) {
            if (!a.ptr) continue;
            if (a.is_reg) {
                (void)cudaHostUnregister(a.ptr);
            }
            if (a.is_host_alloc) {
                (void)cudaFreeHost(a.ptr);
            } else if (a.is_mmap) {
#if !defined(_WIN32)
                ::munmap(a.ptr, a.bytes);
#endif
            } else {
                std::free(a.ptr);
            }
        }
        owned_.clear();
        total_bytes_ = 0;
        used_bytes_  = 0;
    }

    static cudaError_t copy_d2h_range_async(NcPinnedBuf& dst, size_t dst_off,
                                            const void* d_src, size_t nbytes,
                                            cudaStream_t stream) {
        if (nbytes == 0) return cudaSuccess;
        if (dst_off + nbytes > dst.size || dst.chunks.empty()) return cudaErrorInvalidValue;
        const size_t csz = dst.chunk_bytes;
        const uint8_t* sp = static_cast<const uint8_t*>(d_src);
        size_t rem = nbytes, off = dst_off;
        while (rem > 0) {
            size_t ci = off / csz;
            const size_t co = off % csz;
            uint8_t* run_ptr = dst.chunks[ci] + co;
            size_t take = std::min(rem, csz - co);
            while (take < rem && (ci + 1) < dst.chunks.size() &&
                   dst.arena_ids.size() == dst.chunks.size() &&
                   dst.arena_ids[ci + 1] == dst.arena_ids[ci] &&
                   dst.chunks[ci + 1] == dst.chunks[ci] + csz) {
                ++ci;
                take += std::min(rem - take, csz);
            }
            cudaError_t ce = cudaMemcpyAsync(run_ptr, sp, take, cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) return ce;
            sp += take;
            off += take;
            rem -= take;
        }
        return cudaSuccess;
    }

    static cudaError_t copy_h2d_range_async(void* d_dst, const NcPinnedBuf& src,
                                            size_t src_off, size_t nbytes,
                                            cudaStream_t stream) {
        if (nbytes == 0) return cudaSuccess;
        if (src_off + nbytes > src.size || src.chunks.empty()) return cudaErrorInvalidValue;
        const size_t csz = src.chunk_bytes;
        uint8_t* dp = static_cast<uint8_t*>(d_dst);
        size_t rem = nbytes, off = src_off;
        while (rem > 0) {
            size_t ci = off / csz;
            const size_t co = off % csz;
            const uint8_t* run_ptr = src.chunks[ci] + co;
            size_t take = std::min(rem, csz - co);
            while (take < rem && (ci + 1) < src.chunks.size() &&
                   src.arena_ids.size() == src.chunks.size() &&
                   src.arena_ids[ci + 1] == src.arena_ids[ci] &&
                   src.chunks[ci + 1] == src.chunks[ci] + csz) {
                ++ci;
                take += std::min(rem - take, csz);
            }
            cudaError_t ce = cudaMemcpyAsync(dp, run_ptr, take, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) return ce;
            dp += take;
            off += take;
            rem -= take;
        }
        return cudaSuccess;
    }

private:
    struct ArenaRec {
        uint8_t* ptr           = nullptr;
        size_t   bytes         = 0;
        bool     is_reg        = false;
        bool     is_mmap       = false;
        bool     is_host_alloc = false;
    };

    bool grow_arena(size_t arena_bytes) {
        void* ptr = nullptr;
        bool is_reg = false;
        bool is_mmap = false;
        bool is_host_alloc = false;

#if !defined(_WIN32)
        void* mp = ::mmap(nullptr, arena_bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mp != MAP_FAILED && mp != nullptr) {
#ifdef MADV_NOHUGEPAGE
            (void)::madvise(mp, arena_bytes, MADV_NOHUGEPAGE);
#endif
            if (numa_node_ >= 0 && numa_node_ < 64) {
                unsigned long nodemask = 1UL << numa_node_;
                long mbr = ::syscall(SYS_mbind, mp, arena_bytes, 2 /*MPOL_BIND*/, &nodemask, 64UL, 0UL);
                if (mbr != 0 && !warned_mbind_) {
                    warned_mbind_ = true;
                    std::fprintf(stderr, "[nc-park-arena] WARN: mbind(node=%d, %zu MiB) failed (errno=%d)\n",
                                 numa_node_, static_cast<size_t>(arena_bytes / (1024u * 1024u)), errno);
                }
            }
            volatile uint8_t* vp = static_cast<volatile uint8_t*>(mp);
            for (size_t off = 0; off < arena_bytes; off += 4096u) {
                vp[off] = 0u;
            }
            if (cudaHostRegister(mp, arena_bytes, cudaHostRegisterDefault) == cudaSuccess) {
                ptr = mp;
                is_reg = true;
                is_mmap = true;
            } else {
                (void)cudaGetLastError();
                ::munmap(mp, arena_bytes);
            }
        }
#endif
        if (!ptr) {
            if (cudaHostAlloc(&ptr, arena_bytes, cudaHostAllocDefault) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            is_host_alloc = true;
        }

        uint8_t* base = static_cast<uint8_t*>(ptr);
        const uint32_t aid = static_cast<uint32_t>(owned_.size());
        owned_.push_back({base, arena_bytes, is_reg, is_mmap, is_host_alloc});
        total_bytes_ += arena_bytes;

        const size_t n_sub = arena_bytes / chunk_bytes_;
        free_list_.reserve(free_list_.size() + n_sub);
        for (size_t i = n_sub; i > 0; --i) {
            free_list_.push_back({base + (i - 1) * chunk_bytes_, aid});
        }
        return true;
    }

    size_t chunk_bytes_  = kSubChunkBytes;
    size_t arena_bytes_  = kDefaultArenaMiB * 1024ULL * 1024ULL;
    int    numa_node_    = -1;
    bool   warned_mbind_ = false;
    struct FreeChunk {
        uint8_t* ptr      = nullptr;
        uint32_t arena_id = 0xFFFFFFFFu;
    };
    std::vector<ArenaRec> owned_;
    std::vector<FreeChunk> free_list_;
    size_t total_bytes_  = 0;
    size_t used_bytes_   = 0;
};

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    // Snapshot current KV+GDP state at cur_pos() into the prefix checkpoint ring (up to 6).
    // When pinned=true, marks this checkpoint as the protected [SYS+TOOLS] prefix so rolling turns keep it.
    bool save_prefix_checkpoint(bool pinned = false);

    // Mark the current request as stateless/no-park (X-No-Park: 1) so it won't overwrite parked sessions.
    void set_no_park(bool v);

    // Spill active conversation (if >= spill_min_tokens) and all in-RAM parked_convs to Tier-2 SSD.
    // Returns number of snapshots spilled.
    int spill_all_parked();

    // Optional elastic prefill-only scratch borrow (STRATA_NC_PF_BORROW=1): temporarily borrows
    // tail elastic expert chunks for 2x8 waterfill banks during large cold prefills (>= 4096 tok).
    bool ensure_kv_capacity(int need_tokens, std::string& err);
    bool begin_prefill_borrow(int uncached_tokens);
    void end_prefill_borrow();

    // Item V1: Zero-malloc layer-streaming P100 GPU Pixtral ViT encoder (0 B permanent VRAM for P<=4500).
    // Uses idle prefill scratch buffers on GPU 0 between requests; optional transient VMM borrow for P>4500.
    bool encode_image_gpu(const std::string& mmproj_path,
                          const float* h_inp_chw,
                          int n_px, int n_py,
                          int prec_mode,  // 0=fp32acc, 1=hybrid, 2=fp32
                          std::vector<uint16_t>& out_bf16,
                          int& out_nx, int& out_ny,
                          std::string& err);

    // Reuse the longest matching KV+GDP prefix for `token_ids[0..prompt_len)` (always leaving >= 1
    // token to evaluate for logits). Restores GDP state from a checkpoint if needed, or resets to 0.
    // Returns the number of reused prefix tokens P in [0, max(0, prompt_len - 1)].
    int reuse_prefix(const int* token_ids, int prompt_len, std::string& err);

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err,
                        bool sync_end = true);

    // Process a batch of pre-projected BF16 embeddings (T * config().dim uint16_t elements, e.g. from
    // an external vision projector) without touching the token embedding table.
    bool forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err);

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                         int stop_at_id = -1);
    bool step_mtp_sampled(int last_token, int depth, const NcSampleParams& sp,
                          std::mt19937_64& rng, std::vector<int>& out_tokens, std::string& err,
                          std::vector<NcTokenConf>* out_confs = nullptr, int stop_at_id = -1);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void set_suffix_shadow_codec(const NcShadowCodec& codec);
    void set_suffix_prompt_len(size_t prompt_len);

    void reset_stats() { stats_.reset(); }
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }
    int max_chunk() const { return opts_.max_chunk; }

private:
    bool step_tree_greedy(int last_token, std::vector<int>& out_tokens, std::string& err);
    bool step_tree_sampled(int last_token, const NcSampleParams& sp,
                           std::mt19937_64& rng, std::vector<int>& out_tokens, std::string& err,
                           std::vector<NcTokenConf>* out_confs);

    bool forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err,
                            bool sync_end = true);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    std::vector<int> active_tokens_;
};

// Round 8 Patch 8C: pure EV-calibration & asymmetric Sequoia node-cost helpers.
// Strictly decoupled from 1C exact set-match verification (KL=0.0000 always).
struct NcTreeEvParams {
    float t_base = 18.4f;
    float t_seq = 2.05f;
    float t_sib = 1.65f;
    float t_root_sib = 1.65f;
    float t_b2 = 1.65f;
    float t_r3 = 2.05f;
    float spec_prob_max_p1 = 0.70f;
    float spec_prob_dt = 1.0f;
    float d4_p = 0.45f;
    float ema_hit = 0.55f;
    float node_scale = 1.0f;
    float prune_slack = 0.80f;
    bool  hit_adapt = false;
    bool  prune_draft = true;
    bool  spec_prob_on = false;
    bool  is_sampled = false;
    // Round 11 Patch 11A: confidence-switched 1C topology (active when TEMP_SCALE=1 && SPEC_PROB=1).
    bool  conf_switch = false;
    float conf_hi = 0.72f;
    float conf_lo = 0.45f;
    float conf_c2_p = 0.22f;
    float conf_d4_p = 0.35f;
    float conf_d5_p = 0.45f;

    // 2 = high-conf pure B=1 chain [0->c1->g10->t3->t4->t5] (no B=2 call)
    // 1 = mid-conf B=2 binary tree [c1->g10, c2->g20]
    // 0 = low-conf width-3 root [0->{c1,c2,c3}] (0 extra blk.40 draft calls!)
    // -1 = disabled
    int conf_regime(float p1) const noexcept {
        if (!conf_switch) return -1;
        if (p1 >= conf_hi) return 2;
        if (p1 >= conf_lo) return 1;
        return 0;
    }

    float eff_t_node() const noexcept {
        const float h = (ema_hit < 0.0f) ? 0.0f : ((ema_hit > 1.0f) ? 1.0f : ema_hit);
        return (1.87f + 3.47f * (1.0f - h)) * node_scale;
    }
    float est_p_min(float p1, int parent_ci, int depth, bool is_sib) const noexcept {
        const float c1_cost = node_cost(0, 1, false);
        const float denom = t_base + c1_cost;
        if (denom <= 0.0f) return 0.0f;
        const float cur_rate = (1.0f + cal_p(p1)) / denom;
        return cur_rate * node_cost(parent_ci, depth, is_sib);
    }
    bool should_draft(double ev_p, float base_gate, float p1, int parent_ci, int depth, bool is_sib) const noexcept {
        if (ev_p < (double)base_gate) return false;
        if (!prune_draft) return true;
        return ev_p >= (double)(est_p_min(p1, parent_ci, depth, is_sib) * prune_slack);
    }
    float p_min_hit() const noexcept {
        const float p = 0.089f * eff_t_node();
        return (p < 0.12f) ? 0.12f : ((p > 0.55f) ? 0.55f : p);
    }
    bool uncertain_sp(float p1) const noexcept {
        return spec_prob_on && is_sampled && p1 < spec_prob_max_p1;
    }
    float cal_p(float p) const noexcept {
        if (!spec_prob_on || !is_sampled || spec_prob_dt == 1.0f || p <= 0.0f) return p;
        return std::pow(p, 1.0f / spec_prob_dt);
    }
    float node_cost(int parent_ci, int depth, bool is_sibling) const noexcept {
        if (hit_adapt) {
            const float tn = eff_t_node();
            if (parent_ci == 0 && is_sibling) return tn * 0.92f;
            if (is_sibling) return tn * 0.95f;
            if (depth >= 3) return tn * 1.08f;
            return tn;
        }
        if (parent_ci == 0 && is_sibling) return t_root_sib;
        if (is_sibling) return t_b2;
        if (depth >= 3) return t_r3;
        return t_seq;
    }
};

// Round 8 Patch 8A helper: normalize blk.40 (MTP) eprof counts to trunk_mean * mtp_weight.
bool nc_compute_mtp_gp_norm_counts(int n_trunk, int n_exp, const uint64_t* eprof_counts,
                                   float mtp_weight, std::vector<uint64_t>& out_norm,
                                   uint64_t& out_raw_sum, uint64_t& out_norm_sum,
                                   double& out_trunk_mean);

// Round 9 Patch 9D: rolling 32-step hit% tracker with hysteresis for adaptive GlobalPool cold-ramp.
struct NcGpHitTracker {
    static constexpr int WIN = 32;
    uint32_t win_h[WIN] = {};
    uint32_t win_m[WIN] = {};
    uint64_t sum_h = 0;
    uint64_t sum_m = 0;
    uint32_t pos = 0;
    uint32_t count = 0;
    bool     ramp_active = false;

    void reset() {
        for (int i = 0; i < WIN; ++i) { win_h[i] = 0; win_m[i] = 0; }
        sum_h = 0; sum_m = 0; pos = 0; count = 0; ramp_active = false;
    }
    float rolling_hit() const {
        const uint64_t tot = sum_h + sum_m;
        return (tot > 0) ? (float)((double)sum_h / (double)tot) : 1.0f;
    }
    void record_step(uint32_t hits, uint32_t misses, bool enabled, float lo, float hi) {
        if (hits == 0 && misses == 0) return;
        if (count == WIN) { sum_h -= win_h[pos]; sum_m -= win_m[pos]; }
        else { ++count; }
        win_h[pos] = hits;
        win_m[pos] = misses;
        sum_h += hits;
        sum_m += misses;
        pos = (pos + 1u) % (uint32_t)WIN;
        if (!enabled) { ramp_active = false; return; }
        const float r = rolling_hit();
        if (!ramp_active && r < lo) ramp_active = true;
        else if (ramp_active && r >= hi) ramp_active = false;
    }
    int effective_swaps_round(int base_swaps, bool enabled, int ramp_swaps) const {
        if (base_swaps <= 0) return 0; // explicit SWAPS_ROUND=0 kill-switch respected
        return (enabled && ramp_active && ramp_swaps > base_swaps) ? ramp_swaps : base_swaps;
    }
    float min_cand_heat(bool enabled) const {
        return (enabled && ramp_active) ? 1.2f : 2.0f;
    }
};

// Select up to `budget` candidate indices ordered fairly by rotating distance from `cursor`.
void nc_gp_select_fair_cands(const std::vector<int>& cand_layer_idxs, int n_layers,
                             size_t& cursor, int budget, std::vector<int>& out_order);

// Round 10 Patch 10C unit test hook: verifies active-only DoorbellWorker parks cleanly (~0% idle CPU, 0 lost wakeups).
bool nc_test_active_doorbell(int idle_ms, double& out_idle_cpu_pct, double& out_wake_us, int& out_jobs_ok);

// Round 9 Patch 9D unit test hook: verifies gp_pick_victim ignores owner->promo_in_flight while protecting gs.in_flight.
bool nc_test_gp_victim_promo_flag(bool& out_owner_busy_picked, bool& out_slab_inflight_skipped);

// Round 8 Patch 8B unit test hook: runs the real batched GP warm-load copy/commit/margin loop on GPU.
bool nc_test_gp_warm_load_batch(int dev_id, int warm_k, int min_hits, float margin,
                                int n_cold_cands, int n_hot_victims, bool w2_col_layout,
                                bool pinned, int& out_promoted, int& out_hot_evicted,
                                int& out_inflight_left, int& out_byte_errors);

}  // namespace strata::nemochonk
