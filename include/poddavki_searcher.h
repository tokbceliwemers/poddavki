#pragma once

#include "poddavki_game.h"
#include <atomic>
#include <chrono>
#include <vector>
#include <cstring>
#include <algorithm>

namespace poddavki {

// Maximum depth for tactical tree search
constexpr int MAX_SEARCH_DEPTH = 64;

// Exactly 16-byte cache-aligned lockless transposition table entry
// Uses Hyatt / Stockfish XOR trick (key = hash ^ data) for atomic thread-safety
struct alignas(16) SearchTTEntry {
    std::atomic<uint64_t> key{0};   // hash ^ data
    std::atomic<uint64_t> data{0};  // packed: score(16), best_act(16), depth(8), flag(8), age(16)

    SearchTTEntry() = default;

    SearchTTEntry(const SearchTTEntry& o) noexcept
        : key(o.key.load(std::memory_order_relaxed)),
          data(o.data.load(std::memory_order_relaxed)) {}

    SearchTTEntry& operator=(const SearchTTEntry& o) noexcept {
        if (this != &o) {
            key.store(o.key.load(std::memory_order_relaxed), std::memory_order_relaxed);
            data.store(o.data.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        return *this;
    }

    static inline uint64_t pack(int16_t score, int16_t best_act, int8_t depth, uint8_t flag, uint16_t age) {
        return (static_cast<uint64_t>(static_cast<uint16_t>(score))) |
               (static_cast<uint64_t>(static_cast<uint16_t>(best_act)) << 16) |
               (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 32) |
               (static_cast<uint64_t>(flag) << 40) |
               (static_cast<uint64_t>(age) << 48);
    }

    inline bool probe(uint64_t h, int16_t& score, int16_t& best_act, int8_t& depth, uint8_t& flag, uint16_t& age) const {
        if (h == 0) return false;
        uint64_t d = data.load(std::memory_order_acquire);
        uint64_t k = key.load(std::memory_order_acquire);
        if ((k ^ d) != h) return false;
        score = static_cast<int16_t>(d & 0xFFFF);
        best_act = static_cast<int16_t>((d >> 16) & 0xFFFF);
        depth = static_cast<int8_t>((d >> 32) & 0xFF);
        flag = static_cast<uint8_t>((d >> 40) & 0xFF);
        age = static_cast<uint16_t>((d >> 48) & 0xFFFF);
        return true;
    }

    inline void save(uint64_t h, int16_t score, int16_t best_act, int8_t depth, uint8_t flag, uint16_t age) {
        uint64_t d = pack(score, best_act, depth, flag, age);
        data.store(d, std::memory_order_release);
        key.store(h ^ d, std::memory_order_release);
    }
};

static_assert(sizeof(SearchTTEntry) == 16, "SearchTTEntry must be exactly 16 bytes for CPU cache alignment");
static_assert(alignof(SearchTTEntry) == 16, "SearchTTEntry must be 16-byte aligned");

// Per-thread search context for lock-free heuristic tracking
struct alignas(64) ThreadContext {
    int killers[MAX_SEARCH_DEPTH][2];
    int history[32][32];
    int countermoves[32][32];
    int pv_table[MAX_SEARCH_DEPTH][MAX_SEARCH_DEPTH];
    int pv_length[MAX_SEARCH_DEPTH];
    uint64_t nodes;

    void clear() {
        std::memset(killers, -1, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        std::memset(countermoves, -1, sizeof(countermoves));
        std::memset(pv_table, 0, sizeof(pv_table));
        std::memset(pv_length, 0, sizeof(pv_length));
        nodes = 0;
    }
};

// Candidate move telemetry structure
struct CandidateMove {
    int action_id;
    int score;
    int from_sq;
    int to_sq;
    bool is_capture;
};

class TournamentSearcher {
public:
    static constexpr size_t TT_SIZE = 2097152; // 2M entries (32 MB) - fits entirely in CPU L3 cache
    std::vector<SearchTTEntry> tt;
    size_t tt_mask;
    ThreadContext thread_ctx;
    uint64_t total_nodes;

    int root_completed_depth;
    int root_best_action;
    int root_best_score;
    uint16_t search_age;
    std::vector<CandidateMove> root_candidates;

    TournamentSearcher(size_t tt_size = TT_SIZE);

    void clear();
    void reset();

    // Positional evaluation specifically crafted for Russian Poddavki rules:
    // - Fewer pieces is strongly favored (sacrifice strategy)
    // - Pieces with 0 moves (immobile / blocked) are assets (goal is to get blocked)
    // - Edge pieces (files A and H) are protected from lateral captures
    // - Inverted king dynamics (flying kings have mandatory capture vulnerabilities)
    int evaluate_position(const Game& game, int ply = 0) const;

    // Quiescence search resolving all mandatory capture sequences
    int qsearch(
        Game& game,
        int alpha,
        int beta,
        const std::chrono::steady_clock::time_point& end_time,
        bool& timeout,
        int ply,
        ThreadContext& ctx,
        const int* stop_flag = nullptr
    );

    // Principal Variation Search with Aspiration Windows and Move Ordering
    int pvs(
        Game& game,
        int depth,
        int alpha,
        int beta,
        const std::chrono::steady_clock::time_point& end_time,
        bool& timeout,
        int ply,
        ThreadContext& ctx,
        const int* stop_flag = nullptr,
        int prev_from = -1,
        int prev_to = -1
    );

    // Progressive iterative deepening search step:
    // Searches one specific depth iteration, updating PV and top candidate moves
    int search_depth_step(
        Game& root_game,
        int depth,
        int time_limit_ms,
        const int* stop_flag,
        int* out_score,
        uint64_t* out_nodes,
        int* out_pv,
        int* out_pv_len,
        int* out_cand_actions,
        int* out_cand_scores,
        int* out_cand_count
    );

    // Standard complete search (for CLI or standalone bots)
    int search(Game& root_game, int max_depth = 12, int time_limit_ms = 1000);

private:
    static inline int score_to_tt(int s, int ply) {
        if (s > 25000) return std::min(32000, s + ply);
        if (s < -25000) return std::max(-32000, s - ply);
        return std::clamp(s, -25000, 25000);
    }

    static inline int score_from_tt(int s, int ply) {
        if (s > 25000) return s - ply;
        if (s < -25000) return s + ply;
        return s;
    }

    void order_moves(
        const Game& game,
        MoveList& moves,
        int tt_best_act,
        int ply,
        const ThreadContext& ctx,
        int prev_from,
        int prev_to
    );
};

// Global singleton tournament searcher instance
TournamentSearcher& get_global_searcher();

} // namespace poddavki
