#pragma once

#include "poddavki_game.h"
#include <chrono>

namespace poddavki {

struct TTEntry {
    uint64_t hash;
    int32_t  score;
    int8_t   depth;
    uint8_t  flag; // 0: exact, 1: lowerbound, 2: upperbound
    Move     best_move;
};

class TranspositionTable {
public:
    explicit TranspositionTable(size_t size_mb = 16);
    void clear();
    bool probe(uint64_t hash, int depth, int alpha, int beta, int32_t& out_score, Move& out_move) const;
    void store(uint64_t hash, int depth, int32_t score, uint8_t flag, const Move& best_move);

private:
    std::vector<TTEntry> table_;
    size_t mask_;
};

class AlphaBetaAI {
public:
    AlphaBetaAI(int max_depth = 8, int time_limit_ms = 500);

    Move search(Game& game);
    int32_t evaluate(const Board& board, Side perspective) const;

    void set_max_depth(int d) { max_depth_ = d; }
    void set_time_limit(int ms) { time_limit_ms_ = ms; }

    uint64_t nodes_visited() const { return nodes_visited_; }

private:
    int32_t alpha_beta(Game& game, int depth, int32_t alpha, int32_t beta, Side root_side);
    int32_t quiescence(Game& game, int32_t alpha, int32_t beta, Side root_side);

    int max_depth_;
    int time_limit_ms_;
    uint64_t nodes_visited_;
    std::chrono::steady_clock::time_point start_time_;
    bool time_up_;
    TranspositionTable tt_;
};

} // namespace poddavki
