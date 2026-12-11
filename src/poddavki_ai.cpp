#include "poddavki_ai.h"
#include <algorithm>

namespace poddavki {

// Transposition Table Implementation
TranspositionTable::TranspositionTable(size_t size_mb) {
    size_t count = (size_mb * 1024 * 1024) / sizeof(TTEntry);
    // Round down to power of 2
    size_t size = 1;
    while ((size << 1) <= count) size <<= 1;
    table_.resize(size);
    mask_ = size - 1;
    clear();
}

void TranspositionTable::clear() {
    for (auto& entry : table_) {
        entry.hash = 0;
        entry.score = 0;
        entry.depth = -1;
        entry.flag = 0;
    }
}

bool TranspositionTable::probe(uint64_t hash, int depth, int alpha, int beta, int32_t& out_score, Move& out_move) const {
    const TTEntry& entry = table_[hash & mask_];
    if (entry.hash == hash) {
        out_move = entry.best_move;
        if (entry.depth >= depth) {
            if (entry.flag == 0) { // Exact
                out_score = entry.score;
                return true;
            }
            if (entry.flag == 1 && entry.score <= alpha) { // Upperbound (fail-low)
                out_score = entry.score;
                return true;
            }
            if (entry.flag == 2 && entry.score >= beta) { // Lowerbound (fail-high)
                out_score = entry.score;
                return true;
            }
        }
    }
    return false;
}

void TranspositionTable::store(uint64_t hash, int depth, int32_t score, uint8_t flag, const Move& best_move) {
    TTEntry& entry = table_[hash & mask_];
    if (entry.depth <= depth || entry.hash != hash) {
        entry.hash = hash;
        entry.depth = static_cast<int8_t>(depth);
        entry.score = score;
        entry.flag = flag;
        entry.best_move = best_move;
    }
}

// AlphaBeta AI Implementation
AlphaBetaAI::AlphaBetaAI(int max_depth, int time_limit_ms)
    : max_depth_(max_depth), time_limit_ms_(time_limit_ms),
      nodes_visited_(0), time_up_(false), tt_(16) {}

int32_t AlphaBetaAI::evaluate(const Board& board, Side perspective) const {
    Side opp = opponent(perspective);

    int my_men = popcount32(board.men[perspective]);
    int my_kings = popcount32(board.kings[perspective]);
    int opp_men = popcount32(board.men[opp]);
    int opp_kings = popcount32(board.kings[opp]);

    // In Poddavki, fewer pieces is generally better in endgame/sacrifices
    int32_t score = 0;

    // Piece differential (inverted: fewer pieces = positive score)
    score += (opp_men - my_men) * 100;
    score += (opp_kings - my_kings) * 150;

    // Endgame bonus: when down to very few pieces, huge incentive to shed the rest (symmetric for zero-sum Negamax)
    if (my_men + my_kings <= 3) {
        score += (4 - (my_men + my_kings)) * 200;
    }
    if (opp_men + opp_kings <= 3) {
        score -= (4 - (opp_men + opp_kings)) * 200;
    }

    // King positioning / central control
    // Central squares: 13, 14, 17, 18 (d4, f4, c5, e5)
    uint32_t center_mask = bit(13) | bit(14) | bit(17) | bit(18);
    int my_center = popcount32((board.men[perspective] | board.kings[perspective]) & center_mask);
    int opp_center = popcount32((board.men[opp] | board.kings[opp]) & center_mask);
    score += (my_center - opp_center) * 15;

    return score;
}

Move AlphaBetaAI::search(Game& game) {
    nodes_visited_ = 0;
    time_up_ = false;
    start_time_ = std::chrono::steady_clock::now();

    MoveList legal_moves;
    game.get_legal_moves(legal_moves);
    if (legal_moves.empty()) {
        return Move();
    }
    if (legal_moves.size() == 1) {
        return legal_moves[0];
    }

    Side root_side = game.side_to_move();
    Move best_move = legal_moves[0];

    // Iterative deepening
    for (int depth = 1; depth <= max_depth_; ++depth) {
        int32_t alpha = -1000000;
        int32_t beta  = +1000000;

        Move current_best = best_move;
        int32_t best_score = -1000000;

        // Sort moves: try previous best first
        for (uint8_t i = 0; i < legal_moves.size(); ++i) {
            if (legal_moves[i] == best_move && i > 0) {
                std::swap(legal_moves[0], legal_moves[i]);
                break;
            }
        }

        for (uint8_t i = 0; i < legal_moves.size(); ++i) {
            Game copy = game;
            copy.apply_move(legal_moves[i]);

            int32_t score = -alpha_beta(copy, depth - 1, -beta, -alpha, opponent(root_side));

            if (time_up_) break;

            if (score > best_score) {
                best_score = score;
                current_best = legal_moves[i];
            }
            if (score > alpha) {
                alpha = score;
            }
        }

        if (time_up_) break;

        best_move = current_best;

        // If mate/win found, stop early
        if (best_score >= 90000) break;
    }

    return best_move;
}

int32_t AlphaBetaAI::alpha_beta(Game& game, int depth, int32_t alpha, int32_t beta, Side root_side) {
    nodes_visited_++;

    // Check time every 4096 nodes
    if ((nodes_visited_ & 4095) == 0 && time_limit_ms_ > 0) {
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count();
        if (elapsed >= time_limit_ms_) {
            time_up_ = true;
            return alpha;
        }
    }

    if (game.is_terminal()) {
        GameResult res = game.result();
        if (res == RESULT_DRAW) return 0;
        Side current_side = game.side_to_move();
        // In Poddavki: player with no moves WINS!
        // If current player won, return high score
        if ((res == RESULT_WIN_WHITE && current_side == WHITE) ||
            (res == RESULT_WIN_BLACK && current_side == BLACK)) {
            return 95000 + depth;
        } else {
            return -95000 - depth;
        }
    }

    if (depth <= 0) {
        return quiescence(game, alpha, beta, root_side);
    }

    uint64_t hash = game.board.zobrist_hash;
    int32_t tt_score;
    Move tt_move;
    if (tt_.probe(hash, depth, alpha, beta, tt_score, tt_move)) {
        return tt_score;
    }

    MoveList moves;
    game.get_legal_moves(moves);
    if (moves.empty()) {
        // Player to move has no moves -> WINS in Poddavki!
        return 95000 + depth;
    }

    // Move ordering: put tt_move first, then captures with most captured pieces
    for (int i = 0; i < moves.size(); ++i) {
        for (int j = i + 1; j < moves.size(); ++j) {
            bool j_is_tt = (moves[j] == tt_move);
            bool i_is_tt = (moves[i] == tt_move);
            if (j_is_tt || (!i_is_tt && moves[j].captured_count() > moves[i].captured_count())) {
                std::swap(moves[i], moves[j]);
            }
        }
    }

    int32_t best_score = -1000000;
    Move best_move = moves[0];
    uint8_t flag = 1; // Upper bound

    for (int i = 0; i < moves.size(); ++i) {
        Game copy = game;
        copy.apply_move(moves[i]);

        int32_t score = -alpha_beta(copy, depth - 1, -beta, -alpha, opponent(root_side));

        if (time_up_) return alpha;

        if (score > best_score) {
            best_score = score;
            best_move = moves[i];
        }

        if (score > alpha) {
            alpha = score;
            flag = 0; // Exact
        }

        if (alpha >= beta) {
            flag = 2; // Lower bound
            break;
        }
    }

    tt_.store(hash, depth, best_score, flag, best_move);
    return best_score;
}

int32_t AlphaBetaAI::quiescence(Game& game, int32_t alpha, int32_t beta, Side root_side) {
    nodes_visited_++;

    if (game.is_terminal()) {
        GameResult res = game.result();
        if (res == RESULT_DRAW) return 0;
        Side current_side = game.side_to_move();
        if ((res == RESULT_WIN_WHITE && current_side == WHITE) ||
            (res == RESULT_WIN_BLACK && current_side == BLACK)) {
            return 95000;
        } else {
            return -95000;
        }
    }

    // In Russian Checkers & Poddavki: Captures are strictly mandatory!
    // Standing pat is only legal when the position is quiet (no captures available).
    // If has_any_capture is true, the player CANNOT stand pat and MUST capture!
    if (!has_any_capture(game.board)) {
        return evaluate(game.board, game.side_to_move());
    }

    MoveList moves;
    game.get_legal_moves(moves);
    if (moves.empty()) {
        return 95000;
    }

    for (int i = 0; i < moves.size(); ++i) {
        Game copy = game;
        copy.apply_move(moves[i]);

        int32_t score = -quiescence(copy, -beta, -alpha, opponent(root_side));
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }

    return alpha;
}

} // namespace poddavki
