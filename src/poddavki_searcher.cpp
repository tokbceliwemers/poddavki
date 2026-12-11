#include "poddavki_searcher.h"
#include <iostream>

namespace poddavki {

TournamentSearcher::TournamentSearcher(size_t tt_size)
    : tt(tt_size), tt_mask(tt_size - 1), total_nodes(0),
      root_completed_depth(0), root_best_action(-1), root_best_score(0), search_age(0) {
    clear();
}

void TournamentSearcher::clear() {
    std::memset(static_cast<void*>(tt.data()), 0, tt.size() * sizeof(SearchTTEntry));
    thread_ctx.clear();
    total_nodes = 0;
    root_completed_depth = 0;
    root_best_action = -1;
    root_best_score = 0;
    search_age = 0;
    root_candidates.clear();
}

void TournamentSearcher::reset() {
    thread_ctx.clear();
    total_nodes = 0;
    root_completed_depth = 0;
    root_best_action = -1;
    root_best_score = 0;
    root_candidates.clear();
}

int TournamentSearcher::evaluate_position(const Game& game, int ply) const {
    if (game.is_terminal()) {
        GameResult res = game.result();
        if (res == RESULT_DRAW) return 0;
        Side current_side = game.side_to_move();
        // In Poddavki: player who has no moves WINS!
        if ((res == RESULT_WIN_WHITE && current_side == WHITE) ||
            (res == RESULT_WIN_BLACK && current_side == BLACK)) {
            return 30000 - ply;
        } else {
            return -30000 + ply;
        }
    }

    Side us = game.side_to_move();
    Side them = opponent(us);

    int my_m = popcount32(game.board.men[us]);
    int my_k = popcount32(game.board.kings[us]);
    int opp_m = popcount32(game.board.men[them]);
    int opp_k = popcount32(game.board.kings[them]);
    int my_tot = my_m + my_k;
    int opp_tot = opp_m + opp_k;

    // 1. Material difference: fewer pieces is strongly favored (sacrifice strategy)
    int score = (opp_m - my_m) * 100 + (opp_k - my_k) * 135;

    // 2. Endgame shed urgency: massive bonus for shedding down to <= 3 pieces
    if (my_tot <= 3) {
        score += (4 - my_tot) * 180;
    }
    if (opp_tot <= 3) {
        score -= (4 - opp_tot) * 180;
    }

    // 3. Edge Squares (Flank pieces cannot be jumped laterally)
    // Dark squares on file A: 0, 8, 16, 24
    // Dark squares on file H: 7, 15, 23, 31
    uint32_t edge_mask = bit(0) | bit(8) | bit(16) | bit(24) | bit(7) | bit(15) | bit(23) | bit(31);
    int my_edge = popcount32(game.board.pieces(us) & edge_mask);
    int opp_edge = popcount32(game.board.pieces(them) & edge_mask);
    score += (my_edge - opp_edge) * 15;

    // 4. Back-rank pieces (Ranks 0 for White, 7 for Black prevent opponent kings)
    uint32_t w_back = 0x0000000F; // sq 0..3
    uint32_t b_back = 0xF0000000; // sq 28..31
    int my_back = (us == WHITE) ? popcount32(game.board.men[WHITE] & w_back) : popcount32(game.board.men[BLACK] & b_back);
    int opp_back = (them == WHITE) ? popcount32(game.board.men[WHITE] & w_back) : popcount32(game.board.men[BLACK] & b_back);
    score += (my_back - opp_back) * 20;

    // 5. Great Road (Long diagonal a1-h8)
    uint32_t great_road = bit(0) | bit(5) | bit(10) | bit(15) | bit(16) | bit(21) | bit(26) | bit(31);
    int my_gr = popcount32(game.board.kings[us] & great_road);
    int opp_gr = popcount32(game.board.kings[them] & great_road);
    score += (my_gr - opp_gr) * 25;

    return std::clamp(score, -24000, 24000);
}

void TournamentSearcher::order_moves(
    const Game& /*game*/,
    MoveList& moves,
    int tt_best_act,
    int ply,
    const ThreadContext& ctx,
    int prev_from,
    int prev_to
) {
    if (moves.size() <= 1) return;

    int ply_idx = std::min(ply, MAX_SEARCH_DEPTH - 1);
    int k0 = ctx.killers[ply_idx][0];
    int k1 = ctx.killers[ply_idx][1];
    int cm = (prev_from >= 0 && prev_from < 32 && prev_to >= 0 && prev_to < 32)
             ? ctx.countermoves[prev_from][prev_to] : -1;

    std::array<int, MAX_LEGAL_MOVES> scores;
    for (uint8_t i = 0; i < moves.size(); ++i) {
        int act = moves[i].action_id();
        int s = 0;
        if (act == tt_best_act && tt_best_act >= 0) {
            s = 2000000;
        } else if (moves[i].is_capture()) {
            s = 1000000 + popcount32(moves[i].captured_mask) * 10000;
        } else if (act == k0) {
            s = 500000;
        } else if (act == k1) {
            s = 400000;
        } else if (act == cm) {
            s = 300000;
        } else {
            uint8_t f = moves[i].from_sq;
            uint8_t t = moves[i].to_sq;
            if (f < 32 && t < 32) {
                s = ctx.history[f][t];
            }
        }
        scores[i] = s;
    }

    // Sort moves in descending order of score
    for (uint8_t i = 0; i < moves.size() - 1; ++i) {
        uint8_t best_idx = i;
        for (uint8_t j = i + 1; j < moves.size(); ++j) {
            if (scores[j] > scores[best_idx]) {
                best_idx = j;
            }
        }
        if (best_idx != i) {
            std::swap(moves[i], moves[best_idx]);
            std::swap(scores[i], scores[best_idx]);
        }
    }
}

int TournamentSearcher::qsearch(
    Game& game,
    int alpha,
    int beta,
    const std::chrono::steady_clock::time_point& end_time,
    bool& timeout,
    int ply,
    ThreadContext& ctx,
    const int* stop_flag
) {
    ctx.nodes++;
    if ((ctx.nodes & 511) == 0) {
        if ((stop_flag && *stop_flag != 0) || std::chrono::steady_clock::now() >= end_time) {
            timeout = true;
            return 0;
        }
    }

    if (game.is_terminal() || ply >= MAX_SEARCH_DEPTH - 2) {
        return evaluate_position(game, ply);
    }

    MoveList moves;
    game.get_legal_moves(moves);
    if (moves.empty()) {
        // Player to move has no moves -> WINS in Poddavki!
        return 30000 - ply;
    }

    bool has_captures = moves[0].is_capture();
    if (!has_captures) {
        // Quiet position: stand-pat evaluation
        int stand_pat = evaluate_position(game, ply);
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;
        return alpha;
    }

    // Mandatory captures: search all capture options
    for (uint8_t i = 0; i < moves.size(); ++i) {
        game.apply_move(moves[i]);
        int val = -qsearch(game, -beta, -alpha, end_time, timeout, ply + 1, ctx, stop_flag);
        game.undo();

        if (timeout) return 0;
        if (val >= beta) return beta;
        if (val > alpha) alpha = val;
    }

    return alpha;
}

int TournamentSearcher::pvs(
    Game& game,
    int depth,
    int alpha,
    int beta,
    const std::chrono::steady_clock::time_point& end_time,
    bool& timeout,
    int ply,
    ThreadContext& ctx,
    const int* stop_flag,
    int prev_from,
    int prev_to
) {
    if (ply < MAX_SEARCH_DEPTH) ctx.pv_length[ply] = 0;

    ctx.nodes++;
    if ((ctx.nodes & 511) == 0) {
        if ((stop_flag && *stop_flag != 0) || std::chrono::steady_clock::now() >= end_time) {
            timeout = true;
            return 0;
        }
    }

    // Three-fold repetition detection
    if (ply > 0 && game.is_threefold_repetition()) {
        return 0;
    }

    if (depth <= 0 || game.is_terminal() || ply >= MAX_SEARCH_DEPTH - 2) {
        return qsearch(game, alpha, beta, end_time, timeout, ply, ctx, stop_flag);
    }

    bool is_pv = (beta - alpha) > 1;

    // Transposition Table Probe
    uint64_t h = game.board.zobrist_hash;
    SearchTTEntry& tte = tt[h & tt_mask];
    int16_t tt_score = 0, tt_best_act = -1;
    int8_t tt_depth = 0;
    uint8_t tt_flag = 0;
    uint16_t tt_age = 0;
    bool tt_hit = tte.probe(h, tt_score, tt_best_act, tt_depth, tt_flag, tt_age);

    if (tt_hit && !is_pv && ply > 0 && tt_depth >= depth) {
        int s = score_from_tt(tt_score, ply);
        if (tt_flag == 0) return s;                // EXACT
        if (tt_flag == 1 && s >= beta) return s;   // LOWERBOUND (beta cutoff)
        if (tt_flag == 2 && s <= alpha) return s;  // UPPERBOUND (alpha fail-low)
    }

    MoveList moves;
    game.get_legal_moves(moves);
    if (moves.empty()) {
        // Current player has NO moves -> Current player WINS in Poddavki!
        return 30000 - ply;
    }

    bool has_captures = moves[0].is_capture();

    // Reverse Futility Pruning for non-capture positions
    if (!is_pv && !has_captures && ply > 0 && depth <= 3) {
        int static_eval = evaluate_position(game, ply);
        if (static_eval - depth * 120 >= beta) {
            return static_eval - depth * 120;
        }
    }

    order_moves(game, moves, tt_best_act, ply, ctx, prev_from, prev_to);

    int best_score = -999999;
    int best_act = -1;
    uint8_t tt_save_flag = 2; // Default to UPPERBOUND (fail-low)

    for (uint8_t i = 0; i < moves.size(); ++i) {
        Move m = moves[i];
        int act = m.action_id();

        game.apply_move(m);

        int score = 0;
        if (i == 0) {
            // PV Search: first move with full window
            score = -pvs(game, depth - 1, -beta, -alpha, end_time, timeout, ply + 1, ctx, stop_flag, m.from_sq, m.to_sq);
        } else {
            // Late Move Reductions (LMR) for quiet moves deep in the list
            int new_depth = depth - 1;
            if (i >= 3 && depth >= 3 && !m.is_capture()) {
                new_depth = depth - 2;
            }

            // Scout search with null window
            score = -pvs(game, new_depth, -alpha - 1, -alpha, end_time, timeout, ply + 1, ctx, stop_flag, m.from_sq, m.to_sq);

            // Re-search with full window if failed high
            if (!timeout && score > alpha && (score < beta || new_depth < depth - 1)) {
                score = -pvs(game, depth - 1, -beta, -alpha, end_time, timeout, ply + 1, ctx, stop_flag, m.from_sq, m.to_sq);
            }
        }

        game.undo();

        if (timeout) return 0;

        if (score > best_score) {
            best_score = score;
            best_act = act;
        }

        if (score > alpha) {
            alpha = score;
            tt_save_flag = 0; // EXACT score

            // Update PV table
            if (ply < MAX_SEARCH_DEPTH) {
                ctx.pv_table[ply][ply] = act;
                int next_len = (ply + 1 < MAX_SEARCH_DEPTH) ? ctx.pv_length[ply + 1] : 0;
                for (int j = 0; j < next_len && ply + 1 + j < MAX_SEARCH_DEPTH; ++j) {
                    ctx.pv_table[ply][ply + 1 + j] = ctx.pv_table[ply + 1][ply + 1 + j];
                }
                ctx.pv_length[ply] = std::min(MAX_SEARCH_DEPTH - ply, 1 + next_len);
            }
        }

        if (score >= beta) {
            // Beta cutoff
            if (!m.is_capture()) {
                int ply_idx = std::min(ply, MAX_SEARCH_DEPTH - 1);
                ctx.killers[ply_idx][1] = ctx.killers[ply_idx][0];
                ctx.killers[ply_idx][0] = act;

                if (prev_from >= 0 && prev_from < 32 && prev_to >= 0 && prev_to < 32) {
                    ctx.countermoves[prev_from][prev_to] = act;
                }

                uint8_t f = m.from_sq;
                uint8_t t = m.to_sq;
                if (f < 32 && t < 32) {
                    ctx.history[f][t] = std::min(100000, ctx.history[f][t] + depth * depth);
                }
            }

            tte.save(h, score_to_tt(score, ply), act, static_cast<int8_t>(depth), 1, search_age);
            return score;
        }
    }

    tte.save(h, score_to_tt(best_score, ply), best_act, static_cast<int8_t>(depth), tt_save_flag, search_age);
    return best_score;
}

int TournamentSearcher::search_depth_step(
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
) {
    auto start_time = std::chrono::steady_clock::now();
    auto end_time = start_time + std::chrono::milliseconds(time_limit_ms);

    MoveList legal_moves;
    root_game.get_legal_moves(legal_moves);
    if (legal_moves.empty()) {
        if (out_cand_count) *out_cand_count = 0;
        if (out_pv_len) *out_pv_len = 0;
        return -1;
    }

    if (depth <= 1) {
        search_age++;
    }

    // Single-move shortcut
    if (legal_moves.size() == 1) {
        int act = legal_moves[0].action_id();
        root_best_action = act;
        root_best_score = 0;
        root_completed_depth = depth;

        if (out_score) *out_score = 0;
        if (out_nodes) *out_nodes = 1;
        if (out_pv) out_pv[0] = act;
        if (out_pv_len) *out_pv_len = 1;
        if (out_cand_actions) out_cand_actions[0] = act;
        if (out_cand_scores) out_cand_scores[0] = 0;
        if (out_cand_count) *out_cand_count = 1;
        return act;
    }

    // Order root moves
    order_moves(root_game, legal_moves, root_best_action, 0, thread_ctx, -1, -1);

    bool timeout = false;
    int alpha = -999999;
    int beta  = +999999;

    // Aspiration Windows for depth >= 4
    if (depth >= 4 && root_completed_depth >= 1) {
        int delta = 100;
        alpha = std::max(-999999, root_best_score - delta);
        beta  = std::min(999999, root_best_score + delta);
    }

    int best_score = -999999;
    int best_act = -1;
    root_candidates.clear();

    for (uint8_t i = 0; i < legal_moves.size(); ++i) {
        Move m = legal_moves[i];
        int act = m.action_id();

        root_game.apply_move(m);

        int score = 0;
        if (i == 0) {
            score = -pvs(root_game, depth - 1, -beta, -alpha, end_time, timeout, 1, thread_ctx, stop_flag, m.from_sq, m.to_sq);
        } else {
            // Scout search
            score = -pvs(root_game, depth - 1, -alpha - 1, -alpha, end_time, timeout, 1, thread_ctx, stop_flag, m.from_sq, m.to_sq);
            if (!timeout && score > alpha && score < beta) {
                score = -pvs(root_game, depth - 1, -beta, -alpha, end_time, timeout, 1, thread_ctx, stop_flag, m.from_sq, m.to_sq);
            }
        }

        root_game.undo();

        if (timeout) break;

        // Record root candidate
        CandidateMove cand;
        cand.action_id = act;
        cand.score = score;
        cand.from_sq = m.from_sq;
        cand.to_sq = m.to_sq;
        cand.is_capture = m.is_capture();
        root_candidates.push_back(cand);

        if (score > best_score) {
            best_score = score;
            best_act = act;
        }

        if (score > alpha) {
            alpha = score;
            thread_ctx.pv_table[0][0] = act;
            int next_len = thread_ctx.pv_length[1];
            for (int j = 0; j < next_len && 1 + j < MAX_SEARCH_DEPTH; ++j) {
                thread_ctx.pv_table[0][1 + j] = thread_ctx.pv_table[1][1 + j];
            }
            thread_ctx.pv_length[0] = std::min(MAX_SEARCH_DEPTH, 1 + next_len);
        }
    }

    if (!timeout && best_act >= 0) {
        root_best_action = best_act;
        root_best_score = best_score;
        root_completed_depth = depth;
    }

    // Sort candidates descending by score
    std::sort(root_candidates.begin(), root_candidates.end(), [](const CandidateMove& a, const CandidateMove& b) {
        return a.score > b.score;
    });

    total_nodes += thread_ctx.nodes;

    if (out_score) *out_score = root_best_score;
    if (out_nodes) *out_nodes = total_nodes;

    int pv_len = thread_ctx.pv_length[0];
    if (out_pv && out_pv_len) {
        *out_pv_len = pv_len;
        for (int i = 0; i < pv_len && i < 64; ++i) {
            out_pv[i] = thread_ctx.pv_table[0][i];
        }
    }

    if (out_cand_actions && out_cand_scores && out_cand_count) {
        int count = std::min(static_cast<int>(root_candidates.size()), 4);
        *out_cand_count = count;
        for (int i = 0; i < count; ++i) {
            out_cand_actions[i] = root_candidates[i].action_id;
            out_cand_scores[i] = root_candidates[i].score;
        }
    }

    return root_best_action;
}

int TournamentSearcher::search(Game& root_game, int max_depth, int time_limit_ms) {
    reset();
    int best_act = -1;
    for (int d = 1; d <= max_depth; ++d) {
        int act = search_depth_step(root_game, d, time_limit_ms, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        if (act >= 0) best_act = act;
    }
    return best_act;
}

TournamentSearcher& get_global_searcher() {
    static TournamentSearcher searcher;
    return searcher;
}

} // namespace poddavki
