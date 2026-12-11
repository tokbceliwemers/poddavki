#include "poddavki_movegen.h"
#include <iomanip>

namespace poddavki {

namespace {

inline bool man_can_capture(uint8_t sq, uint32_t captured_mask, uint32_t current_occ, uint32_t opp_pieces) {
    for (int d = 0; d < 4; ++d) {
        int8_t over = g_step[sq][d];
        int8_t land = g_jump[sq][d];
        if (over != -1 && land != -1) {
            if ((opp_pieces & bit(over)) && !(captured_mask & bit(over))) {
                if (!(current_occ & bit(land))) {
                    return true;
                }
            }
        }
    }
    return false;
}

inline bool king_can_capture(uint8_t sq, uint32_t captured_mask, uint32_t current_occ, uint32_t opp_pieces) {
    for (int d = 0; d < 4; ++d) {
        const Ray& ray = g_ray[sq][d];
        for (int i = 0; i < ray.count; ++i) {
            uint8_t s = static_cast<uint8_t>(ray.squares[i]);
            if (current_occ & bit(s)) {
                // First piece encountered
                if ((opp_pieces & bit(s)) && !(captured_mask & bit(s))) {
                    // Check if at least one square beyond is free
                    if (i + 1 < ray.count) {
                        uint8_t next_sq = static_cast<uint8_t>(ray.squares[i + 1]);
                        if (!(current_occ & bit(next_sq))) {
                            return true;
                        }
                    }
                }
                break; // Hit an obstacle
            }
        }
    }
    return false;
}

void search_king_captures(
    uint8_t start_sq,
    uint8_t curr_sq,
    uint32_t captured_mask,
    uint32_t current_occ,
    uint32_t opp_pieces,
    uint8_t* path,
    uint8_t path_len,
    bool promoted,
    MoveList& out_moves
) {
    for (int d = 0; d < 4; ++d) {
        const Ray& ray = g_ray[curr_sq][d];
        for (int i = 0; i < ray.count; ++i) {
            uint8_t s = static_cast<uint8_t>(ray.squares[i]);
            if (current_occ & bit(s)) {
                // Encountered obstacle
                if ((opp_pieces & bit(s)) && !(captured_mask & bit(s))) {
                    uint8_t victim = s;
                    uint32_t next_mask = captured_mask | bit(victim);

                    // Check all landing squares beyond victim
                    for (int j = i + 1; j < ray.count; ++j) {
                        uint8_t land = static_cast<uint8_t>(ray.squares[j]);
                        if (current_occ & bit(land)) {
                            break; // Blocked by piece
                        }

                        path[path_len] = land;

                        if (king_can_capture(land, next_mask, current_occ, opp_pieces)) {
                            search_king_captures(
                                start_sq, land, next_mask, current_occ, opp_pieces,
                                path, path_len + 1, promoted, out_moves
                            );
                        } else {
                            Move m;
                            m.from_sq = start_sq;
                            m.to_sq = land;
                            m.captured_mask = next_mask;
                            m.promoted = promoted;
                            m.path_len = path_len + 1;
                            for (uint8_t p = 0; p < m.path_len; ++p) {
                                m.path[p] = path[p];
                            }
                            out_moves.add(m);
                        }
                    }
                }
                break; // King cannot jump over multiple pieces on the same ray
            }
        }
    }
}

void search_man_captures(
    uint8_t start_sq,
    uint8_t curr_sq,
    Side side,
    uint32_t captured_mask,
    uint32_t current_occ,
    uint32_t opp_pieces,
    uint8_t* path,
    uint8_t path_len,
    MoveList& out_moves
) {
    for (int d = 0; d < 4; ++d) {
        int8_t over = g_step[curr_sq][d];
        int8_t land = g_jump[curr_sq][d];
        if (over != -1 && land != -1) {
            if ((opp_pieces & bit(over)) && !(captured_mask & bit(over))) {
                if (!(current_occ & bit(land))) {
                    uint32_t next_mask = captured_mask | bit(over);
                    path[path_len] = static_cast<uint8_t>(land);

                    // Check Russian Draughts king promotion rule during jump
                    bool hit_promotion = (side == WHITE && land >= 28) || (side == BLACK && land <= 3);

                    if (hit_promotion) {
                        if (king_can_capture(static_cast<uint8_t>(land), next_mask, current_occ, opp_pieces)) {
                            // Promotes and MUST continue as a king!
                            search_king_captures(
                                start_sq, static_cast<uint8_t>(land), next_mask, current_occ, opp_pieces,
                                path, path_len + 1, true, out_moves
                            );
                        } else {
                            // Promotes and stops on promotion rank as king
                            Move m;
                            m.from_sq = start_sq;
                            m.to_sq = static_cast<uint8_t>(land);
                            m.captured_mask = next_mask;
                            m.promoted = true;
                            m.path_len = path_len + 1;
                            for (uint8_t p = 0; p < m.path_len; ++p) {
                                m.path[p] = path[p];
                            }
                            out_moves.add(m);
                        }
                    } else {
                        if (man_can_capture(static_cast<uint8_t>(land), next_mask, current_occ, opp_pieces)) {
                            search_man_captures(
                                start_sq, static_cast<uint8_t>(land), side, next_mask, current_occ, opp_pieces,
                                path, path_len + 1, out_moves
                            );
                        } else {
                            Move m;
                            m.from_sq = start_sq;
                            m.to_sq = static_cast<uint8_t>(land);
                            m.captured_mask = next_mask;
                            m.promoted = false;
                            m.path_len = path_len + 1;
                            for (uint8_t p = 0; p < m.path_len; ++p) {
                                m.path[p] = path[p];
                            }
                            out_moves.add(m);
                        }
                    }
                }
            }
        }
    }
}

} // anonymous namespace

bool has_any_capture(const Board& board) {
    Side side = board.side_to_move;
    Side opp = opponent(side);
    uint32_t opp_pieces = board.pieces(opp);
    uint32_t all_pieces = board.all_pieces();

    uint32_t my_men = board.men[side];
    while (my_men) {
        uint8_t sq = static_cast<uint8_t>(ctz32(my_men));
        uint32_t current_occ = all_pieces & ~bit(sq);
        if (man_can_capture(sq, 0, current_occ, opp_pieces)) {
            return true;
        }
        my_men &= my_men - 1;
    }

    uint32_t my_kings = board.kings[side];
    while (my_kings) {
        uint8_t sq = static_cast<uint8_t>(ctz32(my_kings));
        uint32_t current_occ = all_pieces & ~bit(sq);
        if (king_can_capture(sq, 0, current_occ, opp_pieces)) {
            return true;
        }
        my_kings &= my_kings - 1;
    }

    return false;
}

void generate_legal_moves(const Board& board, MoveList& out_moves) {
    out_moves.clear();
    const Side side = board.side_to_move;
    const Side opp = opponent(side);
    const uint32_t opp_pieces = board.pieces(opp);
    const uint32_t all_pieces = board.all_pieces();

    uint8_t path[14];

    // 1. Search captures for men
    uint32_t my_men = board.men[side];
    while (my_men) {
        uint8_t sq = static_cast<uint8_t>(ctz32(my_men));
        uint32_t current_occ = all_pieces & ~bit(sq);
        if (man_can_capture(sq, 0, current_occ, opp_pieces)) {
            path[0] = sq;
            search_man_captures(sq, sq, side, 0, current_occ, opp_pieces, path, 1, out_moves);
        }
        my_men &= my_men - 1;
    }

    // 2. Search captures for kings
    uint32_t my_kings = board.kings[side];
    while (my_kings) {
        uint8_t sq = static_cast<uint8_t>(ctz32(my_kings));
        uint32_t current_occ = all_pieces & ~bit(sq);
        if (king_can_capture(sq, 0, current_occ, opp_pieces)) {
            path[0] = sq;
            search_king_captures(sq, sq, 0, current_occ, opp_pieces, path, 1, false, out_moves);
        }
        my_kings &= my_kings - 1;
    }

    // If any captures exist, quiet moves are strictly prohibited by Russian draughts rules
    if (!out_moves.empty()) {
        return;
    }

    // 3. No captures -> generate quiet moves
    if (side == WHITE) {
        // White men move UP_LEFT (0) and UP_RIGHT (1)
        my_men = board.men[WHITE];
        while (my_men) {
            uint8_t sq = static_cast<uint8_t>(ctz32(my_men));
            int8_t to0 = g_step[sq][0];
            if (to0 != -1 && !(all_pieces & bit(to0))) {
                out_moves.add(Move(sq, static_cast<uint8_t>(to0), 0, to0 >= 28));
            }
            int8_t to1 = g_step[sq][1];
            if (to1 != -1 && !(all_pieces & bit(to1))) {
                out_moves.add(Move(sq, static_cast<uint8_t>(to1), 0, to1 >= 28));
            }
            my_men &= my_men - 1;
        }
    } else {
        // Black men move DOWN_LEFT (2) and DOWN_RIGHT (3)
        my_men = board.men[BLACK];
        while (my_men) {
            uint8_t sq = static_cast<uint8_t>(ctz32(my_men));
            int8_t to2 = g_step[sq][2];
            if (to2 != -1 && !(all_pieces & bit(to2))) {
                out_moves.add(Move(sq, static_cast<uint8_t>(to2), 0, to2 <= 3));
            }
            int8_t to3 = g_step[sq][3];
            if (to3 != -1 && !(all_pieces & bit(to3))) {
                out_moves.add(Move(sq, static_cast<uint8_t>(to3), 0, to3 <= 3));
            }
            my_men &= my_men - 1;
        }
    }

    // Kings move in all 4 directions along rays
    my_kings = board.kings[side];
    while (my_kings) {
        uint8_t sq = static_cast<uint8_t>(ctz32(my_kings));
        for (int d = 0; d < 4; ++d) {
            const Ray& ray = g_ray[sq][d];
            for (int i = 0; i < ray.count; ++i) {
                uint8_t to = static_cast<uint8_t>(ray.squares[i]);
                if (all_pieces & bit(to)) {
                    break; // Blocked
                }
                out_moves.add(Move(sq, to, 0, false));
            }
        }
        my_kings &= my_kings - 1;
    }
}

bool has_any_legal_move(const Board& board) {
    // 1. If any capture exists, player has a legal move
    if (has_any_capture(board)) {
        return true;
    }

    // 2. Otherwise check for ANY quiet move (instant early exit)
    const Side side = board.side_to_move;
    const uint32_t all_pieces = board.all_pieces();

    if (side == WHITE) {
        uint32_t my_men = board.men[WHITE];
        while (my_men) {
            uint8_t sq = static_cast<uint8_t>(ctz32(my_men));
            int8_t to0 = g_step[sq][0];
            if (to0 != -1 && !(all_pieces & bit(to0))) return true;
            int8_t to1 = g_step[sq][1];
            if (to1 != -1 && !(all_pieces & bit(to1))) return true;
            my_men &= my_men - 1;
        }
    } else {
        uint32_t my_men = board.men[BLACK];
        while (my_men) {
            uint8_t sq = static_cast<uint8_t>(ctz32(my_men));
            int8_t to2 = g_step[sq][2];
            if (to2 != -1 && !(all_pieces & bit(to2))) return true;
            int8_t to3 = g_step[sq][3];
            if (to3 != -1 && !(all_pieces & bit(to3))) return true;
            my_men &= my_men - 1;
        }
    }

    uint32_t my_kings = board.kings[side];
    while (my_kings) {
        uint8_t sq = static_cast<uint8_t>(ctz32(my_kings));
        for (int d = 0; d < 4; ++d) {
            int8_t to = g_step[sq][d];
            if (to != -1 && !(all_pieces & bit(to))) return true;
        }
        my_kings &= my_kings - 1;
    }

    return false;
}

void apply_move(Board& board, const Move& move) {
    Side side = board.side_to_move;
    Side opp = opponent(side);

    // Identify moving piece type
    bool is_king = (board.kings[side] & bit(move.from_sq)) != 0;

    // Remove from origin
    board.remove_piece(move.from_sq);

    // Remove all captured pieces
    if (move.captured_mask) {
        uint32_t cap = move.captured_mask;
        while (cap) {
            uint8_t victim = static_cast<uint8_t>(ctz32(cap));
            board.remove_piece(victim);
            cap &= cap - 1;
        }
    }

    // Place on destination
    PieceType final_type = (is_king || move.promoted) ? PIECE_KING : PIECE_MAN;
    board.set_piece(side, final_type, move.to_sq);

    // Update clocks
    if (move.is_capture() || final_type == PIECE_MAN) {
        board.halfmove_clock = 0;
    } else {
        board.halfmove_clock++;
    }
    board.ply_count++;

    // Switch side
    board.side_to_move = opp;
    board.zobrist_hash ^= g_zobrist_side;
}

uint64_t perft(Board& board, int depth) {
    if (depth <= 0) return 1ULL;

    MoveList moves;
    generate_legal_moves(board, moves);

    if (depth == 1) return moves.size();

    if (depth == 2) {
        uint64_t total = 0;
        for (int i = 0; i < moves.size(); ++i) {
            Board copy = board;
            apply_move(copy, moves[i]);
            MoveList next_moves;
            generate_legal_moves(copy, next_moves);
            total += next_moves.size();
        }
        return total;
    }

    uint64_t total = 0;
    for (int i = 0; i < moves.size(); ++i) {
        Board copy = board;
        apply_move(copy, moves[i]);
        total += perft(copy, depth - 1);
    }
    return total;
}

uint64_t perft_divide(Board& board, int depth, std::ostream& os) {
    if (depth <= 0) return 1ULL;

    MoveList moves;
    generate_legal_moves(board, moves);

    uint64_t total = 0;
    for (int i = 0; i < moves.size(); ++i) {
        Board copy = board;
        apply_move(copy, moves[i]);
        uint64_t sub = (depth > 1) ? perft(copy, depth - 1) : 1ULL;
        total += sub;
        os << moves[i].to_string() << ": " << sub << "\n";
    }
    os << "Total: " << total << "\n";
    return total;
}

} // namespace poddavki
