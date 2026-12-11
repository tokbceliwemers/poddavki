#include "poddavki_board.h"
#include <sstream>
#include <iomanip>
#include <cctype>
#include <cstring>

namespace poddavki {

namespace {

alignas(64) constexpr uint8_t SQ_TO_CELL[32] = {
     0,  2,  4,  6,
     9, 11, 13, 15,
    16, 18, 20, 22,
    25, 27, 29, 31,
    32, 34, 36, 38,
    41, 43, 45, 47,
    48, 50, 52, 54,
    57, 59, 61, 63
};

alignas(64) constexpr uint8_t SQ_TO_CELL_FLIP[32] = {
    63, 61, 59, 57,
    54, 52, 50, 48,
    47, 45, 43, 41,
    38, 36, 34, 32,
    31, 29, 27, 25,
    22, 20, 18, 16,
    15, 13, 11,  9,
     6,  4,  2,  0
};

alignas(64) constexpr float SQ_TO_ROW_NORM[32] = {
    0.0f, 0.0f, 0.0f, 0.0f,
    1.0f/7.0f, 1.0f/7.0f, 1.0f/7.0f, 1.0f/7.0f,
    2.0f/7.0f, 2.0f/7.0f, 2.0f/7.0f, 2.0f/7.0f,
    3.0f/7.0f, 3.0f/7.0f, 3.0f/7.0f, 3.0f/7.0f,
    4.0f/7.0f, 4.0f/7.0f, 4.0f/7.0f, 4.0f/7.0f,
    5.0f/7.0f, 5.0f/7.0f, 5.0f/7.0f, 5.0f/7.0f,
    6.0f/7.0f, 6.0f/7.0f, 6.0f/7.0f, 6.0f/7.0f,
    1.0f, 1.0f, 1.0f, 1.0f
};

alignas(64) constexpr float SQ_TO_ROW_NORM_FLIP[32] = {
    1.0f, 1.0f, 1.0f, 1.0f,
    6.0f/7.0f, 6.0f/7.0f, 6.0f/7.0f, 6.0f/7.0f,
    5.0f/7.0f, 5.0f/7.0f, 5.0f/7.0f, 5.0f/7.0f,
    4.0f/7.0f, 4.0f/7.0f, 4.0f/7.0f, 4.0f/7.0f,
    3.0f/7.0f, 3.0f/7.0f, 3.0f/7.0f, 3.0f/7.0f,
    2.0f/7.0f, 2.0f/7.0f, 2.0f/7.0f, 2.0f/7.0f,
    1.0f/7.0f, 1.0f/7.0f, 1.0f/7.0f, 1.0f/7.0f,
    0.0f, 0.0f, 0.0f, 0.0f
};

} // anonymous namespace

Board::Board() {
    init_tables();
    reset();
}

void Board::reset() {
    men[WHITE] = WHITE_START_MASK;
    kings[WHITE] = 0;
    men[BLACK] = BLACK_START_MASK;
    kings[BLACK] = 0;
    side_to_move = WHITE;
    halfmove_clock = 0;
    ply_count = 0;
    zobrist_hash = compute_hash();
}

void Board::clear() {
    men[WHITE] = 0;
    kings[WHITE] = 0;
    men[BLACK] = 0;
    kings[BLACK] = 0;
    side_to_move = WHITE;
    halfmove_clock = 0;
    ply_count = 0;
    zobrist_hash = 0;
}

bool Board::piece_at(uint8_t sq, Side& out_side, PieceType& out_type) const {
    uint32_t b = bit(sq);
    if (men[WHITE] & b) {
        out_side = WHITE;
        out_type = PIECE_MAN;
        return true;
    }
    if (kings[WHITE] & b) {
        out_side = WHITE;
        out_type = PIECE_KING;
        return true;
    }
    if (men[BLACK] & b) {
        out_side = BLACK;
        out_type = PIECE_MAN;
        return true;
    }
    if (kings[BLACK] & b) {
        out_side = BLACK;
        out_type = PIECE_KING;
        return true;
    }
    out_type = PIECE_NONE;
    return false;
}

void Board::set_piece(Side side, PieceType type, uint8_t sq) {
    remove_piece(sq);
    uint32_t b = bit(sq);
    if (type == PIECE_MAN) {
        men[side] |= b;
        zobrist_hash ^= g_zobrist_table[side][0][sq];
    } else if (type == PIECE_KING) {
        kings[side] |= b;
        zobrist_hash ^= g_zobrist_table[side][1][sq];
    }
}

void Board::remove_piece(uint8_t sq) {
    Side side;
    PieceType type;
    if (piece_at(sq, side, type)) {
        uint32_t not_b = ~bit(sq);
        if (type == PIECE_MAN) {
            men[side] &= not_b;
            zobrist_hash ^= g_zobrist_table[side][0][sq];
        } else if (type == PIECE_KING) {
            kings[side] &= not_b;
            zobrist_hash ^= g_zobrist_table[side][1][sq];
        }
    }
}

uint64_t Board::compute_hash() const {
    uint64_t h = 0;
    for (int side = 0; side < 2; ++side) {
        uint32_t m = men[side];
        while (m) {
            int sq = ctz32(m);
            h ^= g_zobrist_table[side][0][sq];
            m &= m - 1;
        }
        uint32_t k = kings[side];
        while (k) {
            int sq = ctz32(k);
            h ^= g_zobrist_table[side][1][sq];
            k &= k - 1;
        }
    }
    if (side_to_move == BLACK) {
        h ^= g_zobrist_side;
    }
    return h;
}

std::string Board::to_fen() const {
    std::ostringstream ss;
    ss << (side_to_move == WHITE ? "W:" : "B:");

    // White pieces
    ss << "W";
    bool first = true;
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        if (men[WHITE] & bit(sq)) {
            if (!first) ss << ",";
            ss << (sq + 1);
            first = false;
        } else if (kings[WHITE] & bit(sq)) {
            if (!first) ss << ",";
            ss << "K" << (sq + 1);
            first = false;
        }
    }

    // Black pieces
    ss << ":B";
    first = true;
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        if (men[BLACK] & bit(sq)) {
            if (!first) ss << ",";
            ss << (sq + 1);
            first = false;
        } else if (kings[BLACK] & bit(sq)) {
            if (!first) ss << ",";
            ss << "K" << (sq + 1);
            first = false;
        }
    }

    return ss.str();
}

bool Board::load_fen(const std::string& fen) {
    clear();
    if (fen.empty()) return false;

    size_t i = 0;
    // Turn
    while (i < fen.size() && std::isspace(fen[i])) ++i;
    if (i >= fen.size()) return false;
    char turn_char = std::toupper(fen[i++]);
    if (turn_char == 'W') side_to_move = WHITE;
    else if (turn_char == 'B') side_to_move = BLACK;
    else return false;

    while (i < fen.size() && (fen[i] == ':' || std::isspace(fen[i]))) ++i;

    // Parse sections
    while (i < fen.size()) {
        char color_char = std::toupper(fen[i]);
        Side s;
        if (color_char == 'W') s = WHITE;
        else if (color_char == 'B') s = BLACK;
        else break;
        ++i;

        // Parse piece numbers until ':' or end
        while (i < fen.size() && fen[i] != ':') {
            if (fen[i] == ',' || std::isspace(fen[i])) {
                ++i;
                continue;
            }
            bool is_king = false;
            if (std::toupper(fen[i]) == 'K') {
                is_king = true;
                ++i;
            }
            if (i < fen.size() && std::isdigit(fen[i])) {
                int sq_num = 0;
                while (i < fen.size() && std::isdigit(fen[i])) {
                    sq_num = sq_num * 10 + (fen[i] - '0');
                    ++i;
                }
                if (sq_num >= 1 && sq_num <= 32) {
                    set_piece(s, is_king ? PIECE_KING : PIECE_MAN, static_cast<uint8_t>(sq_num - 1));
                }
            } else {
                ++i;
            }
        }
        while (i < fen.size() && (fen[i] == ':' || std::isspace(static_cast<unsigned char>(fen[i])))) ++i;
    }

    zobrist_hash = compute_hash();
    return true;
}

void Board::render_ascii(std::ostream& os) const {
    os << render_string();
}

std::string Board::render_string() const {
    std::ostringstream ss;
    ss << "  +---+---+---+---+---+---+---+---+\n";
    for (int r = 7; r >= 0; --r) {
        ss << (r + 1) << " |";
        for (int c = 0; c < 8; ++c) {
            if ((r + c) % 2 == 0) {
                // Dark square
                uint8_t sq = static_cast<uint8_t>(r * 4 + c / 2);
                Side side;
                PieceType type;
                if (piece_at(sq, side, type)) {
                    if (side == WHITE) {
                        ss << (type == PIECE_KING ? " W |" : " w |");
                    } else {
                        ss << (type == PIECE_KING ? " B |" : " b |");
                    }
                } else {
                    ss << " . |";
                }
            } else {
                // Light square
                ss << "   |";
            }
        }
        ss << "\n  +---+---+---+---+---+---+---+---+\n";
    }
    ss << "    a   b   c   d   e   f   g   h\n";
    ss << "Turn: " << (side_to_move == WHITE ? "White" : "Black")
       << " | Ply: " << ply_count << "\n";
    return ss.str();
}

void Board::get_observation_8x8(float* out_planes, bool canonical) const {
    // 5 channels:
    // [0]: My men
    // [1]: My kings
    // [2]: Opp men
    // [3]: Opp kings
    // [4]: Turn indicator (1.0 for White, 0.0 for Black, or 1.0 for self)
    std::fill(out_planes, out_planes + 5 * 8 * 8, 0.0f);

    Side my_side = side_to_move;
    Side opp_side = opponent(my_side);
    bool flip = canonical && (side_to_move == BLACK);

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        int r, c;
        if (flip) {
            // Invert perspective: square 31-sq
            uint8_t inv_sq = static_cast<uint8_t>(31 - sq);
            sq_to_coord(inv_sq, r, c);
        } else {
            sq_to_coord(static_cast<uint8_t>(sq), r, c);
        }

        int cell_idx = r * 8 + c;
        uint32_t b = bit(sq);

        if (men[my_side] & b) {
            out_planes[0 * 64 + cell_idx] = 1.0f;
        } else if (kings[my_side] & b) {
            out_planes[1 * 64 + cell_idx] = 1.0f;
        } else if (men[opp_side] & b) {
            out_planes[2 * 64 + cell_idx] = 1.0f;
        } else if (kings[opp_side] & b) {
            out_planes[3 * 64 + cell_idx] = 1.0f;
        }
    }

    // Turn plane: in canonical representation, the active player is ALWAYS self (White = 1.0f)
    float turn_val = canonical ? 1.0f : ((side_to_move == WHITE) ? 1.0f : 0.0f);
    for (int i = 0; i < 64; ++i) {
        out_planes[4 * 64 + i] = turn_val;
    }
}

void Board::get_observation_16x8x8(
    float* out_planes,
    uint32_t prev_my_men,
    uint32_t prev_opp_men,
    uint16_t max_halfmoves,
    bool canonical
) const {
    std::memset(out_planes, 0, 16 * 8 * 8 * sizeof(float));

    Side my_side = side_to_move;
    Side opp_side = opponent(my_side);
    bool flip = canonical && (side_to_move == BLACK);

    uint32_t all_p = all_pieces();
    uint32_t my_p = pieces(my_side);
    uint32_t opp_p = pieces(opp_side);

    // Default T-1 to current if 0
    if (prev_my_men == 0) prev_my_men = men[my_side];
    if (prev_opp_men == 0) prev_opp_men = men[opp_side];

    // Helper: can man capture
    auto can_man_cap = [&](uint8_t sq, uint32_t enemy_p) {
        uint32_t cur_occ = all_p & ~bit(sq);
        for (int d = 0; d < 4; ++d) {
            int8_t over = g_step[sq][d];
            int8_t land = g_jump[sq][d];
            if (over != -1 && land != -1) {
                if ((enemy_p & bit(over)) && !(cur_occ & bit(land))) return true;
            }
        }
        return false;
    };

    // Helper: can king capture
    auto can_king_cap = [&](uint8_t sq, uint32_t enemy_p) {
        uint32_t cur_occ = all_p & ~bit(sq);
        for (int d = 0; d < 4; ++d) {
            const Ray& ray = g_ray[sq][d];
            for (int i = 0; i < ray.count; ++i) {
                uint8_t s = static_cast<uint8_t>(ray.squares[i]);
                if (cur_occ & bit(s)) {
                    if (enemy_p & bit(s)) {
                        if (i + 1 < ray.count) {
                            uint8_t next_sq = static_cast<uint8_t>(ray.squares[i + 1]);
                            if (!(cur_occ & bit(next_sq))) return true;
                        }
                    }
                    break;
                }
            }
        }
        return false;
    };

    // Helper: can man make quiet move
    auto can_man_quiet = [&](uint8_t sq, Side s) {
        int start_d = (s == WHITE) ? 0 : 2;
        int end_d = (s == WHITE) ? 2 : 4;
        for (int d = start_d; d < end_d; ++d) {
            int8_t to = g_step[sq][d];
            if (to != -1 && !(all_p & bit(to))) return true;
        }
        return false;
    };

    // Helper: can king make quiet move
    auto can_king_quiet = [&](uint8_t sq) {
        for (int d = 0; d < 4; ++d) {
            int8_t to = g_step[sq][d];
            if (to != -1 && !(all_p & bit(to))) return true;
        }
        return false;
    };

    // Compute tactical bitmasks
    uint32_t my_caps = 0, opp_caps = 0;
    uint32_t my_trapped = 0, opp_trapped = 0;
    uint32_t my_king_rays = 0, opp_king_rays = 0;

    // My pieces captures & trapped
    uint32_t m = men[my_side];
    while (m) {
        uint8_t sq = static_cast<uint8_t>(ctz32(m));
        bool c = can_man_cap(sq, opp_p);
        if (c) my_caps |= bit(sq);
        if (!c && !can_man_quiet(sq, my_side)) my_trapped |= bit(sq);
        m &= m - 1;
    }
    uint32_t k = kings[my_side];
    while (k) {
        uint8_t sq = static_cast<uint8_t>(ctz32(k));
        bool c = can_king_cap(sq, opp_p);
        if (c) my_caps |= bit(sq);
        if (!c && !can_king_quiet(sq)) my_trapped |= bit(sq);
        // Rays
        for (int d = 0; d < 4; ++d) {
            const Ray& ray = g_ray[sq][d];
            for (int i = 0; i < ray.count; ++i) {
                uint8_t to = static_cast<uint8_t>(ray.squares[i]);
                my_king_rays |= bit(to);
                if (all_p & bit(to)) break;
            }
        }
        k &= k - 1;
    }

    // Opponent pieces captures & trapped
    m = men[opp_side];
    while (m) {
        uint8_t sq = static_cast<uint8_t>(ctz32(m));
        bool c = can_man_cap(sq, my_p);
        if (c) opp_caps |= bit(sq);
        if (!c && !can_man_quiet(sq, opp_side)) opp_trapped |= bit(sq);
        m &= m - 1;
    }
    k = kings[opp_side];
    while (k) {
        uint8_t sq = static_cast<uint8_t>(ctz32(k));
        bool c = can_king_cap(sq, my_p);
        if (c) opp_caps |= bit(sq);
        if (!c && !can_king_quiet(sq)) opp_trapped |= bit(sq);
        // Rays
        for (int d = 0; d < 4; ++d) {
            const Ray& ray = g_ray[sq][d];
            for (int i = 0; i < ray.count; ++i) {
                uint8_t to = static_cast<uint8_t>(ray.squares[i]);
                opp_king_rays |= bit(to);
                if (all_p & bit(to)) break;
            }
        }
        k &= k - 1;
    }

    // Great Road mask (a1-h8)
    constexpr uint32_t GREAT_ROAD =
        bit(0) | bit(4) | bit(9) | bit(13) | bit(18) | bit(22) | bit(27) | bit(31);

    const uint8_t* cell_lut = flip ? SQ_TO_CELL_FLIP : SQ_TO_CELL;
    const float* row_lut = flip ? SQ_TO_ROW_NORM_FLIP : SQ_TO_ROW_NORM;

    auto set_plane = [&](int plane_idx, uint32_t mask) {
        float* plane = out_planes + plane_idx * 64;
        while (mask) {
            uint8_t sq = static_cast<uint8_t>(ctz32(mask));
            plane[cell_lut[sq]] = 1.0f;
            mask &= mask - 1;
        }
    };

    set_plane(0, men[my_side]);
    set_plane(1, kings[my_side]);
    set_plane(2, men[opp_side]);
    set_plane(3, kings[opp_side]);
    set_plane(4, prev_my_men);
    set_plane(5, prev_opp_men);
    set_plane(6, my_caps);
    set_plane(7, opp_caps);
    set_plane(8, my_trapped);
    set_plane(9, opp_trapped);
    set_plane(10, my_king_rays);
    set_plane(11, opp_king_rays);

    // Channel 12: Promotion advancement for friendly men
    uint32_t m_mask = men[my_side];
    float* p12 = out_planes + 12 * 64;
    while (m_mask) {
        uint8_t sq = static_cast<uint8_t>(ctz32(m_mask));
        p12[cell_lut[sq]] = row_lut[sq];
        m_mask &= m_mask - 1;
    }

    // Channel 13: Great Road mask
    set_plane(13, GREAT_ROAD);

    // Global broadcast channels
    float draw_ratio = std::min(1.0f, static_cast<float>(halfmove_clock) / static_cast<float>(max_halfmoves > 0 ? max_halfmoves : 200));
    float material_imbalance = static_cast<float>(popcount32(opp_p) - popcount32(my_p)) / 12.0f;

    std::fill_n(out_planes + 14 * 64, 64, draw_ratio);
    std::fill_n(out_planes + 15 * 64, 64, material_imbalance);
}

void Board::get_observation_compact(float* out_features, bool canonical) const {
    std::memset(out_features, 0, 4 * 32 * sizeof(float));

    Side my_side = side_to_move;
    Side opp_side = opponent(my_side);
    bool flip = canonical && (side_to_move == BLACK);

    auto set_compact = [&](int plane_idx, uint32_t mask) {
        float* plane = out_features + plane_idx * 32;
        while (mask) {
            uint8_t sq = static_cast<uint8_t>(ctz32(mask));
            plane[flip ? (31 - sq) : sq] = 1.0f;
            mask &= mask - 1;
        }
    };

    set_compact(0, men[my_side]);
    set_compact(1, kings[my_side]);
    set_compact(2, men[opp_side]);
    set_compact(3, kings[opp_side]);
}

} // namespace poddavki
