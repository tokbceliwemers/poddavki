#pragma once

#include "poddavki_types.h"
#include <string>
#include <iostream>

namespace poddavki {

struct Board {
    uint32_t men[2];
    uint32_t kings[2];
    Side     side_to_move;
    uint16_t halfmove_clock;
    uint16_t ply_count;
    uint64_t zobrist_hash;

    Board();

    void reset();
    void clear();

    inline uint32_t pieces(Side s) const {
        return men[s] | kings[s];
    }

    inline uint32_t all_pieces() const {
        return pieces(WHITE) | pieces(BLACK);
    }

    inline uint32_t empty_squares() const {
        return ~all_pieces();
    }

    inline bool is_occupied(uint8_t sq) const {
        return (all_pieces() & bit(sq)) != 0;
    }

    bool piece_at(uint8_t sq, Side& out_side, PieceType& out_type) const;
    void set_piece(Side side, PieceType type, uint8_t sq);
    void remove_piece(uint8_t sq);

    uint64_t compute_hash() const;

    // FEN support (Checkers notation e.g. "W:W1,2,3:B20,21")
    std::string to_fen() const;
    bool load_fen(const std::string& fen);

    // Human readable ASCII board
    void render_ascii(std::ostream& os) const;
    std::string render_string() const;

    // AI Observation tensor generators
    // Planes: [0]=My men, [1]=My kings, [2]=Opp men, [3]=Opp kings, [4]=Side indicator
    // Total: 5 * 8 * 8 = 320 floats
    void get_observation_8x8(float* out_planes, bool canonical = true) const;

    // Expert 16-channel observation tensor generator:
    // Total: 16 * 8 * 8 = 1024 floats
    // [0] My men, [1] My kings, [2] Opp men, [3] Opp kings
    // [4] My men T-1, [5] Opp men T-1
    // [6] My pieces with mandatory captures, [7] Opp pieces with mandatory captures
    // [8] My trapped pieces, [9] Opp trapped pieces
    // [10] My king rays of fire, [11] Opp king rays of fire
    // [12] Promotion distance, [13] Great Road mask (a1-h8)
    // [14] Draw clock ratio, [15] Material imbalance
    void get_observation_16x8x8(
        float* out_planes,
        uint32_t prev_my_men = 0,
        uint32_t prev_opp_men = 0,
        uint16_t max_halfmoves = 200,
        bool canonical = true
    ) const;

    // Compact features: 4 * 32 = 128 floats
    void get_observation_compact(float* out_features, bool canonical = true) const;
};

} // namespace poddavki
