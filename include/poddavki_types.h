#pragma once

#include <cstdint>
#include <string>
#include <array>
#include <iostream>
#if defined(_MSC_VER)
    #include <intrin.h>
    #include <immintrin.h>
#elif defined(__GNUC__) || defined(__clang__)
    #include <x86intrin.h>
    #include <immintrin.h>
#endif

namespace poddavki {

// Sides in Russian Checkers
enum Side : uint8_t {
    WHITE = 0,
    BLACK = 1
};

inline Side opponent(Side s) {
    return static_cast<Side>(1 - s);
}

// Piece types
enum PieceType : uint8_t {
    PIECE_NONE = 0,
    PIECE_MAN  = 1,
    PIECE_KING = 2
};

// Directions for 8x8 checkers dark squares:
// 0: UP_LEFT    (dr = +1, dc = -1)
// 1: UP_RIGHT   (dr = +1, dc = +1)
// 2: DOWN_LEFT  (dr = -1, dc = -1)
// 3: DOWN_RIGHT (dr = -1, dc = +1)
enum Direction : uint8_t {
    DIR_UP_LEFT    = 0,
    DIR_UP_RIGHT   = 1,
    DIR_DOWN_LEFT  = 2,
    DIR_DOWN_RIGHT = 3
};

// Board constants
constexpr int NUM_SQUARES = 32;
constexpr int NUM_ACTIONS = 1024; // 32 from_sq * 32 to_sq

// Bitboard promotion masks
constexpr uint32_t WHITE_PROMOTION_MASK = 0xF0000000U; // Rank 8 (squares 28, 29, 30, 31)
constexpr uint32_t BLACK_PROMOTION_MASK = 0x0000000FU; // Rank 1 (squares 0, 1, 2, 3)

// Starting piece masks
constexpr uint32_t WHITE_START_MASK = 0x00000FFFU; // Ranks 1, 2, 3 (squares 0..11)
constexpr uint32_t BLACK_START_MASK = 0xFFF00000U; // Ranks 6, 7, 8 (squares 20..31)

// Fast bit manipulation helpers
inline uint32_t blsr32(uint32_t b) {
#if defined(__BMI__) || defined(__AVX2__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(_M_X64)))
    return _blsr_u32(b);
#else
    return b & (b - 1);
#endif
}

inline int ctz32(uint32_t b) {
#if defined(__BMI__) || defined(__AVX2__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(_M_X64)))
    return static_cast<int>(_tzcnt_u32(b));
#elif defined(__GNUC__) || defined(__clang__)
    return b ? __builtin_ctz(b) : 32;
#elif defined(_MSC_VER)
    unsigned long idx;
    return _BitScanForward(&idx, b) ? static_cast<int>(idx) : 32;
#else
    if (b == 0) return 32;
    int c = 0;
    while (!(b & 1)) { b >>= 1; c++; }
    return c;
#endif
}

inline int popcount32(uint32_t b) {
#if defined(__POPCNT__) || defined(__AVX2__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(_M_X64)))
    return static_cast<int>(_mm_popcnt_u32(b));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(b);
#elif defined(_MSC_VER)
    return static_cast<int>(__popcnt(b));
#else
    int c = 0;
    for (; b; b = blsr32(b)) c++;
    return c;
#endif
}

inline uint8_t pop_lsb(uint32_t& b) {
    uint8_t sq = static_cast<uint8_t>(ctz32(b));
    b = blsr32(b);
    return sq;
}

inline constexpr uint32_t bit(uint8_t sq) {
    return 1U << sq;
}

// Coordinate conversions
// 32 squares: sq = row * 4 + col / 2
// Row 0 (rank 1): 0:a1, 1:c1, 2:e1, 3:g1
// Row 1 (rank 2): 4:b2, 5:d2, 6:f2, 7:h2
// ...
// Row 7 (rank 8): 28:b8, 29:d8, 30:f8, 31:h8
inline void sq_to_coord(uint8_t sq, int& row, int& col) {
    row = sq / 4;
    col = (sq % 4) * 2 + (row % 2);
}

inline int8_t coord_to_sq(int row, int col) {
    if (row >= 0 && row < 8 && col >= 0 && col < 8 && ((row + col) % 2 == 0)) {
        return static_cast<int8_t>(row * 4 + col / 2);
    }
    return -1;
}

inline std::string sq_to_name(uint8_t sq) {
    if (sq >= NUM_SQUARES) return "??";
    int r, c;
    sq_to_coord(sq, r, c);
    std::string s;
    s += static_cast<char>('a' + c);
    s += static_cast<char>('1' + r);
    return s;
}

inline int8_t name_to_sq(const std::string& name) {
    if (name.size() < 2) return -1;
    int c = name[0] - 'a';
    int r = name[1] - '1';
    return coord_to_sq(r, c);
}

// Precomputed ray structure for kings
struct Ray {
    uint8_t count;
    int8_t squares[7];
};

// Global precomputed geometric tables
extern int8_t g_step[NUM_SQUARES][4];
extern int8_t g_jump[NUM_SQUARES][4];
extern Ray    g_ray[NUM_SQUARES][4];

// Zobrist hash keys
extern uint64_t g_zobrist_table[2][2][NUM_SQUARES]; // [side][type: 0=man, 1=king][square]
extern uint64_t g_zobrist_side;                     // side to move XOR key

void init_tables();

} // namespace poddavki
