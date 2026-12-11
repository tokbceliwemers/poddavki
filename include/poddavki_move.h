#pragma once

#include "poddavki_types.h"
#include <sstream>
#include <cstring>

namespace poddavki {

struct Move {
    uint8_t  from_sq;
    uint8_t  to_sq;
    uint32_t captured_mask; // Bitmask of captured enemy pieces
    bool     promoted;      // Promoted during this turn
    uint8_t  path_len;      // Length of path sequence (from -> hop1 -> ... -> to)
    uint8_t  path[14];

    Move() : from_sq(0), to_sq(0), captured_mask(0), promoted(false), path_len(0) {
        std::memset(path, 0, sizeof(path));
    }

    Move(uint8_t from, uint8_t to, uint32_t captured = 0, bool prom = false)
        : from_sq(from), to_sq(to), captured_mask(captured), promoted(prom), path_len(2) {
        path[0] = from;
        path[1] = to;
    }

    inline bool is_capture() const {
        return captured_mask != 0;
    }

    inline int action_id() const {
        return static_cast<int>(from_sq) * NUM_SQUARES + static_cast<int>(to_sq);
    }

    inline int captured_count() const {
        return popcount32(captured_mask);
    }

    std::string to_string() const {
        if (path_len == 0) return "--";
        std::string s;
        char sep = is_capture() ? ':' : '-';
        for (uint8_t i = 0; i < path_len; ++i) {
            if (i > 0) s += sep;
            s += sq_to_name(path[i]);
        }
        if (promoted) s += "K";
        return s;
    }

    bool operator==(const Move& other) const {
        if (from_sq != other.from_sq || to_sq != other.to_sq ||
            captured_mask != other.captured_mask || promoted != other.promoted ||
            path_len != other.path_len) {
            return false;
        }
        for (uint8_t i = 0; i < path_len; ++i) {
            if (path[i] != other.path[i]) return false;
        }
        return true;
    }

    bool operator!=(const Move& other) const {
        return !(*this == other);
    }
};

// Fixed-capacity move list to avoid dynamic allocation during search
// In Russian Checkers / Poddavki with multiple flying kings and branching multi-jumps,
// max legal moves can exceed 64 in complex endgames. 128 provides 100% safety margin.
constexpr int MAX_LEGAL_MOVES = 128;

struct MoveList {
    Move moves[MAX_LEGAL_MOVES];
    uint16_t count;

    MoveList() : count(0) {}

    inline void clear() {
        count = 0;
    }

    inline void add(const Move& m) {
        if (count < MAX_LEGAL_MOVES) {
            moves[count++] = m;
        }
    }

    inline uint16_t size() const {
        return count;
    }

    inline bool empty() const {
        return count == 0;
    }

    inline Move& operator[](int idx) {
        return moves[idx];
    }

    inline const Move& operator[](int idx) const {
        return moves[idx];
    }

    inline Move* begin() { return &moves[0]; }
    inline Move* end() { return &moves[count]; }
    inline const Move* begin() const { return &moves[0]; }
    inline const Move* end() const { return &moves[count]; }
};

} // namespace poddavki
