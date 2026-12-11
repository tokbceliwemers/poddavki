#include "poddavki_types.h"

namespace poddavki {

int8_t g_step[NUM_SQUARES][4];
int8_t g_jump[NUM_SQUARES][4];
Ray    g_ray[NUM_SQUARES][4];

uint64_t g_zobrist_table[2][2][NUM_SQUARES];
uint64_t g_zobrist_side;

static bool s_initialized = false;

// SplitMix64 pseudo-random generator for reproducible Zobrist keys
static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void init_tables() {
    if (s_initialized) return;

    // Direction vectors:
    // 0: UP_LEFT    (+1, -1)
    // 1: UP_RIGHT   (+1, +1)
    // 2: DOWN_LEFT  (-1, -1)
    // 3: DOWN_RIGHT (-1, +1)
    const int dr[4] = { +1, +1, -1, -1 };
    const int dc[4] = { -1, +1, -1, +1 };

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        int r, c;
        sq_to_coord(static_cast<uint8_t>(sq), r, c);

        for (int d = 0; d < 4; ++d) {
            // One step
            int r1 = r + dr[d];
            int c1 = c + dc[d];
            g_step[sq][d] = coord_to_sq(r1, c1);

            // Two steps (jump)
            int r2 = r + 2 * dr[d];
            int c2 = c + 2 * dc[d];
            g_jump[sq][d] = coord_to_sq(r2, c2);

            // King ray
            g_ray[sq][d].count = 0;
            int k = 1;
            while (true) {
                int rk = r + k * dr[d];
                int ck = c + k * dc[d];
                int8_t sk = coord_to_sq(rk, ck);
                if (sk == -1) break;
                g_ray[sq][d].squares[g_ray[sq][d].count++] = sk;
                k++;
            }
        }
    }

    // Initialize Zobrist keys
    uint64_t seed = 0x853C49E6748FEA9BULL;
    for (int side = 0; side < 2; ++side) {
        for (int type = 0; type < 2; ++type) {
            for (int sq = 0; sq < NUM_SQUARES; ++sq) {
                g_zobrist_table[side][type][sq] = splitmix64(seed);
            }
        }
    }
    g_zobrist_side = splitmix64(seed);

    s_initialized = true;
}

} // namespace poddavki
