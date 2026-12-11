#pragma once

#include "poddavki_board.h"
#include "poddavki_move.h"
#include "poddavki_movegen.h"
#include <vector>

namespace poddavki {

enum GameResult : uint8_t {
    RESULT_ONGOING   = 0,
    RESULT_WIN_WHITE = 1,
    RESULT_WIN_BLACK = 2,
    RESULT_DRAW      = 3
};

struct GameStateHistory {
    Board    board;
    Move     move;
    uint64_t hash;
};

// Static precomputed initial game state to accelerate auto-resets
struct InitialStateData {
    Board    board;
    MoveList moves;
    uint8_t  action_mask[NUM_ACTIONS];
    float    obs_8x8[5 * 8 * 8];
    float    obs_16x8x8[16 * 8 * 8];
};

const InitialStateData& get_initial_state();

// Cache-line aligned (64 bytes) to eliminate false sharing in multi-threaded OpenMP rollouts
class alignas(64) Game {
public:
    // --- Cache Line 0 (Bytes 0..63): Hot State & Decision Flags ---
    Board board;
    GameResult game_result;
    bool has_cached_moves;
    uint16_t max_halfmoves;
    std::vector<GameStateHistory> history;

    // --- Cache Lines 1..: Move Cache Buffer ---
    MoveList cached_moves;

    Game();
    explicit Game(uint16_t max_plies);

    void reset();
    void reset_to_fen(const std::string& fen);

    // Play a move
    bool apply_move(const Move& move);
    bool apply_action(int action_id, bool canonical = false);

    // High-performance vectorized rollout step:
    // Uses cached move list to avoid redundant move generation and heap allocations
    bool apply_action_fast(int action_id, bool canonical, uint8_t* out_next_mask = nullptr);

    // Undo last move
    bool undo();

    // Query state
    inline bool is_terminal() const { return game_result != RESULT_ONGOING; }
    inline GameResult result() const { return game_result; }
    inline Side side_to_move() const { return board.side_to_move; }

    // Poddavki rules evaluation:
    // If side to move has NO legal moves (0 pieces or locked) -> CURRENT PLAYER WINS!
    // If repetition or max_halfmoves reached -> DRAW
    GameResult update_status();

    void get_legal_moves(MoveList& out_moves) const;
    void get_action_mask(uint8_t* out_mask, bool canonical = false) const;

    // Relative reward for RL: +1 win, -1 loss, 0 draw/ongoing
    float get_reward(Side side) const;

    bool is_threefold_repetition() const;
};

} // namespace poddavki
