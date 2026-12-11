#include "poddavki_game.h"
#include <algorithm>
#include <cstring>

namespace poddavki {

// Global precomputed reward lookup table: [GameResult: 0..3][Side: 0..1]
// Branchless, zero-overhead reward evaluation
static constexpr float REWARD_TABLE[4][2] = {
    {  0.0f,  0.0f }, // RESULT_ONGOING: White=0.0, Black=0.0
    {  1.0f, -1.0f }, // RESULT_WIN_WHITE: White=+1.0, Black=-1.0
    { -1.0f,  1.0f }, // RESULT_WIN_BLACK: White=-1.0, Black=+1.0
    {  0.0f,  0.0f }  // RESULT_DRAW: White=0.0, Black=0.0
};

const InitialStateData& get_initial_state() {
    static const InitialStateData s_init = []() {
        init_tables();
        InitialStateData data;
        data.board.reset();
        generate_legal_moves(data.board, data.moves);
        std::fill(data.action_mask, data.action_mask + NUM_ACTIONS, static_cast<uint8_t>(0));
        for (int i = 0; i < data.moves.size(); ++i) {
            int act = data.moves[i].action_id();
            if (act >= 0 && act < NUM_ACTIONS) {
                data.action_mask[act] = 1;
            }
        }
        data.board.get_observation_8x8(data.obs_8x8, true);
        data.board.get_observation_16x8x8(data.obs_16x8x8, 0, 0, 200, true);
        return data;
    }();
    return s_init;
}

Game::Game() : max_halfmoves(200) {
    reset();
}

Game::Game(uint16_t max_plies) : max_halfmoves(max_plies) {
    reset();
}

void Game::reset() {
    const auto& init = get_initial_state();
    board = init.board;
    game_result = RESULT_ONGOING;
    history.clear();
    cached_moves = init.moves;
    has_cached_moves = true;
}

void Game::reset_to_fen(const std::string& fen) {
    board.load_fen(fen);
    game_result = RESULT_ONGOING;
    history.clear();
    history.reserve(256);
    has_cached_moves = false;
    update_status();
}

GameResult Game::update_status() {
    // Poddavki core rule:
    // If player to move has NO legal moves (all pieces captured or blocked), that player WINS!
    if (!has_any_legal_move(board)) {
        game_result = (board.side_to_move == WHITE) ? RESULT_WIN_WHITE : RESULT_WIN_BLACK;
        return game_result;
    }

    // Check repetition
    if (is_threefold_repetition()) {
        game_result = RESULT_DRAW;
        return game_result;
    }

    // Check move counter limit
    if (board.halfmove_clock >= max_halfmoves || board.ply_count >= max_halfmoves) {
        game_result = RESULT_DRAW;
        return game_result;
    }

    game_result = RESULT_ONGOING;
    return game_result;
}

void Game::get_legal_moves(MoveList& out_moves) const {
    if (is_terminal()) {
        out_moves.clear();
        return;
    }
    generate_legal_moves(board, out_moves);
}

void Game::get_action_mask(uint8_t* out_mask, bool canonical) const {
    std::fill(out_mask, out_mask + NUM_ACTIONS, static_cast<uint8_t>(0));
    if (is_terminal()) return;

    // Fast path: initial position legal action mask is constant across all resets
    if (board.ply_count == 0 && board.side_to_move == WHITE &&
        board.men[WHITE] == WHITE_START_MASK && board.men[BLACK] == BLACK_START_MASK &&
        board.kings[WHITE] == 0 && board.kings[BLACK] == 0) {
        std::memcpy(out_mask, get_initial_state().action_mask, NUM_ACTIONS);
        return;
    }

    MoveList moves;
    generate_legal_moves(board, moves);
    bool flip = canonical && (board.side_to_move == BLACK);
    for (int i = 0; i < moves.size(); ++i) {
        int act = moves[i].action_id();
        if (flip) {
            act = (NUM_ACTIONS - 1) - act;
        }
        if (act >= 0 && act < NUM_ACTIONS) {
            out_mask[act] = 1;
        }
    }
}

bool Game::apply_move(const Move& move) {
    if (is_terminal()) return false;

    // Verify legality
    MoveList moves;
    generate_legal_moves(board, moves);
    bool legal = false;
    for (int i = 0; i < moves.size(); ++i) {
        if (moves[i] == move) {
            legal = true;
            break;
        }
    }
    if (!legal) return false;

    // Record history
    history.push_back({ board, move, board.zobrist_hash });

    // Apply
    poddavki::apply_move(board, move);
    has_cached_moves = false;

    // Update status
    update_status();
    return true;
}

bool Game::apply_action(int action_id, bool canonical) {
    if (is_terminal()) return false;

    if (canonical && board.side_to_move == BLACK) {
        action_id = (NUM_ACTIONS - 1) - action_id;
    }

    MoveList moves;
    generate_legal_moves(board, moves);

    const Move* selected = nullptr;
    int max_captured = -1;

    for (int i = 0; i < moves.size(); ++i) {
        if (moves[i].action_id() == action_id) {
            int caps = moves[i].captured_count();
            if (caps > max_captured) {
                max_captured = caps;
                selected = &moves[i];
            }
        }
    }

    if (!selected) return false;

    return apply_move(*selected);
}

bool Game::apply_action_fast(int action_id, bool canonical, uint8_t* out_next_mask) {
    if (is_terminal()) return false;

    if (!has_cached_moves) {
        cached_moves.clear();
        generate_legal_moves(board, cached_moves);
        has_cached_moves = true;
    }

    if (canonical && board.side_to_move == BLACK) {
        action_id = (NUM_ACTIONS - 1) - action_id;
    }

    const Move* selected = nullptr;
    int max_captured = -1;

    for (int i = 0; i < cached_moves.size(); ++i) {
        if (cached_moves[i].action_id() == action_id) {
            int caps = cached_moves[i].captured_count();
            if (caps > max_captured) {
                max_captured = caps;
                selected = &cached_moves[i];
            }
        }
    }

    if (!selected) return false;

    // Apply move directly to board (avoids redundant legal checks & heap history)
    poddavki::apply_move(board, *selected);

    // Generate legal moves for next state into cache (EXACTLY 1 move generation)
    cached_moves.clear();
    generate_legal_moves(board, cached_moves);
    has_cached_moves = true;

    // Check terminal conditions: branchless evaluation via conditional select / cmov
    bool no_moves = cached_moves.empty();
    bool is_draw  = (board.halfmove_clock >= max_halfmoves) | (board.ply_count >= max_halfmoves);

    GameResult res_win     = static_cast<GameResult>(board.side_to_move + 1);
    GameResult res_not_win = is_draw ? RESULT_DRAW : RESULT_ONGOING;
    game_result = no_moves ? res_win : res_not_win;

    // Populate next action mask directly from cached_moves in-place
    if (out_next_mask) {
        std::fill(out_next_mask, out_next_mask + NUM_ACTIONS, static_cast<uint8_t>(0));
        if (game_result == RESULT_ONGOING) {
            bool flip = canonical && (board.side_to_move == BLACK);
            for (int i = 0; i < cached_moves.size(); ++i) {
                int act = cached_moves[i].action_id();
                if (flip) {
                    act = (NUM_ACTIONS - 1) - act;
                }
                if (act >= 0 && act < NUM_ACTIONS) {
                    out_next_mask[act] = 1;
                }
            }
        }
    }

    return true;
}

bool Game::undo() {
    if (history.empty()) return false;

    GameStateHistory last = history.back();
    history.pop_back();

    board = last.board;
    game_result = RESULT_ONGOING;
    has_cached_moves = false;
    return true;
}

float Game::get_reward(Side side) const {
    return REWARD_TABLE[game_result & 3][side & 1];
}

bool Game::is_threefold_repetition() const {
    uint64_t current = board.zobrist_hash;
    int count = 1;
    for (const auto& item : history) {
        if (item.hash == current) {
            count++;
            if (count >= 3) return true;
        }
    }
    return false;
}

} // namespace poddavki
