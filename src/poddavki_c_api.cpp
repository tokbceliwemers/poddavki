#include "poddavki_c_api.h"
#include "poddavki_game.h"
#include "poddavki_ai.h"
#include "poddavki_searcher.h"
#include "poddavki_mcts.h"
#include "poddavki_vec_env.h"
#include <cstring>

using namespace poddavki;

void poddavki_init(void) {
    init_tables();
}

void* poddavki_game_create(uint16_t max_halfmoves) {
    init_tables();
    return new Game(max_halfmoves);
}

void poddavki_game_destroy(void* game_ptr) {
    if (game_ptr) {
        delete static_cast<Game*>(game_ptr);
    }
}

void poddavki_game_reset(void* game_ptr) {
    if (game_ptr) {
        static_cast<Game*>(game_ptr)->reset();
    }
}

int poddavki_game_load_fen(void* game_ptr, const char* fen) {
    if (!game_ptr || !fen) return 0;
    static_cast<Game*>(game_ptr)->reset_to_fen(fen);
    return 1;
}

void poddavki_game_get_fen(void* game_ptr, char* out_buf, int max_len) {
    if (!game_ptr || !out_buf || max_len <= 0) return;
    std::string fen = static_cast<Game*>(game_ptr)->board.to_fen();
    std::strncpy(out_buf, fen.c_str(), max_len - 1);
    out_buf[max_len - 1] = '\0';
}

uint64_t poddavki_game_get_hash(void* game_ptr) {
    if (!game_ptr) return 0;
    return static_cast<Game*>(game_ptr)->board.zobrist_hash;
}

int poddavki_game_apply_action(void* game_ptr, int action_id) {
    if (!game_ptr) return 0;
    return static_cast<Game*>(game_ptr)->apply_action(action_id) ? 1 : 0;
}

int poddavki_game_undo(void* game_ptr) {
    if (!game_ptr) return 0;
    return static_cast<Game*>(game_ptr)->undo() ? 1 : 0;
}

int poddavki_game_is_terminal(void* game_ptr) {
    if (!game_ptr) return 1;
    return static_cast<Game*>(game_ptr)->is_terminal() ? 1 : 0;
}

int poddavki_game_get_result(void* game_ptr) {
    if (!game_ptr) return RESULT_DRAW;
    return static_cast<int>(static_cast<Game*>(game_ptr)->result());
}

int poddavki_game_get_side_to_move(void* game_ptr) {
    if (!game_ptr) return 0;
    return static_cast<int>(static_cast<Game*>(game_ptr)->side_to_move());
}

float poddavki_game_get_reward(void* game_ptr, int side) {
    if (!game_ptr) return 0.0f;
    return static_cast<Game*>(game_ptr)->get_reward(static_cast<Side>(side));
}

void poddavki_game_get_observation_8x8(void* game_ptr, float* out_buf, int canonical) {
    if (!game_ptr || !out_buf) return;
    static_cast<Game*>(game_ptr)->board.get_observation_8x8(out_buf, canonical != 0);
}

void poddavki_game_get_observation_16x8x8(void* game_ptr, float* out_buf, int canonical) {
    if (!game_ptr || !out_buf) return;
    static_cast<Game*>(game_ptr)->board.get_observation_16x8x8(out_buf, 0, 0, 200, canonical != 0);
}

void poddavki_game_get_observation_compact(void* game_ptr, float* out_buf, int canonical) {
    if (!game_ptr || !out_buf) return;
    static_cast<Game*>(game_ptr)->board.get_observation_compact(out_buf, canonical != 0);
}

void poddavki_game_get_action_mask(void* game_ptr, uint8_t* out_mask) {
    if (!game_ptr || !out_mask) return;
    static_cast<Game*>(game_ptr)->get_action_mask(out_mask);
}

int poddavki_game_get_legal_moves(void* game_ptr, int* out_action_ids, int max_moves) {
    if (!game_ptr || !out_action_ids || max_moves <= 0) return 0;
    MoveList moves;
    static_cast<Game*>(game_ptr)->get_legal_moves(moves);
    int count = std::min(static_cast<int>(moves.size()), max_moves);
    for (int i = 0; i < count; ++i) {
        out_action_ids[i] = moves[i].action_id();
    }
    return count;
}

void poddavki_game_render(void* game_ptr, char* out_buf, int max_len) {
    if (!game_ptr || !out_buf || max_len <= 0) return;
    std::string s = static_cast<Game*>(game_ptr)->board.render_string();
    std::strncpy(out_buf, s.c_str(), max_len - 1);
    out_buf[max_len - 1] = '\0';
}

int poddavki_game_has_any_capture(void* game_ptr) {
    if (!game_ptr) return 0;
    return has_any_capture(static_cast<Game*>(game_ptr)->board) ? 1 : 0;
}

int poddavki_ai_search(void* game_ptr, int max_depth, int time_limit_ms) {
    if (!game_ptr) return -1;
    return get_global_searcher().search(*static_cast<Game*>(game_ptr), max_depth, time_limit_ms);
}

int poddavki_mcts_search(void* game_ptr, int num_simulations, float c_puct) {
    if (!game_ptr) return -1;
    MCTS mcts(num_simulations, c_puct);
    return mcts.search(*static_cast<Game*>(game_ptr));
}

void poddavki_search_reset(void) {
    get_global_searcher().reset();
}

int poddavki_search_depth_step(
    void* game_ptr,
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
    if (!game_ptr) return -1;
    return get_global_searcher().search_depth_step(
        *static_cast<Game*>(game_ptr),
        depth,
        time_limit_ms,
        stop_flag,
        out_score,
        out_nodes,
        out_pv,
        out_pv_len,
        out_cand_actions,
        out_cand_scores,
        out_cand_count
    );
}

uint64_t poddavki_perft(void* game_ptr, int depth) {
    if (!game_ptr) return 0;
    Board copy = static_cast<Game*>(game_ptr)->board;
    return perft(copy, depth);
}

void* poddavki_vec_create(int num_envs, uint16_t max_halfmoves) {
    init_tables();
    return new VectorizedEnv(num_envs, max_halfmoves);
}

void poddavki_vec_destroy(void* vec_ptr) {
    if (vec_ptr) {
        delete static_cast<VectorizedEnv*>(vec_ptr);
    }
}

void poddavki_vec_reset_all(void* vec_ptr, float* out_obs, uint8_t* out_masks) {
    if (vec_ptr) {
        static_cast<VectorizedEnv*>(vec_ptr)->reset_all(out_obs, out_masks);
    }
}

void poddavki_vec_reset_all_16ch(void* vec_ptr, float* out_obs, uint8_t* out_masks) {
    if (vec_ptr) {
        static_cast<VectorizedEnv*>(vec_ptr)->reset_all_16ch(out_obs, out_masks);
    }
}

void poddavki_vec_reset_env(void* vec_ptr, int env_idx, float* out_obs, uint8_t* out_masks) {
    if (vec_ptr) {
        static_cast<VectorizedEnv*>(vec_ptr)->reset_env(env_idx, out_obs, out_masks);
    }
}

void poddavki_vec_reset_env_16ch(void* vec_ptr, int env_idx, float* out_obs, uint8_t* out_masks) {
    if (vec_ptr) {
        static_cast<VectorizedEnv*>(vec_ptr)->reset_env_16ch(env_idx, out_obs, out_masks);
    }
}

void poddavki_vec_step(
    void* vec_ptr,
    const int* actions,
    float* out_rewards,
    uint8_t* out_dones,
    float* out_obs,
    uint8_t* out_masks
) {
    if (vec_ptr) {
        static_cast<VectorizedEnv*>(vec_ptr)->step(actions, out_rewards, out_dones, out_obs, out_masks);
    }
}

void poddavki_vec_step_16ch(
    void* vec_ptr,
    const int* actions,
    float* out_rewards,
    uint8_t* out_dones,
    float* out_obs,
    uint8_t* out_masks,
    float* out_aux_scores
) {
    if (vec_ptr) {
        static_cast<VectorizedEnv*>(vec_ptr)->step_16ch(
            actions, out_rewards, out_dones, out_obs, out_masks, out_aux_scores
        );
    }
}
