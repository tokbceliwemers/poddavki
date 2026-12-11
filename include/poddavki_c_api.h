#pragma once

#include <stdint.h>

#ifdef _WIN32
  #define PODDAVKI_API __declspec(dllexport)
#else
  #define PODDAVKI_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Initialize engine tables
PODDAVKI_API void poddavki_init(void);

// Single Game API
PODDAVKI_API void* poddavki_game_create(uint16_t max_halfmoves);
PODDAVKI_API void  poddavki_game_destroy(void* game_ptr);
PODDAVKI_API void  poddavki_game_reset(void* game_ptr);
PODDAVKI_API int   poddavki_game_load_fen(void* game_ptr, const char* fen);
PODDAVKI_API void  poddavki_game_get_fen(void* game_ptr, char* out_buf, int max_len);
PODDAVKI_API uint64_t poddavki_game_get_hash(void* game_ptr);
PODDAVKI_API int   poddavki_game_apply_action(void* game_ptr, int action_id);
PODDAVKI_API int   poddavki_game_undo(void* game_ptr);
PODDAVKI_API int   poddavki_game_is_terminal(void* game_ptr);
PODDAVKI_API int   poddavki_game_get_result(void* game_ptr);
PODDAVKI_API int   poddavki_game_get_side_to_move(void* game_ptr);
PODDAVKI_API float poddavki_game_get_reward(void* game_ptr, int side);
PODDAVKI_API void  poddavki_game_get_observation_8x8(void* game_ptr, float* out_buf, int canonical);
PODDAVKI_API void  poddavki_game_get_observation_16x8x8(void* game_ptr, float* out_buf, int canonical);
PODDAVKI_API void  poddavki_game_get_observation_compact(void* game_ptr, float* out_buf, int canonical);
PODDAVKI_API void  poddavki_game_get_action_mask(void* game_ptr, uint8_t* out_mask);
PODDAVKI_API int   poddavki_game_get_legal_moves(void* game_ptr, int* out_action_ids, int max_moves);
PODDAVKI_API void  poddavki_game_render(void* game_ptr, char* out_buf, int max_len);
PODDAVKI_API int   poddavki_game_has_any_capture(void* game_ptr);

// AI / Search
PODDAVKI_API int   poddavki_ai_search(void* game_ptr, int max_depth, int time_limit_ms);
PODDAVKI_API int   poddavki_mcts_search(void* game_ptr, int num_simulations, float c_puct);
PODDAVKI_API uint64_t poddavki_perft(void* game_ptr, int depth);

// High-Performance Tournament Searcher API (Stockfish-grade C++ Iterative Deepening)
PODDAVKI_API void  poddavki_search_reset(void);
PODDAVKI_API int   poddavki_search_depth_step(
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
);

// Vectorized Environment API for High-Speed RL
PODDAVKI_API void* poddavki_vec_create(int num_envs, uint16_t max_halfmoves);
PODDAVKI_API void  poddavki_vec_destroy(void* vec_ptr);
PODDAVKI_API void  poddavki_vec_reset_all(void* vec_ptr, float* out_obs, uint8_t* out_masks);
PODDAVKI_API void  poddavki_vec_reset_all_16ch(void* vec_ptr, float* out_obs, uint8_t* out_masks);
PODDAVKI_API void  poddavki_vec_reset_env(void* vec_ptr, int env_idx, float* out_obs, uint8_t* out_masks);
PODDAVKI_API void  poddavki_vec_reset_env_16ch(void* vec_ptr, int env_idx, float* out_obs, uint8_t* out_masks);
PODDAVKI_API void  poddavki_vec_step(void* vec_ptr, const int* actions, float* out_rewards, uint8_t* out_dones, float* out_obs, uint8_t* out_masks);
PODDAVKI_API void  poddavki_vec_step_16ch(void* vec_ptr, const int* actions, float* out_rewards, uint8_t* out_dones, float* out_obs, uint8_t* out_masks, float* out_aux_scores);

#ifdef __cplusplus
}
#endif
