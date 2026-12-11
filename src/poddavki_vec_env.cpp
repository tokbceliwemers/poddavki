#include "poddavki_vec_env.h"
#include <cstring>

namespace poddavki {

FixedThreadPool& get_global_thread_pool() {
    static FixedThreadPool s_pool;
    return s_pool;
}

VectorizedEnv::VectorizedEnv(int num_envs, uint16_t max_halfmoves)
    : num_envs_(num_envs), max_halfmoves_(max_halfmoves) {
    envs_.reserve(num_envs);
    for (int i = 0; i < num_envs; ++i) {
        envs_.emplace_back(max_halfmoves);
    }
}

void VectorizedEnv::reset_all(float* out_obs, uint8_t* out_masks) {
    const auto& init = get_initial_state();
    get_global_thread_pool().parallel_for(num_envs_, [this, &init, out_obs, out_masks](int start, int end) {
        for (int i = start; i < end; ++i) {
            envs_[i].reset();
            if (out_obs) {
                std::memcpy(out_obs + i * (5 * 8 * 8), init.obs_8x8, 5 * 8 * 8 * sizeof(float));
            }
            if (out_masks) {
                std::memcpy(out_masks + i * NUM_ACTIONS, init.action_mask, NUM_ACTIONS);
            }
        }
    });
}

void VectorizedEnv::reset_env(int env_idx, float* out_obs, uint8_t* out_masks) {
    if (env_idx < 0 || env_idx >= num_envs_) return;
    const auto& init = get_initial_state();
    envs_[env_idx].reset();
    if (out_obs) {
        std::memcpy(out_obs + env_idx * (5 * 8 * 8), init.obs_8x8, 5 * 8 * 8 * sizeof(float));
    }
    if (out_masks) {
        std::memcpy(out_masks + env_idx * NUM_ACTIONS, init.action_mask, NUM_ACTIONS);
    }
}

void VectorizedEnv::reset_env_16ch(int env_idx, float* out_obs, uint8_t* out_masks) {
    if (env_idx < 0 || env_idx >= num_envs_) return;
    const auto& init = get_initial_state();
    envs_[env_idx].reset();
    if (out_obs) {
        std::memcpy(out_obs + env_idx * (16 * 8 * 8), init.obs_16x8x8, 16 * 8 * 8 * sizeof(float));
    }
    if (out_masks) {
        std::memcpy(out_masks + env_idx * NUM_ACTIONS, init.action_mask, NUM_ACTIONS);
    }
}

void VectorizedEnv::step(
    const int* actions,
    float* out_rewards,
    uint8_t* out_dones,
    float* out_obs,
    uint8_t* out_masks
) {
    const auto& init = get_initial_state();
    get_global_thread_pool().parallel_for(num_envs_, [this, &init, actions, out_rewards, out_dones, out_obs, out_masks](int start, int end) {
        for (int i = start; i < end; ++i) {
            Game& game = envs_[i];
            Side player_who_moved = game.side_to_move();

            uint8_t* mask_ptr = out_masks ? (out_masks + i * NUM_ACTIONS) : nullptr;
            int act = actions ? actions[i] : -1;
            bool applied = (actions != nullptr) && game.apply_action_fast(act, true, mask_ptr);

            bool is_done = false;
            float reward = 0.0f;

            if (!applied && !game.is_terminal()) {
                // Illegal action penalty
                reward = -1.0f;
                is_done = true;
                game.reset();
                if (mask_ptr) {
                    std::memcpy(mask_ptr, init.action_mask, NUM_ACTIONS);
                }
            } else if (game.is_terminal()) {
                is_done = true;
                reward = game.get_reward(player_who_moved);
                game.reset(); // Auto-reset for continuous RL rollouts
                if (mask_ptr) {
                    std::memcpy(mask_ptr, init.action_mask, NUM_ACTIONS);
                }
            } else {
                is_done = false;
                reward = 0.0f;
            }

            if (out_rewards) out_rewards[i] = reward;
            if (out_dones) out_dones[i] = is_done ? 1 : 0;

            // Export next observation directly into memory
            if (out_obs) {
                if (is_done) {
                    std::memcpy(out_obs + i * (5 * 8 * 8), init.obs_8x8, 5 * 8 * 8 * sizeof(float));
                } else {
                    game.board.get_observation_8x8(out_obs + i * (5 * 8 * 8), true);
                }
            }
        }
    });
}

void VectorizedEnv::reset_all_16ch(float* out_obs, uint8_t* out_masks) {
    const auto& init = get_initial_state();
    get_global_thread_pool().parallel_for(num_envs_, [this, &init, out_obs, out_masks](int start, int end) {
        for (int i = start; i < end; ++i) {
            envs_[i].reset();
            if (out_obs) {
                std::memcpy(out_obs + i * (16 * 8 * 8), init.obs_16x8x8, 16 * 8 * 8 * sizeof(float));
            }
            if (out_masks) {
                std::memcpy(out_masks + i * NUM_ACTIONS, init.action_mask, NUM_ACTIONS);
            }
        }
    });
}

void VectorizedEnv::step_16ch(
    const int* actions,
    float* out_rewards,
    uint8_t* out_dones,
    float* out_obs,
    uint8_t* out_masks,
    float* out_aux_scores
) {
    const auto& init = get_initial_state();
    get_global_thread_pool().parallel_for(num_envs_, [this, &init, actions, out_rewards, out_dones, out_obs, out_masks, out_aux_scores](int start, int end) {
        for (int i = start; i < end; ++i) {
            Game& game = envs_[i];
            Side player_who_moved = game.side_to_move();

            uint32_t prev_my = game.board.men[player_who_moved];
            uint32_t prev_opp = game.board.men[opponent(player_who_moved)];

            uint8_t* mask_ptr = out_masks ? (out_masks + i * NUM_ACTIONS) : nullptr;
            int act = actions ? actions[i] : -1;
            bool applied = (actions != nullptr) && game.apply_action_fast(act, true, mask_ptr);

            bool is_done = false;
            float reward = 0.0f;

            if (!applied && !game.is_terminal()) {
                reward = -1.0f;
                is_done = true;
                game.reset();
                if (mask_ptr) {
                    std::memcpy(mask_ptr, init.action_mask, NUM_ACTIONS);
                }
            } else if (game.is_terminal()) {
                is_done = true;
                reward = game.get_reward(player_who_moved);
                game.reset();
                if (mask_ptr) {
                    std::memcpy(mask_ptr, init.action_mask, NUM_ACTIONS);
                }
            } else {
                is_done = false;
                reward = 0.0f;
            }

            if (out_rewards) out_rewards[i] = reward;
            if (out_dones) out_dones[i] = is_done ? 1 : 0;

            if (out_aux_scores) {
                if (is_done) {
                    out_aux_scores[i] = 0.0f;
                } else {
                    Side next_side = game.side_to_move();
                    int my_cnt = popcount32(game.board.pieces(next_side));
                    int opp_cnt = popcount32(game.board.pieces(opponent(next_side)));
                    out_aux_scores[i] = static_cast<float>(opp_cnt - my_cnt) / 12.0f;
                }
            }

            if (out_obs) {
                if (is_done) {
                    std::memcpy(out_obs + i * (16 * 8 * 8), init.obs_16x8x8, 16 * 8 * 8 * sizeof(float));
                } else {
                    Side next_side = game.side_to_move();
                    uint32_t p_my = (next_side == player_who_moved) ? prev_my : prev_opp;
                    uint32_t p_opp = (next_side == player_who_moved) ? prev_opp : prev_my;
                    game.board.get_observation_16x8x8(out_obs + i * (16 * 8 * 8), p_my, p_opp, max_halfmoves_, true);
                }
            }
        }
    });
}

} // namespace poddavki
