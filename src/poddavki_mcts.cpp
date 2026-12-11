#include "poddavki_mcts.h"
#include <cmath>
#include <algorithm>

namespace poddavki {

MCTS::MCTS(int num_simulations, float c_puct)
    : num_simulations_(num_simulations), c_puct_(c_puct), rng_(std::random_device{}()) {}

void MCTS::expand_node(MCTSNode* node, const Game& game) {
    if (game.is_terminal()) {
        node->is_terminal = true;
        node->terminal_result = game.result();
        return;
    }

    MoveList legal_moves;
    game.get_legal_moves(legal_moves);

    if (legal_moves.empty()) {
        node->is_terminal = true;
        node->terminal_result = (game.side_to_move() == WHITE) ? RESULT_WIN_WHITE : RESULT_WIN_BLACK;
        return;
    }

    float prior = 1.0f / static_cast<float>(legal_moves.size());
    Side next_side = opponent(game.side_to_move());

    for (int i = 0; i < legal_moves.size(); ++i) {
        auto child = std::make_unique<MCTSNode>(
            legal_moves[i], legal_moves[i].action_id(), next_side, prior
        );
        node->children.push_back(std::move(child));
    }
}

MCTSNode* MCTS::select_child(MCTSNode* node) {
    MCTSNode* best_child = nullptr;
    float best_uct = -1e9f;
    float sqrt_total = std::sqrt(static_cast<float>(std::max(1, node->visit_count)));

    for (auto& child : node->children) {
        // Child's q_value is stored from the child player's perspective.
        // In zero-sum game, the parent's evaluation of choosing child is -child->q_value()
        float q_for_parent = -child->q_value();
        float uct = q_for_parent + c_puct_ * child->prior * sqrt_total / (1.0f + child->visit_count);
        if (uct > best_uct) {
            best_uct = uct;
            best_child = child.get();
        }
    }
    return best_child;
}

float MCTS::simulate_rollout(Game& game, int max_steps) {
    Side start_side = game.side_to_move();

    for (int step = 0; step < max_steps && !game.is_terminal(); ++step) {
        MoveList moves;
        game.get_legal_moves(moves);
        if (moves.empty()) break;

        // Fast random selection among legal moves
        std::uniform_int_distribution<int> dist(0, moves.size() - 1);
        int idx = dist(rng_);
        game.apply_move(moves[idx]);
    }

    return game.get_reward(start_side);
}

int MCTS::search(Game& root_game) {
    root_ = std::make_unique<MCTSNode>(Move(), -1, root_game.side_to_move(), 1.0f);
    expand_node(root_.get(), root_game);

    if (root_->children.empty()) {
        return -1;
    }
    if (root_->children.size() == 1) {
        return root_->children[0]->action_id;
    }

    for (int sim = 0; sim < num_simulations_; ++sim) {
        MCTSNode* node = root_.get();
        Game sim_game = root_game;
        std::vector<MCTSNode*> search_path = { node };

        // Selection
        while (!node->children.empty() && !node->is_terminal) {
            node = select_child(node);
            sim_game.apply_move(node->move);
            search_path.push_back(node);
        }

        // Expansion & Evaluation
        float leaf_value = 0.0f;
        if (node->is_terminal) {
            if (node->terminal_result == RESULT_WIN_WHITE) {
                leaf_value = (node->player_to_move == WHITE) ? +1.0f : -1.0f;
            } else if (node->terminal_result == RESULT_WIN_BLACK) {
                leaf_value = (node->player_to_move == BLACK) ? +1.0f : -1.0f;
            } else {
                leaf_value = 0.0f;
            }
        } else {
            expand_node(node, sim_game);
            leaf_value = simulate_rollout(sim_game);
        }

        // Backpropagation (negamax-style)
        for (int i = static_cast<int>(search_path.size()) - 1; i >= 0; --i) {
            search_path[i]->visit_count++;
            search_path[i]->value_sum += leaf_value;
            leaf_value = -leaf_value;
        }
    }

    // Return action with most visits
    int best_action = -1;
    int most_visits = -1;
    for (auto& child : root_->children) {
        if (child->visit_count > most_visits) {
            most_visits = child->visit_count;
            best_action = child->action_id;
        }
    }

    return best_action;
}

void MCTS::get_policy(std::array<float, NUM_ACTIONS>& out_policy, float temperature) const {
    out_policy.fill(0.0f);
    if (!root_ || root_->children.empty()) return;

    float sum = 0.0f;
    for (const auto& child : root_->children) {
        float p;
        if (temperature == 0.0f) {
            p = 0.0f; // Handled below
        } else {
            p = std::pow(static_cast<float>(child->visit_count), 1.0f / temperature);
        }
        out_policy[child->action_id] += p;
        sum += p;
    }

    if (temperature == 0.0f || sum == 0.0f) {
        int best_act = -1;
        int max_v = -1;
        for (const auto& child : root_->children) {
            if (child->visit_count > max_v) {
                max_v = child->visit_count;
                best_act = child->action_id;
            }
        }
        if (best_act >= 0) out_policy[best_act] = 1.0f;
    } else {
        for (float& p : out_policy) {
            p /= sum;
        }
    }
}

std::vector<TrainingSample> MCTS::run_self_play_game(int num_simulations, float c_puct, uint32_t seed) {
    std::vector<TrainingSample> samples;
    Game game;
    MCTS mcts(num_simulations, c_puct);
    if (seed != 0) mcts.rng_.seed(seed);

    std::vector<Side> turn_history;

    int move_count = 0;
    while (!game.is_terminal() && move_count < 250) {
        TrainingSample sample;
        game.board.get_observation_8x8(sample.observation.data(), true);

        float temp = (move_count < 15) ? 1.0f : 0.2f;
        int action = mcts.search(game);
        mcts.get_policy(sample.policy, temp);

        turn_history.push_back(game.side_to_move());
        samples.push_back(sample);

        if (action < 0 || !game.apply_action(action)) {
            break;
        }
        move_count++;
    }

    // Set values based on final game outcome
    GameResult res = game.result();
    for (size_t i = 0; i < samples.size(); ++i) {
        Side player = turn_history[i];
        if (res == RESULT_WIN_WHITE) {
            samples[i].value = (player == WHITE) ? 1.0f : -1.0f;
        } else if (res == RESULT_WIN_BLACK) {
            samples[i].value = (player == BLACK) ? 1.0f : -1.0f;
        } else {
            samples[i].value = 0.0f;
        }
    }

    return samples;
}

} // namespace poddavki
