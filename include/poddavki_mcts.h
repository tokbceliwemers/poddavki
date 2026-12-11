#pragma once

#include "poddavki_game.h"
#include <memory>
#include <vector>
#include <random>

namespace poddavki {

struct MCTSNode {
    Move move;
    int action_id;
    Side player_to_move;
    float prior;
    int visit_count;
    float value_sum;
    bool is_terminal;
    GameResult terminal_result;

    std::vector<std::unique_ptr<MCTSNode>> children;

    MCTSNode(const Move& m, int act, Side side, float p = 1.0f)
        : move(m), action_id(act), player_to_move(side), prior(p),
          visit_count(0), value_sum(0.0f), is_terminal(false), terminal_result(RESULT_ONGOING) {}

    inline float q_value() const {
        return visit_count > 0 ? (value_sum / static_cast<float>(visit_count)) : 0.0f;
    }
};

struct TrainingSample {
    std::array<float, 5 * 8 * 8> observation; // 8x8 canonical planes
    std::array<float, NUM_ACTIONS> policy;     // Action probabilities
    float value;                              // Final outcome from current player perspective
};

class MCTS {
public:
    explicit MCTS(int num_simulations = 800, float c_puct = 1.5f);

    // Search and return best action
    int search(Game& root_game);

    // Get probability distribution over 1024 actions
    void get_policy(std::array<float, NUM_ACTIONS>& out_policy, float temperature = 1.0f) const;

    // Run a full self-play game and collect training samples
    static std::vector<TrainingSample> run_self_play_game(int num_simulations = 400, float c_puct = 1.5f, uint32_t seed = 42);

private:
    float simulate_rollout(Game& game, int max_steps = 60);
    MCTSNode* select_child(MCTSNode* node);
    void expand_node(MCTSNode* node, const Game& game);

    int num_simulations_;
    float c_puct_;
    std::unique_ptr<MCTSNode> root_;
    std::mt19937 rng_;
};

} // namespace poddavki
