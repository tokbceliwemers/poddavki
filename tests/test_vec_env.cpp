#include "poddavki_vec_env.h"
#include <iostream>
#include <cassert>
#include <vector>

using namespace poddavki;

#define TEST_ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "FAIL: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            std::exit(1); \
        } \
    } while (0)

void test_vec_env_creation_and_reset() {
    std::cout << "  [1/4] VecEnv Creation & Memory Contiguity... ";
    const int N = 128;
    VectorizedEnv vec(N, 200);
    TEST_ASSERT(vec.num_envs() == N, "num_envs mismatch");

    std::vector<float> obs(N * 5 * 8 * 8);
    std::vector<uint8_t> masks(N * NUM_ACTIONS);

    vec.reset_all(obs.data(), masks.data());

    // Check each env in batch is correctly initialized to standard initial position
    for (int i = 0; i < N; ++i) {
        Game& g = vec.get_env(i);
        TEST_ASSERT(popcount32(g.board.men[WHITE]) == 12, "White must have 12 men");
        TEST_ASSERT(popcount32(g.board.men[BLACK]) == 12, "Black must have 12 men");
        TEST_ASSERT(g.side_to_move() == WHITE, "Must start as White");

        // Action mask must have exactly 7 legal actions
        int legal_count = 0;
        for (int a = 0; a < NUM_ACTIONS; ++a) {
            if (masks[i * NUM_ACTIONS + a]) legal_count++;
        }
        TEST_ASSERT(legal_count == 7, "Each env mask must have exactly 7 legal moves");
    }
    std::cout << "PASSED\n";
}

void test_parallel_step_consistency() {
    std::cout << "  [2/4] Parallel Step Consistency vs Single Games... ";
    const int N = 64;
    VectorizedEnv vec(N, 200);
    std::vector<Game> reference_games(N);

    std::vector<float> obs(N * 5 * 8 * 8);
    std::vector<uint8_t> masks(N * NUM_ACTIONS);
    std::vector<float> rewards(N);
    std::vector<uint8_t> dones(N);
    std::vector<int> actions(N);

    vec.reset_all(obs.data(), masks.data());
    for (int i = 0; i < N; ++i) reference_games[i].reset();

    // Pick first legal action for each
    for (int i = 0; i < N; ++i) {
        MoveList moves;
        reference_games[i].get_legal_moves(moves);
        actions[i] = moves[i % moves.size()].action_id();
        reference_games[i].apply_action(actions[i]);
    }

    vec.step(actions.data(), rewards.data(), dones.data(), obs.data(), masks.data());

    for (int i = 0; i < N; ++i) {
        TEST_ASSERT(vec.get_env(i).board.zobrist_hash == reference_games[i].board.zobrist_hash,
                    "VecEnv board state must match reference game");
    }
    std::cout << "PASSED\n";
}

void test_auto_reset_on_terminal() {
    std::cout << "  [3/4] Auto-Reset Behavior On Terminal State... ";
    const int N = 4;
    VectorizedEnv vec(N, 5); // Max 5 halfmoves to force fast draw

    std::vector<float> obs(N * 5 * 8 * 8);
    std::vector<uint8_t> masks(N * NUM_ACTIONS);
    std::vector<float> rewards(N);
    std::vector<uint8_t> dones(N);
    std::vector<int> actions(N);

    vec.reset_all(obs.data(), masks.data());

    bool saw_done = false;
    for (int step = 0; step < 20; ++step) {
        for (int i = 0; i < N; ++i) {
            MoveList moves;
            vec.get_env(i).get_legal_moves(moves);
            actions[i] = moves.empty() ? 0 : moves[0].action_id();
        }
        vec.step(actions.data(), rewards.data(), dones.data(), obs.data(), masks.data());

        for (int i = 0; i < N; ++i) {
            if (dones[i]) {
                saw_done = true;
                // Once done is flagged, env was auto-reset -> ply count must be 0!
                TEST_ASSERT(vec.get_env(i).board.ply_count == 0, "Finished game must be auto-reset to ply 0");
            }
        }
        if (saw_done) break;
    }
    TEST_ASSERT(saw_done, "Terminal state was triggered and auto-reset");
    std::cout << "PASSED\n";
}

void test_high_concurrency_stress() {
    std::cout << "  [4/4] High-Concurrency Stress Test (2,048 envs x 50 steps)... ";
    const int N = 2048;
    VectorizedEnv vec(N, 150);

    std::vector<float> obs(N * 5 * 8 * 8);
    std::vector<uint8_t> masks(N * NUM_ACTIONS);
    std::vector<float> rewards(N);
    std::vector<uint8_t> dones(N);
    std::vector<int> actions(N);

    vec.reset_all(obs.data(), masks.data());

    for (int step = 0; step < 50; ++step) {
        for (int i = 0; i < N; ++i) {
            // Find first legal action from mask
            int act = 0;
            for (int a = 0; a < NUM_ACTIONS; ++a) {
                if (masks[i * NUM_ACTIONS + a]) {
                    act = a;
                    break;
                }
            }
            actions[i] = act;
        }
        vec.step(actions.data(), rewards.data(), dones.data(), obs.data(), masks.data());
    }
    std::cout << "PASSED (102,400 steps completed without error)\n";
}

int main() {
    std::cout << "====================================================\n";
    std::cout << "    SUITE 2: VECTORIZED ENVIRONMENT C++ TESTS       \n";
    std::cout << "====================================================\n";

    test_vec_env_creation_and_reset();
    test_parallel_step_consistency();
    test_auto_reset_on_terminal();
    test_high_concurrency_stress();

    std::cout << "====================================================\n";
    std::cout << "  >>> ALL 4 VECENV TESTS PASSED! <<<                \n";
    std::cout << "====================================================\n";
    return 0;
}
