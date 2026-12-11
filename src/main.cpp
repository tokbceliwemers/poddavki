#include "poddavki_game.h"
#include "poddavki_ai.h"
#include "poddavki_mcts.h"
#include <iostream>
#include <string>
#include <chrono>
#include <fstream>

using namespace poddavki;

void print_help() {
    std::cout << "====================================================\n"
              << "          PODDAVKI C++ ENGINE & AI TRAINER          \n"
              << "====================================================\n"
              << "Usage: poddavki [command] [options]\n\n"
              << "Commands:\n"
              << "  play [human|ai] [depth]    Play against AI or watch AI vs AI\n"
              << "  perft <depth>              Run move generation performance test\n"
              << "  bench                      Run speed benchmarks (movegen & perft)\n"
              << "  selfplay <games> <sims>    Generate MCTS self-play training data\n"
              << "  help                       Show this help message\n\n"
              << "Examples:\n"
              << "  poddavki play human 6      Play as White vs Depth 6 AI\n"
              << "  poddavki play ai 6         Watch AI vs AI (depth 6)\n"
              << "  poddavki perft 6           Count all positions at depth 6\n"
              << "  poddavki bench             Run perft speed benchmark\n"
              << "====================================================\n";
}

void cmd_perft(int depth) {
    init_tables();
    Board b;
    std::cout << "Starting Perft to depth " << depth << " from standard initial position...\n";
    auto start = std::chrono::high_resolution_clock::now();
    uint64_t nodes = perft_divide(b, depth, std::cout);
    auto end = std::chrono::high_resolution_clock::now();
    double secs = std::chrono::duration<double>(end - start).count();

    std::cout << "Leaf nodes: " << nodes << "\n"
              << "Time taken: " << secs << " seconds\n"
              << "Speed: " << static_cast<uint64_t>(nodes / (secs > 0 ? secs : 0.001)) << " nodes/sec\n";
}

void cmd_bench() {
    init_tables();
    std::cout << "Running Poddavki Engine Benchmark...\n";
    for (int d = 1; d <= 6; ++d) {
        Board b;
        auto t0 = std::chrono::high_resolution_clock::now();
        uint64_t n = perft(b, d);
        auto t1 = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double nps = n / (dt > 0 ? dt : 0.000001);
        std::cout << "Depth " << d << ": " << n << " nodes in "
                  << dt << "s (" << static_cast<uint64_t>(nps) << " nodes/sec)\n";
    }
}

void cmd_play(const std::string& mode, int depth) {
    init_tables();
    Game game;
    AlphaBetaAI ai(depth, 1000);

    bool human_white = (mode == "human");
    bool human_black = false; // By default AI plays Black if human is White
    bool ai_vs_ai = (mode == "ai");

    std::cout << "Starting game in " << (ai_vs_ai ? "AI vs AI" : "Human vs AI") << " mode...\n";
    std::cout << "Goal in Poddavki: Lose all your pieces or be blocked to WIN!\n\n";

    while (!game.is_terminal()) {
        std::cout << game.board.render_string() << "\n";

        MoveList moves;
        game.get_legal_moves(moves);
        if (moves.empty()) break;

        bool is_human_turn = (!ai_vs_ai) && ((game.side_to_move() == WHITE && human_white) ||
                                              (game.side_to_move() == BLACK && human_black));

        Move chosen_move;
        if (is_human_turn) {
            std::cout << "Legal moves:\n";
            for (int i = 0; i < moves.size(); ++i) {
                std::cout << "  [" << (int)i << "] " << moves[i].to_string()
                          << " (action " << moves[i].action_id() << ")\n";
            }
            std::cout << "Enter move index or notation (e.g. 0 or a3-b4): ";
            std::string input;
            if (!(std::cin >> input)) break;

            int idx = -1;
            try {
                idx = std::stoi(input);
            } catch (...) {
                idx = -1;
            }

            if (idx >= 0 && idx < moves.size()) {
                chosen_move = moves[idx];
            } else {
                // Match by string
                bool found = false;
                for (int i = 0; i < moves.size(); ++i) {
                    if (moves[i].to_string() == input) {
                        chosen_move = moves[i];
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    std::cout << "Invalid move, try again.\n";
                    continue;
                }
            }
        } else {
            std::cout << "AI (" << (game.side_to_move() == WHITE ? "White" : "Black")
                      << ") is thinking...\n";
            auto t0 = std::chrono::steady_clock::now();
            chosen_move = ai.search(game);
            auto t1 = std::chrono::steady_clock::now();
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            std::cout << "AI chose move: " << chosen_move.to_string()
                      << " (nodes: " << ai.nodes_visited() << ", time: " << ms << "ms)\n";
        }

        game.apply_move(chosen_move);
    }

    std::cout << "\nGame finished!\n";
    std::cout << game.board.render_string() << "\n";
    GameResult res = game.result();
    if (res == RESULT_WIN_WHITE) {
        std::cout << ">>> WHITE WINS! (Gave away all pieces or locked) <<<\n";
    } else if (res == RESULT_WIN_BLACK) {
        std::cout << ">>> BLACK WINS! (Gave away all pieces or locked) <<<\n";
    } else if (res == RESULT_DRAW) {
        std::cout << ">>> GAME DRAWN! <<<\n";
    }
}

void cmd_selfplay(int games, int sims) {
    init_tables();
    std::cout << "Generating " << games << " self-play games using MCTS (" << sims << " sims)...\n";
    auto t0 = std::chrono::high_resolution_clock::now();

    size_t total_samples = 0;
    for (int g = 1; g <= games; ++g) {
        auto samples = MCTS::run_self_play_game(sims, 1.5f, static_cast<uint32_t>(g * 1337));
        total_samples += samples.size();
        if (g % 5 == 0 || g == games) {
            std::cout << "Game " << g << "/" << games << " completed (" << samples.size()
                      << " plies). Total samples: " << total_samples << "\n";
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Completed " << games << " games in " << secs << "s ("
              << (total_samples / (secs > 0 ? secs : 0.001)) << " samples/sec)\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_help();
        return 0;
    }

    std::string cmd = argv[1];
    if (cmd == "perft") {
        int depth = (argc >= 3) ? std::stoi(argv[2]) : 5;
        cmd_perft(depth);
    } else if (cmd == "bench") {
        cmd_bench();
    } else if (cmd == "play") {
        std::string mode = (argc >= 3) ? argv[2] : "human";
        int depth = (argc >= 4) ? std::stoi(argv[3]) : 6;
        cmd_play(mode, depth);
    } else if (cmd == "selfplay") {
        int games = (argc >= 3) ? std::stoi(argv[2]) : 5;
        int sims = (argc >= 4) ? std::stoi(argv[3]) : 200;
        cmd_selfplay(games, sims);
    } else {
        print_help();
    }

    return 0;
}
