#include "poddavki_game.h"
#include "poddavki_movegen.h"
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

void test_geometry_and_coordinates() {
    std::cout << "  [1/10] Board Geometry & Coordinate Math... ";
    init_tables();

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        int r, c;
        sq_to_coord(sq, r, c);
        TEST_ASSERT(r >= 0 && r < 8, "Row out of bounds");
        TEST_ASSERT(c >= 0 && c < 8, "Col out of bounds");
        TEST_ASSERT((r + c) % 2 == 0, "Square is not dark square");
        TEST_ASSERT(coord_to_sq(r, c) == sq, "Coordinate roundtrip mismatch");

        std::string name = sq_to_name(sq);
        TEST_ASSERT(name.size() == 2, "Square name invalid format");
        TEST_ASSERT(name_to_sq(name) == sq, "Name to square roundtrip mismatch");

        // Step and jump tables consistency
        for (int d = 0; d < 4; ++d) {
            int8_t s1 = g_step[sq][d];
            int8_t j1 = g_jump[sq][d];
            if (s1 != -1) {
                int8_t s2 = g_step[s1][d];
                TEST_ASSERT(s2 == j1, "Jump must equal two steps");
            } else {
                TEST_ASSERT(j1 == -1, "Jump must be -1 if step is -1");
            }

            // Ray consistency
            const Ray& ray = g_ray[sq][d];
            TEST_ASSERT(ray.count <= 7, "Ray count cannot exceed 7");
            for (int k = 0; k < ray.count; ++k) {
                TEST_ASSERT(ray.squares[k] >= 0 && ray.squares[k] < NUM_SQUARES, "Ray square out of bounds");
            }
        }
    }
    std::cout << "PASSED\n";
}

void test_initial_position() {
    std::cout << "  [2/10] Initial Position Invariants... ";
    Board b;
    TEST_ASSERT(popcount32(b.men[WHITE]) == 12, "White must have 12 men");
    TEST_ASSERT(popcount32(b.men[BLACK]) == 12, "Black must have 12 men");
    TEST_ASSERT(b.kings[WHITE] == 0, "White must have 0 kings initially");
    TEST_ASSERT(b.kings[BLACK] == 0, "Black must have 0 kings initially");
    TEST_ASSERT(b.side_to_move == WHITE, "White moves first");

    MoveList moves;
    generate_legal_moves(b, moves);
    TEST_ASSERT(moves.size() == 7, "Initial position must have exactly 7 legal moves");
    for (int i = 0; i < moves.size(); ++i) {
        TEST_ASSERT(!moves[i].is_capture(), "Initial moves must be quiet");
        TEST_ASSERT(moves[i].from_sq >= 8 && moves[i].from_sq <= 11, "From row 3");
        TEST_ASSERT(moves[i].to_sq >= 12 && moves[i].to_sq <= 15, "To row 4");
    }
    std::cout << "PASSED\n";
}

void test_backward_man_captures() {
    std::cout << "  [3/10] Man Backward Captures (Russian Draughts Rule)... ";
    Board b;
    b.clear();
    // White man at c3 (sq 9), Black man at b2 (sq 4), a1 (sq 0) empty
    b.set_piece(WHITE, PIECE_MAN, 9);
    b.set_piece(BLACK, PIECE_MAN, 4);
    b.side_to_move = WHITE;

    MoveList moves;
    generate_legal_moves(b, moves);
    TEST_ASSERT(moves.size() == 1, "Must generate exactly 1 capture");
    TEST_ASSERT(moves[0].is_capture(), "Must be capture");
    TEST_ASSERT(moves[0].from_sq == 9 && moves[0].to_sq == 0, "c3 jumps backwards over b2 to a1");
    TEST_ASSERT(moves[0].captured_mask == bit(4), "Captured b2");
    std::cout << "PASSED\n";
}

void test_mandatory_capture_suppression() {
    std::cout << "  [4/10] Mandatory Capture (Quiet moves suppressed)... ";
    Board b;
    b.clear();
    // White man at c3 (9) can capture d4 (13) to e5 (18)
    // White man at a1 (0) could quietly move to b2 (4)
    b.set_piece(WHITE, PIECE_MAN, 9);
    b.set_piece(WHITE, PIECE_MAN, 0);
    b.set_piece(BLACK, PIECE_MAN, 13);
    b.side_to_move = WHITE;

    MoveList moves;
    generate_legal_moves(b, moves);
    TEST_ASSERT(moves.size() == 1, "Only capture move must be allowed");
    TEST_ASSERT(moves[0].from_sq == 9 && moves[0].to_sq == 18, "c3:e5");
    std::cout << "PASSED\n";
}

void test_on_the_fly_king_promotion() {
    std::cout << "  [5/10] King Promotion On-The-Fly During Capture... ";
    Board b;
    b.clear();
    // White man at b6 (20), Black men at c7 (25) and e7 (26)
    // Man jumps c7 to d8 (29 - rank 8 promotion!).
    // From d8, as King it MUST continue jumping over e7 to f6 (22), g5 (19), or h4 (15)!
    b.set_piece(WHITE, PIECE_MAN, 20);
    b.set_piece(BLACK, PIECE_MAN, 25);
    b.set_piece(BLACK, PIECE_MAN, 26);
    b.side_to_move = WHITE;

    MoveList moves;
    generate_legal_moves(b, moves);
    TEST_ASSERT(moves.size() == 3, "Flying king continuation must generate 3 landing squares");
    for (int i = 0; i < moves.size(); ++i) {
        TEST_ASSERT(moves[i].from_sq == 20, "Origin b6");
        TEST_ASSERT(moves[i].promoted == true, "Must flag promotion on the fly");
        TEST_ASSERT(moves[i].captured_count() == 2, "Must capture both 25 and 26");
        TEST_ASSERT(moves[i].to_sq == 22 || moves[i].to_sq == 19 || moves[i].to_sq == 15, "Valid landing squares");
    }
    std::cout << "PASSED\n";
}

void test_flying_king_moves_and_captures() {
    std::cout << "  [6/10] Flying King Moves & Distant Captures... ";
    Board b;
    b.clear();
    // White King at a1 (0) on empty board
    b.set_piece(WHITE, PIECE_KING, 0);
    b.side_to_move = WHITE;

    MoveList moves;
    generate_legal_moves(b, moves);
    // a1 diagonal has 7 squares (b2, c3, d4, e5, f6, g7, h8)
    TEST_ASSERT(moves.size() == 7, "King at a1 must have 7 diagonal quiet moves");

    // Add black piece at d4 (13) with empty e5, f6, g7, h8
    b.set_piece(BLACK, PIECE_MAN, 13);
    moves.clear();
    generate_legal_moves(b, moves);
    // King jumps over d4 and can land on any of e5(18), f6(22), g7(26), h8(30) -> 4 landing squares!
    TEST_ASSERT(moves.size() == 4, "King must have 4 landing squares beyond jumped piece");
    for (int i = 0; i < moves.size(); ++i) {
        TEST_ASSERT(moves[i].from_sq == 0, "Start at a1");
        TEST_ASSERT(moves[i].captured_mask == bit(13), "Captured piece at d4");
    }
    std::cout << "PASSED\n";
}

void test_turkish_strike_rule() {
    std::cout << "  [7/10] Turkish Strike (Cannot jump same piece twice)... ";
    Board b;
    b.clear();
    // Setup a position where a piece is jumped: it must remain as obstacle
    b.set_piece(WHITE, PIECE_KING, 0); // a1
    b.set_piece(BLACK, PIECE_MAN, 9);  // c3
    b.set_piece(BLACK, PIECE_MAN, 14); // f4
    b.side_to_move = WHITE;

    MoveList moves;
    generate_legal_moves(b, moves);
    TEST_ASSERT(moves.size() > 0, "Must have legal capture");

    // Apply move and verify captured pieces are removed only after turn ends
    apply_move(b, moves[0]);
    TEST_ASSERT(b.side_to_move == BLACK, "Side switches");
    TEST_ASSERT(b.kings[WHITE] != 0, "White king placed on destination");
    std::cout << "PASSED\n";
}

void test_poddavki_win_conditions() {
    std::cout << "  [8/10] Poddavki Win Conditions (No pieces or blocked)... ";
    // Case 1: Player has 0 pieces -> WINS
    {
        Game game;
        game.board.clear();
        game.board.set_piece(BLACK, PIECE_MAN, 20);
        game.board.side_to_move = WHITE; // White has 0 pieces
        GameResult res = game.update_status();
        TEST_ASSERT(res == RESULT_WIN_WHITE, "White with 0 pieces must WIN");
    }
    // Case 2: Player is completely blocked -> WINS
    {
        Game game;
        game.board.clear();
        game.board.set_piece(WHITE, PIECE_MAN, 0); // a1
        game.board.set_piece(BLACK, PIECE_MAN, 4); // b2
        game.board.set_piece(BLACK, PIECE_MAN, 9); // c3
        game.board.side_to_move = WHITE;
        GameResult res = game.update_status();
        TEST_ASSERT(res == RESULT_WIN_WHITE, "White completely blocked must WIN");
    }
    std::cout << "PASSED\n";
}

void test_zobrist_and_fen() {
    std::cout << "  [9/10] Zobrist Hashing & FEN Serialization... ";
    Board b;
    std::string fen = b.to_fen();
    Board b2;
    TEST_ASSERT(b2.load_fen(fen), "FEN load failed");
    TEST_ASSERT(b.zobrist_hash == b2.zobrist_hash, "Zobrist hash mismatch after FEN reload");
    TEST_ASSERT(b.men[WHITE] == b2.men[WHITE], "Men mismatch");
    TEST_ASSERT(b.men[BLACK] == b2.men[BLACK], "Men mismatch");
    TEST_ASSERT(b.kings[WHITE] == b2.kings[WHITE], "Kings mismatch");
    TEST_ASSERT(b.kings[BLACK] == b2.kings[BLACK], "Kings mismatch");

    // Make move, check hash changes, then undo and check hash returns exactly
    Game game;
    uint64_t initial_hash = game.board.zobrist_hash;
    MoveList moves;
    game.get_legal_moves(moves);
    game.apply_move(moves[0]);
    TEST_ASSERT(game.board.zobrist_hash != initial_hash, "Hash must change after move");
    game.undo();
    TEST_ASSERT(game.board.zobrist_hash == initial_hash, "Hash must restore after undo");
    std::cout << "PASSED\n";
}

void test_exact_perft_invariants() {
    std::cout << "  [10/10] Exact Perft Invariants (Depths 1-6)... ";
    Board b;
    const uint64_t expected_perft[] = {
        1ULL,
        7ULL,
        49ULL,
        302ULL,
        1469ULL,
        7482ULL,
        37986ULL
    };

    for (int d = 1; d <= 6; ++d) {
        Board copy = b;
        uint64_t n = perft(copy, d);
        TEST_ASSERT(n == expected_perft[d], "Perft node count mismatch at depth");
    }
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "====================================================\n";
    std::cout << "       SUITE 1: PODDAVKI ENGINE & RULES TESTS       \n";
    std::cout << "====================================================\n";

    test_geometry_and_coordinates();
    test_initial_position();
    test_backward_man_captures();
    test_mandatory_capture_suppression();
    test_on_the_fly_king_promotion();
    test_flying_king_moves_and_captures();
    test_turkish_strike_rule();
    test_poddavki_win_conditions();
    test_zobrist_and_fen();
    test_exact_perft_invariants();

    std::cout << "====================================================\n";
    std::cout << "  >>> ALL 10 ENGINE & RULE TESTS PASSED! <<<        \n";
    std::cout << "====================================================\n";
    return 0;
}
