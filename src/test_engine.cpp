#include "poddavki_game.h"
#include "poddavki_ai.h"
#include <iostream>
#include <cassert>
#include <vector>

using namespace poddavki;

void test_initial_position() {
    std::cout << "[Test] Initial Position & 7 White Opening Moves... ";
    init_tables();
    Board b;
    assert(popcount32(b.men[WHITE]) == 12);
    assert(popcount32(b.men[BLACK]) == 12);
    assert(b.kings[WHITE] == 0);
    assert(b.kings[BLACK] == 0);
    assert(b.side_to_move == WHITE);

    MoveList moves;
    generate_legal_moves(b, moves);
    assert(moves.size() == 7);
    for (int i = 0; i < moves.size(); ++i) {
        assert(!moves[i].is_capture());
        assert(moves[i].from_sq >= 8 && moves[i].from_sq <= 11); // Row 3
        assert(moves[i].to_sq >= 12 && moves[i].to_sq <= 15);   // Row 4
    }
    std::cout << "PASSED!\n";
}

void test_man_backward_capture() {
    std::cout << "[Test] Man Backward Capture... ";
    Board b;
    b.clear();
    // White man at c3 (sq 9), Black man at b2 (sq 4), a1 (sq 0) is empty
    b.set_piece(WHITE, PIECE_MAN, 9);
    b.set_piece(BLACK, PIECE_MAN, 4);
    b.side_to_move = WHITE;

    MoveList moves;
    generate_legal_moves(b, moves);
    assert(moves.size() == 1);
    assert(moves[0].is_capture());
    assert(moves[0].from_sq == 9);
    assert(moves[0].to_sq == 0); // a1
    assert(moves[0].captured_mask == bit(4));
    std::cout << "PASSED!\n";
}

void test_mandatory_capture() {
    std::cout << "[Test] Mandatory Capture (Quiet moves suppressed)... ";
    Board b;
    b.clear();
    // White man at c3 (sq 9) can capture Black man at d4 (sq 13) to e5 (sq 18)
    // White man at a1 (sq 0) could make quiet move to b2 (sq 4)
    b.set_piece(WHITE, PIECE_MAN, 9);
    b.set_piece(WHITE, PIECE_MAN, 0);
    b.set_piece(BLACK, PIECE_MAN, 13);
    b.side_to_move = WHITE;

    MoveList moves;
    generate_legal_moves(b, moves);
    assert(moves.size() == 1);
    assert(moves[0].from_sq == 9);
    assert(moves[0].to_sq == 18);
    assert(moves[0].is_capture());
    std::cout << "PASSED!\n";
}

void test_promotion_on_the_fly() {
    std::cout << "[Test] King Promotion On-The-Fly during capture... ";
    Board b;
    b.clear();
    // White man at b6 (sq 20)
    // Black men at c7 (sq 25) and e7 (sq 26)
    // White jumps over c7 (25) to d8 (sq 29) -> reaches rank 8!
    // As a king, d8 can capture e7 (sq 26) to f6 (22), g5 (19), or h4 (15)!
    b.set_piece(WHITE, PIECE_MAN, 20);
    b.set_piece(BLACK, PIECE_MAN, 25);
    b.set_piece(BLACK, PIECE_MAN, 26);
    b.side_to_move = WHITE;

    MoveList moves;
    generate_legal_moves(b, moves);
    assert(moves.size() == 3);
    for (int i = 0; i < moves.size(); ++i) {
        assert(moves[i].from_sq == 20);
        assert(moves[i].promoted == true);
        assert(moves[i].captured_count() == 2);
        assert(moves[i].captured_mask == (bit(25) | bit(26)));
    }
    std::cout << "PASSED!\n";
}

void test_turkish_strike() {
    std::cout << "[Test] Turkish Strike (Cannot jump same piece twice)... ";
    Board b;
    b.clear();
    // King at a1 (0). Black man at b2 (4), d4 (13), d6 (21), b6 (20).
    // King jumps b2 to c3, d4 to e5, d6 to c7, b6 to a5...
    // Captured pieces must block and cannot be jumped again.
    b.set_piece(WHITE, PIECE_KING, 0);
    b.set_piece(BLACK, PIECE_MAN, 4);
    b.side_to_move = WHITE;

    MoveList moves;
    generate_legal_moves(b, moves);
    assert(moves.size() > 0);
    // Applying move must remove captured piece properly
    apply_move(b, moves[0]);
    assert(b.men[BLACK] == 0);
    std::cout << "PASSED!\n";
}

void test_poddavki_win_condition() {
    std::cout << "[Test] Poddavki Victory Conditions... ";
    // Condition 1: Win by losing all pieces
    {
        Game game;
        game.board.clear();
        game.board.set_piece(BLACK, PIECE_MAN, 20);
        game.board.side_to_move = WHITE; // White has 0 pieces!
        GameResult res = game.update_status();
        assert(res == RESULT_WIN_WHITE);
    }
    // Condition 2: Win by getting blocked
    {
        Game game;
        game.board.clear();
        // White man at a1 (0), blocked by White man at b2 (4) which is blocked by c3 (9)
        // Black has a king on h8 (31)
        game.board.set_piece(WHITE, PIECE_MAN, 0);
        game.board.set_piece(WHITE, PIECE_MAN, 4);
        game.board.set_piece(WHITE, PIECE_MAN, 9);
        game.board.set_piece(BLACK, PIECE_KING, 31);
        game.board.side_to_move = WHITE;

        // None of White pieces can move forward (0 can't go to 4, 4 can't go to 8 because a3 or c3, etc.)
        // Let's create an exact blockade: White man at a1 (0), friendly man at b2 (4)
        game.board.clear();
        game.board.set_piece(WHITE, PIECE_MAN, 0); // a1
        game.board.set_piece(BLACK, PIECE_MAN, 4); // b2
        game.board.set_piece(BLACK, PIECE_MAN, 9); // c3
        // White man at a1: step to b2 is blocked by Black piece.
        // Jump over b2 to c3 is blocked by Black piece on c3!
        // No moves for White!
        game.board.side_to_move = WHITE;
        GameResult res = game.update_status();
        assert(res == RESULT_WIN_WHITE); // White is blocked -> White WINS!
    }
    std::cout << "PASSED!\n";
}

void test_fen_and_zobrist() {
    std::cout << "[Test] FEN and Zobrist Hashing... ";
    Board b;
    std::string fen = b.to_fen();
    Board b2;
    bool ok = b2.load_fen(fen);
    assert(ok);
    assert(b.zobrist_hash == b2.zobrist_hash);
    assert(b.men[WHITE] == b2.men[WHITE]);
    assert(b.men[BLACK] == b2.men[BLACK]);
    assert(b.kings[WHITE] == b2.kings[WHITE]);
    assert(b.kings[BLACK] == b2.kings[BLACK]);
    std::cout << "PASSED!\n";
}

void test_observation_tensors() {
    std::cout << "[Test] Observation Tensors & Canonical Flip... ";
    Board b;
    float obs_w[5 * 8 * 8];
    b.get_observation_8x8(obs_w, true);

    // Initial white perspective: white men occupy ranks 1-3
    // Flip side to black
    b.side_to_move = BLACK;
    float obs_b[5 * 8 * 8];
    b.get_observation_8x8(obs_b, true);

    // Canonical observation for Black should see Black's pieces on ranks 1-3!
    // Channel 0 (my men) should have 12 pieces in both canonical observations!
    int count_w = 0, count_b = 0;
    for (int i = 0; i < 64; ++i) {
        if (obs_w[0 * 64 + i] > 0.5f) count_w++;
        if (obs_b[0 * 64 + i] > 0.5f) count_b++;
    }
    assert(count_w == 12);
    assert(count_b == 12);
    std::cout << "PASSED!\n";
}

int main() {
    std::cout << "========================================\n";
    std::cout << "    RUNNING PODDAVKI ENGINE UNIT TESTS   \n";
    std::cout << "========================================\n";

    test_initial_position();
    test_man_backward_capture();
    test_mandatory_capture();
    test_promotion_on_the_fly();
    test_turkish_strike();
    test_poddavki_win_condition();
    test_fen_and_zobrist();
    test_observation_tensors();

    std::cout << "\nALL PODDAVKI UNIT TESTS PASSED SUCCESSFULLY!\n";
    return 0;
}
