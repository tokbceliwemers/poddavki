#pragma once

#include "poddavki_board.h"
#include "poddavki_move.h"
#include <iostream>

namespace poddavki {

// Move generator
void generate_legal_moves(const Board& board, MoveList& out_moves);
bool has_any_capture(const Board& board);
bool has_any_legal_move(const Board& board);

// Make and unmake move on board
void apply_move(Board& board, const Move& move);

// Perft verification
uint64_t perft(Board& board, int depth);
uint64_t perft_divide(Board& board, int depth, std::ostream& os);

} // namespace poddavki
