import os
import sys
import unittest

os.environ["SDL_VIDEODRIVER"] = "dummy"

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(TEST_DIR, ".."))
GUI_DIR = os.path.join(PROJECT_ROOT, "gui")

for p in [PROJECT_ROOT, os.path.join(PROJECT_ROOT, "python"), GUI_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

import pygame
from app import (
    PoddavkiGUI,
    find_default_checkpoint,
    list_available_checkpoints,
    parse_fen_pieces,
    sq_to_coords,
    coords_to_sq,
    sq_to_alg,
)


class TestPoddavkiTournamentGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()

    def get_screen_pos_for_sq(self, gui: PoddavkiGUI, sq: int):
        """Helper to compute click position in center of square sq."""
        r, c = sq_to_coords(sq)
        x, y = gui.board_to_screen(r, c)
        return x + gui.sq_size // 2, y + gui.sq_size // 2

    def test_checkpoint_discovery_from_gui_folder(self):
        """Verify checkpoint resolution works when cwd is inside gui/ folder."""
        orig_cwd = os.getcwd()
        try:
            os.chdir(GUI_DIR)
            default_ckpt = find_default_checkpoint()
            self.assertTrue(os.path.isfile(default_ckpt), f"Checkpoint not found: {default_ckpt}")
            gui = PoddavkiGUI()
            self.assertIsNotNone(gui.net, "Neural network must load when initialized inside gui/ directory")
            self.assertIn(gui.ai_mode, ["INFINITE_MCTS", "NEURAL_NET"])
            gui.env.close()
        finally:
            os.chdir(orig_cwd)

    def test_fen_piece_parsing(self):
        """Verify parse_fen_pieces correctly extracts 12 White and 12 Black pieces."""
        gui = PoddavkiGUI()
        pieces = parse_fen_pieces(gui.env.to_fen())
        white_count = sum(1 for (s, k) in pieces.values() if s == 0)
        black_count = sum(1 for (s, k) in pieces.values() if s == 1)
        self.assertEqual(white_count, 12, "Must detect 12 White pieces")
        self.assertEqual(black_count, 12, "Must detect 12 Black pieces")
        for sq in range(12):
            self.assertEqual(pieces[sq], (0, False))
        for sq in range(20, 32):
            self.assertEqual(pieces[sq], (1, False))
        gui.env.close()

    def test_coordinate_transforms(self):
        """Verify 0..31 square to algebraic and 8x8 coordinates conversions."""
        self.assertEqual(sq_to_alg(0), "A1")
        self.assertEqual(sq_to_alg(8), "A3")
        self.assertEqual(sq_to_alg(9), "C3")
        self.assertEqual(sq_to_alg(13), "D4")
        self.assertEqual(sq_to_alg(20), "B6")
        self.assertEqual(sq_to_alg(31), "H8")

        for sq in range(32):
            r, c = sq_to_coords(sq)
            self.assertEqual(coords_to_sq(r, c), sq)

    def test_white_and_black_human_moves(self):
        """Verify both White and Black pieces can be selected and moved by human clicks."""
        gui = PoddavkiGUI()
        gui.ai_mode = "HUMAN"

        # 1. White moves 8 -> 12 (A3 -> B4)
        pos_8 = self.get_screen_pos_for_sq(gui, 8)
        gui.handle_board_click(pos_8)
        self.assertEqual(gui.selected_sq, 8, "White piece 8 must be selected")
        self.assertIn(12, gui.valid_destinations, "Square 12 must be a valid destination for piece 8")

        pos_12 = self.get_screen_pos_for_sq(gui, 12)
        gui.handle_board_click(pos_12)
        self.assertIsNone(gui.selected_sq, "Selection should clear after move")
        self.assertEqual(gui.last_move, (8, 12), "Last move must be recorded as (8, 12)")
        self.assertEqual(gui.env.side_to_move, 1, "Side to move must now be Black")

        # 2. Black moves 20 -> 16 (B6 -> A5)
        pos_20 = self.get_screen_pos_for_sq(gui, 20)
        gui.handle_board_click(pos_20)
        self.assertEqual(gui.selected_sq, 20, "Black piece 20 must be selected on Black turn")
        self.assertIn(16, gui.valid_destinations, "Square 16 must be a valid destination for piece 20")

        pos_16 = self.get_screen_pos_for_sq(gui, 16)
        gui.handle_board_click(pos_16)
        self.assertIsNone(gui.selected_sq, "Selection should clear after Black move")
        self.assertEqual(gui.last_move, (20, 16), "Last move must be recorded as (20, 16)")
        self.assertEqual(gui.env.side_to_move, 0, "Side to move must now be White")

        gui.env.close()

    def test_mandatory_capture_detection(self):
        """Verify mandatory captures are highlighted in absolute board coordinates."""
        gui = PoddavkiGUI()
        # White on square 9 (C3), Black on square 13 (D4).
        # White on 9 jumps over Black on 13 to land on 18 (E5).
        gui.env.load_fen("W:W10:B14")
        gui.update_analysis()
        self.assertTrue(gui.has_caps, "Must detect mandatory capture")
        self.assertIn(9, gui.mandatory_froms, "Square 9 must be in mandatory_froms")
        self.assertIn((9, 18), gui.board_actions, "Jump 9 -> 18 must be legal action")
        gui.env.close()

    def test_ai_calculation_and_execution(self):
        """Verify AI calculates and applies a valid move."""
        gui = PoddavkiGUI()
        gui.ai_mode = "NEURAL_NET"
        gui.human_color = 0

        # Human White plays 8 -> 12
        gui.handle_board_click(self.get_screen_pos_for_sq(gui, 8))
        gui.handle_board_click(self.get_screen_pos_for_sq(gui, 12))
        self.assertEqual(gui.env.side_to_move, 1)

        # Background AI plays for Black
        gui._run_background_ai()
        self.assertFalse(gui.ai_thinking, "AI should finish calculation")
        self.assertIsNotNone(gui.last_move, "AI must produce a valid move")
        self.assertEqual(gui.env.side_to_move, 0, "Turn should return to White after AI moves")
        gui.env.close()

    def test_checkpoint_cycling(self):
        """Verify checkpoint cycling works cleanly without error."""
        gui = PoddavkiGUI()
        initial_ckpt = gui.model_path
        gui.cycle_next_model()
        self.assertIsNotNone(gui.model_path)
        gui.env.close()

    def test_neural_mcts_search(self):
        """Verify NeuralMCTS search generates valid visits, value and PV line."""
        gui = PoddavkiGUI()
        self.assertIsNotNone(gui.mcts, "NeuralMCTS should be initialized with network")
        res = gui.mcts.search(gui.env, num_simulations=40)
        self.assertIn(res['best_action'], gui.env.get_legal_actions(), "MCTS best action must be legal")
        self.assertGreaterEqual(res['root_value'], -1.0)
        self.assertLessEqual(res['root_value'], 1.0)
        self.assertTrue(len(res['top_moves']) > 0, "Top moves must be populated")
        self.assertTrue(len(res['pv']) > 0, "PV line must be populated")
        self.assertEqual(res['telemetry']['simulations'], 40)
        gui.env.close()

    def test_cpp_mcts_search(self):
        """Verify native C++ MCTS search returns a legal action."""
        gui = PoddavkiGUI()
        act = gui.env.mcts_search(num_simulations=50)
        self.assertIn(act, gui.env.get_legal_actions(), "C++ MCTS action must be legal")
        gui.env.close()

    def test_neural_mcts_gui_mode(self):
        """Verify Neural MCTS mode in GUI updates analysis and executes AI move."""
        gui = PoddavkiGUI()
        gui.ai_mode = "NEURAL_MCTS"
        gui.human_color = 0

        # Human plays 8 -> 12
        gui.handle_board_click(self.get_screen_pos_for_sq(gui, 8))
        gui.handle_board_click(self.get_screen_pos_for_sq(gui, 12))
        self.assertEqual(gui.env.side_to_move, 1)

        # AI MCTS step
        gui._run_background_ai()
        self.assertFalse(gui.ai_thinking)
        self.assertIsNotNone(gui.last_move)
        self.assertEqual(gui.env.side_to_move, 0)
        gui.env.close()

    def test_undo_and_reset(self):
        """Verify undo and match restart restore board state."""
        gui = PoddavkiGUI()
        gui.ai_mode = "HUMAN"
        gui.handle_board_click(self.get_screen_pos_for_sq(gui, 8))
        gui.handle_board_click(self.get_screen_pos_for_sq(gui, 12))
        self.assertEqual(gui.env.side_to_move, 1)

        # Undo
        gui.undo_move()
        self.assertEqual(gui.env.side_to_move, 0, "Undo should revert to White turn")
        pieces = parse_fen_pieces(gui.env.to_fen())
        self.assertIn(8, pieces, "Piece must be back on square 8")
        self.assertNotIn(12, pieces, "Square 12 must be empty")

        # Restart Match
        gui.reset_game()
        self.assertEqual(gui.env.side_to_move, 0)
        self.assertIsNone(gui.last_move)
        self.assertEqual(len(gui.move_history), 0)
        gui.env.close()

    def test_headless_render_pass(self):
        """Verify full visual render pass runs without errors or exceptions."""
        gui = PoddavkiGUI()
        gui.screen.fill((18, 20, 26))
        gui.draw_eval_bar()
        gui.draw_board()
        gui.draw_panel()
        gui.show_help_modal = True
        gui.draw_help_modal()
        pygame.display.flip()
        gui.env.close()


if __name__ == "__main__":
    unittest.main()
