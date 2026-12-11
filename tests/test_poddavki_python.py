"""
Suite 3: Python Single Environment & API Unit Tests
"""

import os
import sys
import numpy as np

# Ensure root & python paths are present
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
from poddavki import PoddavkiEnv, RESULT_ONGOING, RESULT_WIN_WHITE, RESULT_WIN_BLACK, RESULT_DRAW

def test_env_lifecycle():
    print("  [1/6] Single Environment Lifecycle (reset, step, undo)... ", end="")
    env = PoddavkiEnv()
    obs, info = env.reset()
    assert obs.shape == (5, 8, 8), f"Obs shape mismatch: {obs.shape}"
    assert env.side_to_move == 0, "White must move first"
    assert not env.is_terminal, "Initial state cannot be terminal"

    legals = env.get_legal_actions()
    assert len(legals) == 7, f"Expected 7 legal opening moves, got {len(legals)}"

    # Step
    next_obs, reward, done, trunc, info = env.step(legals[0])
    assert env.side_to_move == 1, "Side must switch to Black"
    assert reward == 0.0, "Non-terminal reward must be 0"

    # Undo
    assert env.undo(), "Undo failed"
    assert env.side_to_move == 0, "Undo must restore White side"
    print("PASSED")

def test_action_mask_integrity():
    print("  [2/6] Action Mask Integrity & Dimensions... ", end="")
    env = PoddavkiEnv()
    obs, info = env.reset()
    mask = env.get_legal_mask()

    assert mask.shape == (1024,), f"Mask shape mismatch: {mask.shape}"
    assert mask.dtype == bool, "Mask must be boolean"
    assert mask.sum() == 7, f"Expected 7 legal actions in mask, got {mask.sum()}"

    legal_actions = env.get_legal_actions()
    mask_actions = np.where(mask)[0].tolist()
    assert sorted(legal_actions) == sorted(mask_actions), "Mask indices must match get_legal_actions()"
    print("PASSED")

def test_observations_range_and_shape():
    print("  [3/6] Observation Tensors Range & Dtypes... ", end="")
    env = PoddavkiEnv(canonical=True)
    obs, info = env.reset()

    assert obs.dtype == np.float32, "Obs dtype must be float32"
    assert np.all((obs >= 0.0) & (obs <= 1.0)), "Obs values must be in [0, 1]"
    assert obs[0].sum() == 12.0, "Channel 0 (My men) must have 12 pieces initially"
    assert obs[2].sum() == 12.0, "Channel 2 (Opp men) must have 12 pieces initially"
    print("PASSED")

def test_canonical_invariance():
    print("  [4/6] Canonical Perspective Flip Invariance... ", end="")
    env = PoddavkiEnv(canonical=True)
    obs, info = env.reset()

    # White view
    white_men_positions = np.where(obs[0] > 0.5)
    assert np.all(white_men_positions[0] <= 2), "White men must start on rows 0-2"

    # Move to Black's turn
    legals = env.get_legal_actions()
    obs_black, reward, done, trunc, info = env.step(legals[0])

    # Black view (canonical should rotate board 180 degrees so Black pieces also appear on rows 0-2)
    black_men_positions = np.where(obs_black[0] > 0.5)
    assert np.all(black_men_positions[0] <= 2), "Black men in canonical view must start on rows 0-2"

    # Also test 16-channel mode
    env16 = PoddavkiEnv(canonical=True, obs_channels=16)
    obs16, _ = env16.reset()
    assert obs16.shape == (16, 8, 8), f"16ch shape mismatch: {obs16.shape}"
    print("PASSED")

def test_fen_roundtrip():
    print("  [5/6] FEN String Serialization & Deserialization... ", end="")
    env = PoddavkiEnv()
    env.reset()
    fen_initial = env.to_fen()
    assert fen_initial.startswith("W:W"), f"Invalid initial FEN: {fen_initial}"

    env2 = PoddavkiEnv()
    assert env2.load_fen(fen_initial), "Failed to reload FEN"
    assert env2.to_fen() == fen_initial, "FEN mismatch after reload"
    assert env2.get_legal_actions() == env.get_legal_actions(), "Legal moves must match after FEN reload"
    print("PASSED")

def test_ai_search_integration():
    print("  [6/6] C++ AlphaBeta AI Search Python Integration... ", end="")
    env = PoddavkiEnv()
    env.reset()

    best_action = env.ai_search(max_depth=4, time_limit_ms=100)
    assert best_action in env.get_legal_actions(), "AI must select a strictly legal move"

    obs, reward, done, trunc, info = env.step(best_action)
    assert env.side_to_move == 1, "AI move applied cleanly"
    print("PASSED")

if __name__ == "__main__":
    print("====================================================")
    print("    SUITE 3: PYTHON SINGLE ENVIRONMENT TESTS        ")
    print("====================================================")
    test_env_lifecycle()
    test_action_mask_integrity()
    test_observations_range_and_shape()
    test_canonical_invariance()
    test_fen_roundtrip()
    test_ai_search_integration()
    print("====================================================")
    print("  >>> ALL 6 PYTHON ENVIRONMENT TESTS PASSED! <<<    ")
    print("====================================================")
