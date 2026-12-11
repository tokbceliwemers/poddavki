import os
import sys
import time

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(TEST_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "python"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "gui"))

from search_worker import PoddavkiSearchWorker
from poddavki import PoddavkiEnv


def test_cpp_searcher_live():
    env = PoddavkiEnv(canonical=True)
    worker = PoddavkiSearchWorker()
    fen = env.to_fen()

    print("Starting C++ Tournament Searcher...")
    worker.start_search(fen, 0, engine_mode="INFINITE_MCTS", is_infinite=True)

    time.sleep(0.35)
    snap = worker.get_snapshot()

    print("=== LIVE SEARCH TELEMETRY ===")
    print(f"Searching: {snap['is_searching']}")
    print(f"Depth:     {snap['current_depth']}")
    print(f"Nodes:     {snap['simulations']:,}")
    print(f"NPS:       {snap['nps']:,} nodes/sec")
    print(f"Score:     {snap['score']:+.2f}")
    print(f"Best Act:  {snap['best_action']}")
    print(f"PV:        {snap['pv_str']}")
    print("Candidates:")
    for c in snap['top_candidate_moves'][:2]:
        print(f"  #{c[0]}: val={c[1]:+.2f} act={c[3]}")

    assert snap['current_depth'] >= 8, f"Depth must reach at least 8 (reached {snap['current_depth']})"
    assert snap['simulations'] > 10000, f"Nodes must exceed 10,000 (searched {snap['simulations']})"
    assert snap['best_action'] in env.get_legal_actions(), "Best action must be legal"

    worker.stop()
    print("Worker stopped cleanly! Test PASSED.")


if __name__ == "__main__":
    test_cpp_searcher_live()
