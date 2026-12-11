import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in [PROJECT_ROOT, os.path.join(PROJECT_ROOT, "python"), os.path.join(PROJECT_ROOT, "gui")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from poddavki import PoddavkiEnv
from train_expert import PoddavkiExpertNet, device
from search_worker import PoddavkiSearchWorker

def test_search_worker_live():
    ckpt_path = os.path.join(PROJECT_ROOT, "models", "poddavki_hall_of_fame_best.pt")
    if not os.path.exists(ckpt_path):
        print(f"Skipping test: {ckpt_path} not found")
        return

    net = PoddavkiExpertNet.from_checkpoint(ckpt_path, map_location=device)
    worker = PoddavkiSearchWorker(net, device_obj=device)

    env = PoddavkiEnv(canonical=True, obs_channels=16)
    fen = env.to_fen()

    print("Starting background search...")
    worker.start_search(fen, side_to_move=0, engine_mode="NEURAL_MCTS", is_infinite=True)

    # Poll snapshot for 0.5s to see it actively thinking
    for step in range(5):
        time.sleep(0.1)
        snap = worker.get_snapshot()
        print(f"[{step*100}ms] Searching: {snap['is_searching']} | Sims: {snap['simulations']} | Depth: {snap['current_depth']} | NPS: {snap['nps']} | Best Act: {snap['best_action']} | PV: {snap['pv_str']}")
        if snap['top_candidate_moves']:
            print(f"       Top Cand #1: {snap['top_candidate_moves'][0]}")

    snap_final = worker.get_snapshot()
    worker.stop()
    print("Stopped worker cleanly.")

    assert snap_final['simulations'] > 10, f"Expected simulations > 10, got {snap_final['simulations']}"
    assert snap_final['best_action'] >= 0, f"Expected valid best_action, got {snap_final['best_action']}"
    assert len(snap_final['top_candidate_moves']) > 0, "Expected candidate moves"
    print("PASS: test_search_worker_live")

if __name__ == "__main__":
    test_search_worker_live()
