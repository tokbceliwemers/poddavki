"""
Suite 4: Python Vectorized Environment (VecPoddavkiEnv) Unit Tests
"""

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
from poddavki import VecPoddavkiEnv

def test_vec_env_reset():
    print("  [1/5] VecEnv Reset & Batched Dimensions... ", end="")
    N = 64
    vec = VecPoddavkiEnv(num_envs=N)
    obs, masks = vec.reset()

    assert obs.shape == (N, 5, 8, 8), f"Obs shape mismatch: {obs.shape}"
    assert masks.shape == (N, 1024), f"Masks shape mismatch: {masks.shape}"
    assert obs.dtype == np.float32, "Obs dtype must be float32"
    assert masks.dtype == bool, "Masks dtype must be bool"

    # All initial environments must have 7 legal actions
    for i in range(N):
        assert masks[i].sum() == 7, f"Env {i} expected 7 legal actions, got {masks[i].sum()}"
    print("PASSED")

def test_vec_env_step():
    print("  [2/5] VecEnv Batched Step & Return Dtypes... ", end="")
    N = 32
    vec = VecPoddavkiEnv(num_envs=N)
    obs, masks = vec.reset()

    actions = np.zeros(N, dtype=np.int32)
    for i in range(N):
        legals = np.where(masks[i])[0]
        actions[i] = legals[0]

    next_obs, rewards, dones, next_masks = vec.step(actions)

    assert next_obs.shape == (N, 5, 8, 8)
    assert rewards.shape == (N,)
    assert dones.shape == (N,)
    assert next_masks.shape == (N, 1024)

    assert rewards.dtype == np.float32
    assert dones.dtype == bool
    print("PASSED")

def test_auto_reset_behavior():
    print("  [3/5] VecEnv Auto-Reset Consistency... ", end="")
    N = 16
    vec = VecPoddavkiEnv(num_envs=N, max_halfmoves=10)
    obs, masks = vec.reset()

    saw_done = False
    for _ in range(30):
        actions = np.zeros(N, dtype=np.int32)
        for i in range(N):
            legals = np.where(masks[i])[0]
            actions[i] = legals[0] if len(legals) > 0 else 0

        obs, rewards, dones, masks = vec.step(actions)
        if np.any(dones):
            saw_done = True
            # For any env that flagged done, check next observation is a reset initial state (12 men)
            done_indices = np.where(dones)[0]
            for idx in done_indices:
                assert obs[idx, 0].sum() == 12.0, "Auto-reset must restore 12 pieces for initial state"
            break

    assert saw_done, "Terminal auto-reset must trigger within 30 steps"
    print("PASSED")

def test_throughput_benchmark():
    print("  [4/5] VecEnv Throughput Benchmark (512 envs)... ", end="")
    N = 512
    vec = VecPoddavkiEnv(num_envs=N)
    obs, masks = vec.reset()

    actions = np.zeros(N, dtype=np.int32)
    for i in range(N):
        actions[i] = np.where(masks[i])[0][0]

    t0 = time.perf_counter()
    reps = 100
    for _ in range(reps):
        obs, rewards, dones, masks = vec.step(actions)
    t1 = time.perf_counter()

    total_steps = N * reps
    sps = total_steps / (t1 - t0)
    assert sps > 200_000, f"Throughput too low: {sps:.0f} steps/s"
    print(f"PASSED ({sps:,.0f} steps/second)")

def test_multi_batch_scaling():
    print("  [5/5] Multi-Batch Scaling Verification (16 to 1024 envs)... ", end="")
    for n in [16, 64, 256, 1024]:
        vec = VecPoddavkiEnv(num_envs=n)
        obs, masks = vec.reset()
        actions = np.zeros(n, dtype=np.int32)
        for i in range(n):
            actions[i] = np.where(masks[i])[0][0]
        obs, rewards, dones, masks = vec.step(actions)
        assert obs.shape == (n, 5, 8, 8)

    # Test 16-channel vectorized mode
    vec16 = VecPoddavkiEnv(num_envs=32, obs_channels=16)
    obs16, _ = vec16.reset()
    assert obs16.shape == (32, 16, 8, 8), "VecEnv 16ch shape mismatch"
    print("PASSED")

if __name__ == "__main__":
    print("====================================================")
    print("    SUITE 4: PYTHON VECTORIZED ENVIRONMENT TESTS    ")
    print("====================================================")
    test_vec_env_reset()
    test_vec_env_step()
    test_auto_reset_behavior()
    test_throughput_benchmark()
    test_multi_batch_scaling()
    print("====================================================")
    print("  >>> ALL 5 VECENV PYTHON TESTS PASSED! <<<         ")
    print("====================================================")
