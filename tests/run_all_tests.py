#!/usr/bin/env python3
"""
Master Test Runner for Poddavki Engine & AI Training Framework.
Runs all 5 test suites (C++ rules, C++ VecEnv, Python Env, Python VecEnv, PyTorch CUDA pipeline)
and outputs a clean regression summary report.
"""

import os
import sys
import time
import subprocess

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(TESTS_DIR, ".."))
BUILD_DIR = os.path.join(ROOT_DIR, "build")

# ANSI color codes
GREEN = "\033[92m"
RED = "\033[91m"
BOLD = "\033[1m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
RESET = "\033[0m"

def run_cmd(cmd, cwd=ROOT_DIR):
    t0 = time.time()
    res = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True)
    dt = time.time() - t0
    return res.returncode == 0, res.stdout, res.stderr, dt

def main():
    print(f"\n{BOLD}{CYAN}============================================================{RESET}")
    print(f"{BOLD}{CYAN}       PODDAVKI ENGINE & TRAINING MASTER REGRESSION SUITE   {RESET}")
    print(f"{BOLD}{CYAN}============================================================{RESET}\n")

    # Step 1: Ensure C++ test binaries are built
    print(f"{YELLOW}[Build] Checking and compiling C++ test binaries...{RESET}")
    ok, out, err, dt = run_cmd("cmake --build build")
    if not ok:
        print(f"{RED}Build failed!{RESET}\n{err}")
        sys.exit(1)
    print(f"{GREEN}[Build] Binaries up-to-date ({dt:.2f}s){RESET}\n")

    exe = ".exe" if sys.platform == "win32" else ""
    test_suites = [
        ("C++ Engine Rules & Perft Invariants", os.path.join(BUILD_DIR, f"test_engine_rules{exe}")),
        ("C++ Vectorized Environment (OpenMP)", os.path.join(BUILD_DIR, f"test_vec_env{exe}")),
        ("Python Single Env & Gymnasium API", f"python {os.path.join(TESTS_DIR, 'test_poddavki_python.py')}"),
        ("Python VecPoddavkiEnv Throughput", f"python {os.path.join(TESTS_DIR, 'test_vec_env_python.py')}"),
        ("PyTorch CUDA AI Training Pipeline", f"python {os.path.join(TESTS_DIR, 'test_training_pipeline.py')}"),
    ]

    results = []
    total_start = time.time()

    for idx, (name, cmd) in enumerate(test_suites, 1):
        print(f"{BOLD}>>> Running Suite {idx}: {name}...{RESET}")
        ok, out, err, dt = run_cmd(cmd)
        print(out)
        if not ok:
            print(f"{RED}ERROR in Suite {idx}:{RESET}\n{err}")
        results.append((name, ok, dt))

    total_time = time.time() - total_start

    # Summary Table
    print(f"\n{BOLD}{CYAN}============================================================{RESET}")
    print(f"{BOLD}{CYAN}                  FINAL REGRESSION SUMMARY                  {RESET}")
    print(f"{BOLD}{CYAN}============================================================{RESET}")
    all_passed = True
    for name, ok, dt in results:
        status_str = f"{GREEN}[PASSED]{RESET}" if ok else f"{RED}[FAILED]{RESET}"
        if not ok:
            all_passed = False
        print(f" {status_str} {name:<42} ({dt:5.2f}s)")
    print(f"{BOLD}{CYAN}------------------------------------------------------------{RESET}")

    if all_passed:
        print(f"{BOLD}{GREEN}ALL TEST SUITES PASSED! (Total time: {total_time:.2f}s){RESET}")
        print(f"{CYAN}The engine & training pipeline are 100% verified for further optimizations.{RESET}\n")
        return 0
    else:
        print(f"{BOLD}{RED}SOME TESTS FAILED! Check the logs above for regressions.{RESET}\n")
        return 1

if __name__ == "__main__":
    sys.exit(main())
