# Poddavki — C++ Engine & Self-Play RL Training Framework

A complete engine and reinforcement-learning environment for **Poddavki**
(Russian giveaway draughts / обратные русские шашки): the player who loses all
pieces — or has no legal move — **wins**. Mandatory captures, flying kings,
on-the-fly promotion during multi-jumps, the Turkish strike rule, 3-fold
repetition and halfmove-clock draws are all implemented exactly.

The package combines a fast native C++20 engine, a vectorized multi-threaded
environment callable from Python, a PyTorch self-play training pipeline with a
Hall-of-Fame gauntlet, and a playable Pygame GUI with two pre-trained models
included (via Git LFS).

![Poddavki GUI: live board with the trained SE-ResNet's best-move arrow, win-chance eval bar and move analysis panel](docs/gui-screenshot.png)

## Quick start

Prerequisites: CMake + Ninja (or Make), a C++20 compiler, Python 3.10+,
and [Git LFS](https://git-lfs.github.com/) for the model weights.

```bash
git clone https://github.com/tokbceliwemers/poddavki.git
cd poddavki
git lfs pull            # downloads the two .pt models (~24 MB each)

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

pip install -r requirements.txt

python play_gui.py      # auto-loads the Hall-of-Fame best model
```

The GUI supports Human vs AI (neural net or C++ minimax), Human vs Human and
AI vs AI, with mandatory-capture highlighting, legal-move hints and a live
win-probability gauge. A specific checkpoint can be passed explicitly:

```bash
python play_gui.py models/poddavki_hall_of_fame_best.pt
python play_gui.py models/poddavki_expert_latest.pt
```

## Pre-trained models

Both checkpoints are an SE-ResNet policy/value network (16 input channels,
6 SE-residual blocks, hidden dim 128; policy head over 1024 `from_sq*32+to_sq`
actions plus value and auxiliary heads; 6,357,330 parameters each).

| File | Checkpoint | Env steps trained | SHA-256 |
|---|---|---|---|
| `models/poddavki_hall_of_fame_best.pt` | generation 10500 (crowned champion) | 684,095,488 | `e7b302f75eec75e3e581a8a470313c54bc9ec85698f359c8a92757da93b043df` |
| `models/poddavki_expert_latest.pt` | iteration 10565 (latest) | 688,355,328 | `c6a2af0d5a6fdaefb27214de7ac4d2e95c30a60481bc2c8173f7e93fd3ebf8d6` |

Training used continuous self-play in the 16-channel C++ vectorized
environment, with a Hall-of-Fame gauntlet: a candidate is crowned only after
clearing win-rate thresholds against the reigning champion, the oldest
ancestor checkpoint, and a C++ alpha-beta minimax bot. The full reign-by-reign
record (win rates vs previous champion / ancestor and minimax W/L/D per
generation) is in [`models/hall_of_fame/leaderboard.json`](models/hall_of_fame/leaderboard.json).
The 93 intermediate champion archives (~2.2 GB) are not included in this
repository; the crowned best and the latest checkpoints above are what the
GUI loads.

## Architecture

- **`include/` + `src/`** — C++20 engine: board/bitboard representation,
  move generation (men, flying kings, multi-jumps, Turkish strike), game
  rules, alpha-beta search with transposition table, MCTS (PUCT), and the
  vectorized environment (OpenMP, auto-reset, shared contiguous buffers).
  A pure C API (`poddavki_c_api`) exposes everything to Python via ctypes.
- **`python/poddavki/`** — `PoddavkiEnv` (Gymnasium-style API, 5-channel or
  canonical 16-channel observations, legal-action masks, FEN in/out) and
  `VecPoddavkiEnv` (hundreds of parallel envs stepped inside C++).
- **`train_expert.py`** — infinite self-play training: SE-ResNet over the
  16-channel representation, masked policy/value/auxiliary losses, AMP
  (BF16/FP16), pinned-memory rollout buffers, periodic Hall-of-Fame
  tournaments and resumable checkpointing.
- **`train_example.py`** — a compact baseline training script on the
  5-channel representation.
- **`gui/`** — Pygame GUI with neural-network and minimax opponents; loads
  the best available checkpoint automatically.

Mathematical background for the whole system (game formulation, bitboard
algebra, SE attention, negamax/GAE gradients, PUCT, perft invariants,
Hall-of-Fame testing) is documented in
[`MATH_BEHIND_TRAINING.md`](MATH_BEHIND_TRAINING.md); the full rule set is in
[`wiki_rules.txt`](wiki_rules.txt).

## Verified performance (local run, RTX 3080 test machine)

Measured on a fresh Release build, single-threaded engine benchmark:

- Perft depth 7 from the initial position: **190,146 leaf nodes in 0.0086 s
  (~22.2M nodes/s)**; depths 3–6 in `bench` mode run at ~10–13M nodes/s.
- All five regression suites pass (`python tests/run_all_tests.py`, ~10 s):
  C++ rules & perft invariants, C++ VecEnv (OpenMP), Python env API,
  Python VecEnv (its 512-env throughput test reported 12.6M steps/s on this
  machine), and the PyTorch CUDA training pipeline (masking, AMP gradients,
  end-to-end rollout).

## CLI

```bash
./build/poddavki play human 6    # play against the depth-6 minimax bot
./build/poddavki play ai 6       # watch AI vs AI
./build/poddavki perft 7         # move-generation benchmark
./build/poddavki selfplay 100 400
```

## Python API

```python
import sys; sys.path.insert(0, "python")
from poddavki import PoddavkiEnv, VecPoddavkiEnv

env = PoddavkiEnv(canonical=True, obs_channels=16)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.get_legal_actions()[0])

vec = VecPoddavkiEnv(num_envs=128, obs_channels=16)
obs, masks = vec.reset()
obs, rewards, dones, masks = vec.step(actions)  # done envs auto-reset
```

Action encoding: `action = from_sq * 32 + to_sq` over 32 playable squares
(1024 actions); observations are produced from the side-to-move perspective
in canonical mode.

## Training

```bash
python train_expert.py                    # infinite self-play, Ctrl+C saves
python train_expert.py --envs 512 --eval-interval 20 --tournament-games 10
```

## Tests

```bash
python tests/run_all_tests.py
```

Five suites: C++ engine rules/perft, C++ vectorized env, Python env API,
Python VecEnv throughput, PyTorch CUDA pipeline.

## Notes

- Developed and tested on Windows (MinGW GCC 15.1, Ninja, RTX 3080).
  The C++ engine and Python bindings are portable (`.so` on Linux/macOS);
  the test runner selects executable names per platform.
- Model weights are stored with Git LFS (`*.pt`); run `git lfs pull` after
  cloning if you clone without LFS enabled.

## License

MIT — see [`LICENSE`](LICENSE).
