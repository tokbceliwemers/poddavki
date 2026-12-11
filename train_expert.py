#!/usr/bin/env python3
"""
Poddavki Expert Reinforcement Learning Trainer
==============================================
Features:
  - 16-Channel Domain-Specific Checkers Feature Planes
  - Squeeze-and-Excitation ResNet (SE-ResNet) with Global Cross-Board Attention
  - Multi-Task Heads: Policy (1024), Value (Outcome), Aux (Material Differential)
  - Multi-Threaded C++ VecEnv (1,300,000+ steps/second) + PyTorch CUDA FP16 Tensor Cores
  - Infinite Self-Play Training until Ctrl+C with Graceful State Saving
  - Autonomous Hall of Fame Gauntlet Tournament:
      * Candidate challenges the Reigning Champion
      * Candidate challenges the Oldest Ancestor (Gen 0)
      * Candidate challenges C++ Minimax Bot
      * Automatically crowns and saves the overall Best Model
"""

import os
import sys
import time
import math
import json
import signal
import argparse
import queue
import threading
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Dict, Any, Optional, List

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

def _signal_handler(signum, frame):
    raise KeyboardInterrupt

signal.signal(signal.SIGINT, _signal_handler)
if hasattr(signal, "SIGBREAK"):
    signal.signal(signal.SIGBREAK, _signal_handler)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "python"))
from poddavki import PoddavkiEnv, VecPoddavkiEnv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

# =====================================================================
# 1. Squeeze-and-Excitation ResNet Architecture
# =====================================================================
class SqueezeExcitation(nn.Module):
    """
    Global Context Channel Attention:
    Provides local convolutions with instant global awareness of flying king snipers across all 8 ranks.
    """
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        reduced = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced, bias=False),
            nn.GELU(),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * weights


class SEResBlock(nn.Module):
    """Residual Block with Squeeze-and-Excitation Attention."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SqueezeExcitation(channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + residual)


class PoddavkiExpertNet(nn.Module):
    """
    Multi-Task SE-ResNet for Poddavki:
      - Stem: 16 Input Channels -> Hidden Dim
      - Backbone: Stacked SE-ResBlocks with cross-board global attention
      - Policy Head: 1024 Discrete Actions with Strict Action Masking
      - Value Head: Scalar in [-1, +1] (Win probability)
      - Auxiliary Head: Material Differential Prediction (KataGo-style multi-task learning)
    """
    def __init__(self, in_channels: int = 16, num_blocks: int = 6, hidden_dim: int = 128):
        super().__init__()
        self.in_channels = in_channels
        self.num_blocks = num_blocks
        self.hidden_dim = hidden_dim

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )

        self.blocks = nn.ModuleList([SEResBlock(hidden_dim) for _ in range(num_blocks)])

        # 1. Policy Head (1024 actions = 32 from_sq * 32 to_sq)
        self.policy_head = nn.Sequential(
            nn.Conv2d(hidden_dim, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 1024)
        )

        # 2. Value Head (Expected game outcome in [-1, +1])
        self.value_head = nn.Sequential(
            nn.Conv2d(hidden_dim, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Tanh()
        )

        # 3. Auxiliary Head (KataGo-style material differential predictor)
        self.aux_head = nn.Sequential(
            nn.Conv2d(hidden_dim, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(16 * 8 * 8, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None, return_precap: bool = False) -> Any:
        feat = self.stem(x)
        for block in self.blocks:
            feat = block(feat)

        policy_logits = self.policy_head(feat)
        raw_logits = policy_logits
        value = self.value_head(feat).squeeze(-1)
        aux_score = self.aux_head(feat).squeeze(-1)

        if mask is not None:
            # Smooth tanh logit soft-capping (C=8.0) strictly bounds the logit spread to [-8.0, +8.0],
            # preventing exponential divergence, logit explosion, and vanishing entropy gradients.
            capped_logits = 8.0 * torch.tanh(policy_logits / 8.0)
            policy_logits = torch.where(mask, capped_logits, -1e4)

        if return_precap:
            return policy_logits, value, aux_score, raw_logits
        return policy_logits, value, aux_score

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, map_location=device) -> "PoddavkiExpertNet":
        """Instantiate and load model dynamically detecting hidden_dim and num_blocks."""
        state_dict = torch.load(checkpoint_path, map_location=map_location)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            sd = state_dict["state_dict"]
        else:
            sd = state_dict

        in_channels = sd["stem.0.weight"].shape[1]
        hidden_dim = sd["stem.0.weight"].shape[0]
        num_blocks = len([k for k in sd.keys() if k.startswith("blocks.") and k.endswith(".conv1.weight")])

        net = cls(in_channels=in_channels, num_blocks=num_blocks, hidden_dim=hidden_dim).to(map_location)
        net.load_state_dict(sd)
        net.eval()
        return net

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, mask: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Batched action selection with action masking."""
        self.eval()
        dev = next(self.parameters()).device
        t_obs = torch.as_tensor(np.ascontiguousarray(obs), dtype=torch.float32, device=dev)
        t_mask = torch.as_tensor(np.ascontiguousarray(mask), dtype=torch.bool, device=dev)

        with torch.amp.autocast('cuda', enabled=(dev.type == 'cuda')):
            logits, _, _ = self.forward(t_obs, t_mask)
            probs = torch.softmax(logits, dim=-1)

        if deterministic:
            actions = torch.argmax(probs, dim=-1).cpu().numpy()
        else:
            dist = torch.distributions.Categorical(probs)
            actions = dist.sample().cpu().numpy()
        return actions


# =====================================================================
# 2. Match Play & Evaluation Helpers
# =====================================================================
def play_match(net_a: PoddavkiExpertNet, net_b: PoddavkiExpertNet, num_games: int = 10) -> Dict[str, int]:
    """
    Play head-to-head match between Net A and Net B in parallel using VecPoddavkiEnv, alternating colors.
    Uses temperature sampling (tau=0.8) during the first 4 plies (first 2 moves per side) to ensure
    statistically diverse opening exploration, followed by deterministic argmax greedy evaluation.
    Returns: {"net_a_wins": int, "net_b_wins": int, "draws": int}
    """
    num_games = max(2, (num_games // 2) * 2)
    net_a.eval()
    net_b.eval()
    vec = VecPoddavkiEnv(num_envs=num_games, obs_channels=16)
    try:
        obs, masks = vec.reset()

        finished = np.zeros(num_games, dtype=bool)
        results = np.zeros(num_games, dtype=np.int32)  # 1: White win, 2: Black win, 0: Draw
        half = num_games // 2
        net_a_white = np.array([i < half for i in range(num_games)], dtype=bool)
        white_to_move = np.ones(num_games, dtype=bool)  # White ALWAYS starts on reset!

        for step_idx in range(300):
            if finished.all():
                break

            t_obs = torch.as_tensor(np.ascontiguousarray(obs), dtype=torch.float32, device=device)
            t_mask = torch.as_tensor(np.ascontiguousarray(masks), dtype=torch.bool, device=device)

            with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                logits_a, _, _ = net_a(t_obs, t_mask)
                logits_b, _, _ = net_b(t_obs, t_mask)

            if step_idx < 4:
                # Stochastic opening exploration (tau=0.8) on the first half of games
                probs_a = torch.softmax(logits_a / 0.8, dim=-1)
                probs_b = torch.softmax(logits_b / 0.8, dim=-1)
                act_a = torch.multinomial(probs_a, num_samples=1).squeeze(-1).cpu().numpy()
                act_b = torch.multinomial(probs_b, num_samples=1).squeeze(-1).cpu().numpy()

                # Paired openings: game k and game k + half execute the identical opening sequence
                # with colors swapped, guaranteeing exact finite-sample color symmetry and eliminating opening luck!
                net_a_moves = (white_to_move == net_a_white)
                actions_first_half = np.where(net_a_moves[:half], act_a[:half], act_b[:half])
                actions = np.concatenate([actions_first_half, actions_first_half]).astype(np.int32)
            else:
                act_a = torch.argmax(logits_a, dim=-1).cpu().numpy()
                act_b = torch.argmax(logits_b, dim=-1).cpu().numpy()
                net_a_moves = (white_to_move == net_a_white)
                actions = np.where(net_a_moves, act_a, act_b).astype(np.int32)

            obs, rewards, dones, masks = vec.step(actions)

            newly_done = dones & (~finished)
            for i in np.where(newly_done)[0]:
                finished[i] = True
                r = rewards[i]
                last_mover_was_white = white_to_move[i]
                if r > 0.5:
                    results[i] = 1 if last_mover_was_white else 2
                elif r < -0.5:
                    results[i] = 2 if last_mover_was_white else 1
                else:
                    results[i] = 0

            white_to_move = ~white_to_move

        net_a_wins = 0
        net_b_wins = 0
        draws = 0
        for i in range(num_games):
            res = results[i]
            if res == 1:
                if net_a_white[i]:
                    net_a_wins += 1
                else:
                    net_b_wins += 1
            elif res == 2:
                if not net_a_white[i]:
                    net_a_wins += 1
                else:
                    net_b_wins += 1
            else:
                draws += 1

        return {"net_a_wins": net_a_wins, "net_b_wins": net_b_wins, "draws": draws}
    finally:
        vec.close()


def play_vs_minimax(net: PoddavkiExpertNet, num_games: int = 6, depth: int = 2) -> Dict[str, int]:
    """
    Play match against C++ Alpha-Beta Minimax search bot.
    Uses temperature sampling on the first 4 plies to evaluate varied opening lines,
    followed by deterministic greedy play.
    Returns: {"net_wins": int, "bot_wins": int, "draws": int}
    """
    net.eval()
    env = PoddavkiEnv(canonical=True, obs_channels=16)
    try:
        net_wins = 0
        bot_wins = 0
        draws = 0

        for g in range(num_games):
            obs, info = env.reset()
            net_is_white = (g % 2 == 0)

            for step_idx in range(300):
                if env.is_terminal:
                    break
                is_net_turn = (env.side_to_move == 0 and net_is_white) or \
                              (env.side_to_move == 1 and not net_is_white)

                if is_net_turn:
                    mask = env.get_legal_mask()
                    deterministic = (step_idx >= 4)
                    action = net.select_action(obs[np.newaxis, ...], mask[np.newaxis, ...], deterministic=deterministic)[0]
                    obs, reward, done, trunc, info = env.step(action)
                else:
                    best_act = env.ai_search(max_depth=depth, time_limit_ms=30)
                    obs, reward, done, trunc, info = env.step(best_act)

                if done or trunc:
                    break

            res = env.result
            if res == 1:
                if net_is_white:
                    net_wins += 1
                else:
                    bot_wins += 1
            elif res == 2:
                if not net_is_white:
                    net_wins += 1
                else:
                    bot_wins += 1
            else:
                draws += 1

        return {"net_wins": net_wins, "bot_wins": bot_wins, "draws": draws}
    finally:
        env.close()

# 3. Asynchronous Checkpointing & Hall of Fame Tournament System
# =====================================================================
class AsyncCheckpointSaver:
    """Non-blocking background thread checkpoint writer to eliminate disk I/O stalls."""
    def __init__(self):
        self.queue = queue.Queue(maxsize=16)
        self.worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker.start()

    def _worker_loop(self):
        while True:
            item = self.queue.get()
            if item is None:
                break
            payload, save_path = item
            abs_save_path = os.path.abspath(save_path)
            tmp_path = abs_save_path + ".tmp"
            try:
                os.makedirs(os.path.dirname(abs_save_path), exist_ok=True)
                torch.save(payload, tmp_path)
                os.replace(tmp_path, abs_save_path)
            except Exception as e:
                print(f"[AsyncSave] Error saving {abs_save_path}: {e}")
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass
            finally:
                self.queue.task_done()

    def save_payload(self, payload: dict, save_path: str):
        try:
            self.queue.put_nowait((payload, save_path))
        except queue.Full:
            pass

    def save(self, net: torch.nn.Module, save_path: str, iteration: int = 0, total_steps: int = 0):
        cpu_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        payload = {
            "state_dict": cpu_sd,
            "iteration": iteration,
            "total_steps": total_steps
        }
        self.save_payload(payload, save_path)

    def flush(self):
        self.queue.join()


class HallOfFame:
    """
    Hall of Fame (HoF) Tournament Manager:
    Maintains an archive of historical models and crowns the Best Model overall
    by challenging the Reigning Champion, Oldest Ancestor, and C++ Minimax bot.
    """
    def __init__(self, models_dir: str = "models", num_blocks: int = 6, hidden_dim: int = 128):
        self.models_dir = models_dir
        self.hof_dir = os.path.join(models_dir, "hall_of_fame")
        os.makedirs(self.hof_dir, exist_ok=True)
        self.async_saver = AsyncCheckpointSaver()

        self.num_blocks = num_blocks
        self.hidden_dim = hidden_dim

        self.ancestor_path = os.path.join(self.hof_dir, "ancestor_gen_000.pt")
        self.best_model_path = os.path.join(models_dir, "poddavki_hall_of_fame_best.pt")
        self.latest_model_path = os.path.join(models_dir, "poddavki_expert_latest.pt")
        self.leaderboard_path = os.path.join(self.hof_dir, "leaderboard.json")

        self.leaderboard = self._load_leaderboard()
        self.reigning_champion_gen = self.leaderboard.get("current_champion_gen", 0)

    def _load_leaderboard(self) -> dict:
        if os.path.exists(self.leaderboard_path):
            try:
                with open(self.leaderboard_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "current_champion_gen": 0,
            "current_champion_path": self.best_model_path,
            "total_evaluations": 0,
            "reigns": []
        }

    def _save_leaderboard(self):
        with open(self.leaderboard_path, "w", encoding="utf-8") as f:
            json.dump(self.leaderboard, f, indent=2)

    def init_ancestor(self, initial_net: PoddavkiExpertNet):
        """Register the initial gen 0 model as Oldest Ancestor and initial champion."""
        if not os.path.exists(self.ancestor_path):
            torch.save(initial_net.state_dict(), self.ancestor_path)
            print(f"[HallOfFame] Registered initial model as Oldest Ancestor: {self.ancestor_path}")

        if not os.path.exists(self.best_model_path):
            torch.save(initial_net.state_dict(), self.best_model_path)
            print(f"[HallOfFame] Initialized Reigning Champion: {self.best_model_path}")
            if not self.leaderboard["reigns"]:
                self.leaderboard["reigns"].append({
                    "generation": 0,
                    "crowned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "reason": "Initial foundational seed generation",
                    "checkpoint": self.best_model_path
                })
                self._save_leaderboard()

    def evaluate_candidate(
        self,
        candidate_net: PoddavkiExpertNet,
        current_iter: int,
        tournament_games: int = 10,
        ai_depth: int = 2,
        total_steps: int = 0
    ) -> Dict[str, Any]:
        """
        Run the Gauntlet Tournament:
          1. Candidate vs Oldest Ancestor (Gen 0)
          2. Candidate vs Reigning Champion
          3. Candidate vs C++ Minimax Bot
        Crowning Condition:
          Candidate must beat Reigning Champion (win rate >= 55%)
          AND outperform/tie Oldest Ancestor (win rate >= 50%).
        """
        print("\n" + "=" * 70)
        print(f"       *** HALL OF FAME GAUNTLET TOURNAMENT (Iter {current_iter}) ***")
        print("=" * 70)

        # 1. Match vs Oldest Ancestor
        ancestor_net = PoddavkiExpertNet.from_checkpoint(self.ancestor_path, map_location=device)
        res_ancestor = play_match(candidate_net, ancestor_net, num_games=tournament_games)
        win_rate_ancestor = (res_ancestor["net_a_wins"] + 0.5 * res_ancestor["draws"]) / tournament_games

        print(f"  [1/3] Vs Oldest Ancestor (Gen 0):")
        print(f"        Record: {res_ancestor['net_a_wins']} W / {res_ancestor['net_b_wins']} L / {res_ancestor['draws']} D | Win Rate: {win_rate_ancestor * 100:.1f}%")

        # 2. Match vs Reigning Champion
        champ_net = PoddavkiExpertNet.from_checkpoint(self.best_model_path, map_location=device)
        res_champ = play_match(candidate_net, champ_net, num_games=tournament_games)
        win_rate_champ = (res_champ["net_a_wins"] + 0.5 * res_champ["draws"]) / tournament_games

        print(f"  [2/3] Vs Reigning Champion (Gen {self.reigning_champion_gen}):")
        print(f"        Record: {res_champ['net_a_wins']} W / {res_champ['net_b_wins']} L / {res_champ['draws']} D | Win Rate: {win_rate_champ * 100:.1f}%")

        # 3. Match vs C++ Minimax Bot
        res_bot = play_vs_minimax(candidate_net, num_games=6, depth=ai_depth)
        print(f"  [3/3] Vs C++ Minimax Bot (Depth {ai_depth}):")
        print(f"        Record: {res_bot['net_wins']} W / {res_bot['bot_wins']} L / {res_bot['draws']} D")

        # Crown evaluation
        new_champion = False
        if win_rate_champ >= 0.55 and win_rate_ancestor >= 0.50:
            new_champion = True
            self.reigning_champion_gen = current_iter
            champ_save_path = os.path.join(self.hof_dir, f"champion_gen_{current_iter:04d}.pt")
            save_payload = {
                "state_dict": candidate_net.state_dict(),
                "iteration": current_iter,
                "total_steps": total_steps
            }
            torch.save(save_payload, champ_save_path)
            torch.save(save_payload, self.best_model_path)

            print("\n" + "*" * 70)
            print(f"  >>> NEW HALL OF FAME CHAMPION CROWNED! (Generation {current_iter}) <<<")
            print(f"     Defeated Champ ({win_rate_champ * 100:.1f}%) & Ancestor ({win_rate_ancestor * 100:.1f}%)")
            print(f"     Saved as Best Model: {self.best_model_path}")
            print(f"     Archived Checkpoint: {champ_save_path}")
            print("*" * 70 + "\n")

            self.leaderboard["current_champion_gen"] = current_iter
            self.leaderboard["reigns"].append({
                "generation": current_iter,
                "crowned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "win_rate_vs_prev_champ": win_rate_champ,
                "win_rate_vs_ancestor": win_rate_ancestor,
                "minimax_wins": res_bot["net_wins"],
                "minimax_losses": res_bot["bot_wins"],
                "minimax_draws": res_bot["draws"],
                "archive_path": champ_save_path
            })
        else:
            print(f"  -> Candidate did not unseat Reigning Champion (Requires >= 55% vs Champion).")
            print("=" * 70 + "\n")

        self.leaderboard["total_evaluations"] = self.leaderboard.get("total_evaluations", 0) + 1
        self._save_leaderboard()

        del ancestor_net, champ_net
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "new_champion": new_champion,
            "win_rate_champ": win_rate_champ,
            "win_rate_ancestor": win_rate_ancestor,
            "res_champ": res_champ,
            "res_ancestor": res_ancestor,
            "res_bot": res_bot
        }

    def save_latest(self, net: PoddavkiExpertNet, iteration: int = 0, total_steps: int = 0):
        """Save latest model weights asynchronously without stalling training."""
        cpu_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        payload = {
            "state_dict": cpu_sd,
            "iteration": iteration,
            "total_steps": total_steps
        }
        self.async_saver.save_payload(payload, self.latest_model_path)
        try:
            self.async_saver.save_payload(payload, "poddavki_expert.pt")
        except Exception:
            pass

    def print_leaderboard(self):
        """Print the complete Hall of Fame leaderboard."""
        print("\n" + "=" * 70)
        print("               *** HALL OF FAME LEADERBOARD ***")
        print("=" * 70)
        print(f"  Oldest Ancestor:      {self.ancestor_path}")
        print(f"  Current Champion Gen: Gen {self.reigning_champion_gen}")
        print(f"  Best Model Path:      {self.best_model_path}")
        print(f"  Latest Model Path:    {self.latest_model_path}")
        print(f"  Total Evaluations:    {self.leaderboard.get('total_evaluations', 0)}")
        print("-" * 70)
        reigns = self.leaderboard.get("reigns", [])
        if reigns:
            print(f"  {'Gen':<8} {'Crowned At':<22} {'Vs Champ':<12} {'Vs Ancestor':<12} {'Vs Minimax':<12}")
            print("  " + "-" * 66)
            for r in reigns:
                gen_str = f"Gen {r.get('generation', 0)}"
                date_str = r.get("crowned_at", "N/A")
                vs_c = f"{r.get('win_rate_vs_prev_champ', 0.0)*100:.1f}%" if "win_rate_vs_prev_champ" in r else "Seed"
                vs_a = f"{r.get('win_rate_vs_ancestor', 0.0)*100:.1f}%" if "win_rate_vs_ancestor" in r else "Seed"
                vs_m = f"{r.get('minimax_wins', 0)}W/{r.get('minimax_losses', 0)}L" if "minimax_wins" in r else "N/A"
                print(f"  {gen_str:<8} {date_str:<22} {vs_c:<12} {vs_a:<12} {vs_m:<12}")
        print("=" * 70 + "\n")


# =====================================================================
# 4. Main Training Loop (Infinite Self-Play with Ctrl+C Intercept)
# =====================================================================
def train(
    num_envs: int = 1024,
    total_iterations: int = 0, # 0 = Infinite until Ctrl+C
    steps_per_iter: int = 64,
    lr: float = 5e-4,
    min_lr: float = 1e-4,
    mini_batch_size: int = 4096,
    ppo_epochs: int = 3,
    target_kl: float = 0.02,
    ent_coef: float = 0.02,
    entropy_floor: float = 0.35,
    rollout_temperature: float = 1.0,
    ai_depth: int = 2,
    num_blocks: int = 6,
    hidden_dim: int = 128,
    models_dir: str = "models",
    eval_interval: int = 100,
    tournament_games: int = 10,
    resume_path: str = "latest"
):
    print("=" * 70)
    print("          PODDAVKI EXPERT AI TRAINING PIPELINE (OPTIMIZED)")
    print("=" * 70)
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = (device.type == "cuda" and not use_bf16)
    use_fused = (device.type == "cuda")

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        prec_str = "BFloat16 (Native, No GradScaler)" if use_bf16 else "FP16 (GradScaler Active)"
        print(f"Hardware: {gpu_name} ({vram:.1f} GB VRAM) | Precision: {prec_str}")
        print(f"Fused AdamW: {'Enabled' if use_fused else 'Disabled'} | Mini-Batch: {mini_batch_size} | PPO Epochs: {ppo_epochs}")
    else:
        print("Hardware: CPU")
    print(f"Architecture: 16 Channels -> Stem -> {num_blocks} SE-ResBlocks ({hidden_dim} dim) -> Multi-Head")
    iter_mode = "Infinite (Press Ctrl+C to Stop & Save)" if total_iterations <= 0 else f"{total_iterations} Iterations"
    print(f"Mode: {iter_mode} | Parallel Envs: {num_envs} | Steps/Iter: {steps_per_iter}")
    print(f"Hall of Fame Gauntlet: Every {eval_interval} iterations ({tournament_games} games/match)")
    print("=" * 70)

    # Initialize Hall of Fame
    hof = HallOfFame(models_dir=models_dir, num_blocks=num_blocks, hidden_dim=hidden_dim)

    # Initialize neural network
    net = PoddavkiExpertNet(in_channels=16, num_blocks=num_blocks, hidden_dim=hidden_dim).to(device)

    # Handle resume if requested
    start_iter = 1
    total_steps = 0
    if resume_path and resume_path.lower() not in ("none", "false", "fresh"):
        target = resume_path
        if resume_path == "latest":
            target = hof.latest_model_path
        elif resume_path == "best":
            target = hof.best_model_path

        if os.path.exists(target):
            loaded = torch.load(target, map_location=device)
            if isinstance(loaded, dict) and "state_dict" in loaded:
                net.load_state_dict(loaded["state_dict"])
                start_iter = loaded.get("iteration", 0) + 1
                total_steps = loaded.get("total_steps", 0)
                print(f"[Resume] Loaded checkpoint from: {target} (Resuming at Iter {start_iter}, Steps {total_steps:,})")
            else:
                net.load_state_dict(loaded)
                print(f"[Resume] Loaded raw weights checkpoint from: {target}")
        else:
            if resume_path in ("latest", "best"):
                print(f"[Resume] No prior checkpoint found at '{target}'. Starting fresh foundational run.")
            else:
                print(f"[Resume] Warning: Checkpoint '{target}' not found. Starting fresh.")
    else:
        print("[Mode] Starting fresh foundational training run from scratch.")

    # Register initial model as Oldest Ancestor if not already registered
    hof.init_ancestor(net)

    total_params = sum(p.numel() for p in net.parameters())
    print(f"Total Model Parameters: {total_params:,}\n")

    # Separate 2D/4D weights from 1D biases and BatchNorm scales to avoid weight-decay distortion
    decay_params = [p for p in net.parameters() if p.dim() >= 2]
    nodecay_params = [p for p in net.parameters() if p.dim() < 2]
    optimizer = optim.AdamW([
        {"params": decay_params, "weight_decay": 1e-4},
        {"params": nodecay_params, "weight_decay": 0.0}
    ], lr=lr, fused=use_fused)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    # Initialize Vectorized Environment (with pinned host memory for zero-copy DMA transfers)
    vec_env = VecPoddavkiEnv(num_envs=num_envs, obs_channels=16, pin_memory=(device.type == "cuda"))
    obs, masks = vec_env.reset()

    pinned_obs_t, pinned_mask_t = vec_env.pinned_tensors
    use_pinned = (pinned_obs_t is not None)

    # Pre-allocate static GPU rollout buffers for zero-allocation training iterations
    buf_obs = torch.empty((steps_per_iter, num_envs, 16, 8, 8), dtype=torch.float32, device=device)
    buf_masks = torch.empty((steps_per_iter, num_envs, 1024), dtype=torch.bool, device=device)
    buf_actions = torch.empty((steps_per_iter, num_envs), dtype=torch.int64, device=device)
    buf_values = torch.empty((steps_per_iter, num_envs), dtype=torch.float32, device=device)
    buf_logprobs = torch.empty((steps_per_iter, num_envs), dtype=torch.float32, device=device)
    buf_returns = torch.empty((steps_per_iter, num_envs), dtype=torch.float32, device=device)

    # Dedicated non-blocking CUDA Streams and synchronization events
    if device.type == "cuda":
        compute_stream = torch.cuda.current_stream()
        copy_stream = torch.cuda.Stream(priority=-1)
        action_ready_event = torch.cuda.Event(enable_timing=False, blocking=False)
        action_copied_event = torch.cuda.Event(enable_timing=False, blocking=False)
        gpu_actions_i32 = torch.empty(num_envs, dtype=torch.int32, device=device)
        gpu_mask_u8 = torch.empty((num_envs, 1024), dtype=torch.uint8, device=device)
        pinned_actions_t = torch.empty(num_envs, dtype=torch.int32, pin_memory=True)
        pinned_actions_np = pinned_actions_t.numpy()
        pinned_host_rewards = torch.empty((steps_per_iter, num_envs), dtype=torch.float32, pin_memory=True)
        pinned_host_dones = torch.empty((steps_per_iter, num_envs), dtype=torch.bool, pin_memory=True)
        pinned_host_aux = torch.empty((steps_per_iter, num_envs), dtype=torch.float32, pin_memory=True)
        host_rewards = pinned_host_rewards.numpy()
        host_dones = pinned_host_dones.numpy()
        host_aux = pinned_host_aux.numpy()
    else:
        compute_stream = None
        copy_stream = None
        action_ready_event = None
        action_copied_event = None
        gpu_actions_i32 = None
        gpu_mask_u8 = None
        pinned_actions_t = None
        pinned_actions_np = np.empty(num_envs, dtype=np.int32)
        host_rewards = np.empty((steps_per_iter, num_envs), dtype=np.float32)
        host_dones = np.empty((steps_per_iter, num_envs), dtype=bool)
        host_aux = np.empty((steps_per_iter, num_envs), dtype=np.float32)

    # Pre-allocated Gumbel noise tensor for GPU-accelerated categorical action sampling
    gumbel_noise = torch.empty((num_envs, 1024), dtype=torch.float32, device=device)
    if device.type == "cuda":
        with torch.cuda.stream(compute_stream):
            gumbel_noise.uniform_(1e-6, 1.0 - 1e-6)
            gumbel_noise.log_().neg_().log_().neg_()

    # Precomputed lookahead index gather
    lookahead_idx = torch.clamp(torch.arange(steps_per_iter, device=device) + 8, max=steps_per_iter - 1)

    start_time = time.time()
    initial_steps = total_steps
    iteration = start_iter

    try:
        while True:
            if total_iterations > 0 and iteration > total_iterations:
                print(f"\nReached target iteration limit ({total_iterations}).")
                break

            net.eval()

            # Step 1: Collect Batched Rollout Trajectories
            for t in range(steps_per_iter):
                if use_pinned and device.type == "cuda":
                    with torch.cuda.stream(compute_stream):
                        buf_obs[t].copy_(pinned_obs_t, non_blocking=True)
                        gpu_mask_u8.copy_(pinned_mask_t, non_blocking=True)
                        buf_masks[t].copy_(gpu_mask_u8.bool(), non_blocking=True)
                else:
                    buf_obs[t].copy_(torch.as_tensor(obs, dtype=torch.float32, device=device))
                    buf_masks[t].copy_(torch.as_tensor(masks, dtype=torch.bool, device=device))

                if device.type == "cuda":
                    with torch.cuda.stream(compute_stream):
                        gumbel_noise.uniform_(1e-6, 1.0 - 1e-6)
                        gumbel_noise.log_().neg_().log_().neg_()
                        with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype):
                            logits, values, _ = net(buf_obs[t], buf_masks[t])
                            actions = torch.argmax(logits / rollout_temperature + gumbel_noise, dim=-1)
                        gpu_actions_i32.copy_(actions)
                        action_ready_event.record(compute_stream)

                    # Asynchronous D2H transfer in dedicated copy stream
                    copy_stream.wait_event(action_ready_event)
                    with torch.cuda.stream(copy_stream):
                        pinned_actions_t.copy_(gpu_actions_i32, non_blocking=True)
                        action_copied_event.record(copy_stream)

                    # Background GPU work while CPU prepares next step
                    with torch.cuda.stream(compute_stream):
                        buf_actions[t].copy_(actions)
                        buf_values[t].copy_(values)
                        log_probs = torch.log_softmax(logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                        buf_logprobs[t].copy_(log_probs)

                    # Synchronize ONLY on action copy completion, unblocking CPU instantly
                    action_copied_event.synchronize()
                    actions_np = pinned_actions_np
                else:
                    with torch.no_grad():
                        logits, values, _ = net(buf_obs[t], buf_masks[t])
                        gumbel_noise.uniform_(1e-6, 1.0 - 1e-6)
                        gumbel_noise.log_().neg_().log_().neg_()
                        actions = torch.argmax(logits / rollout_temperature + gumbel_noise, dim=-1)
                        log_probs = torch.log_softmax(logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                    buf_actions[t].copy_(actions)
                    buf_values[t].copy_(values)
                    buf_logprobs[t].copy_(log_probs)
                    actions_np = actions.cpu().numpy().astype(np.int32)

                # Parallel C++ step (3.9+ Million steps/second)
                obs, rewards, dones, masks = vec_env.step(actions_np)
                aux_targets = vec_env.get_aux_scores()

                host_rewards[t] = rewards
                host_dones[t] = dones
                host_aux[t] = aux_targets
                total_steps += num_envs

            if device.type == "cuda":
                compute_stream.synchronize()

            # Bulk transfer rollout results from host to GPU in a single PCIe transaction
            if device.type == "cuda":
                buf_rewards = pinned_host_rewards.to(device, non_blocking=True)
                buf_dones = pinned_host_dones.to(device, non_blocking=True)
                buf_aux_targets = pinned_host_aux.to(device, non_blocking=True)
            else:
                buf_rewards = torch.as_tensor(host_rewards, dtype=torch.float32, device=device)
                buf_dones = torch.as_tensor(host_dones, dtype=torch.bool, device=device)
                buf_aux_targets = torch.as_tensor(host_aux, dtype=torch.float32, device=device)

            # Step 2: Two-Player Zero-Sum (Negamax) Generalized Advantage Estimation (GAE) with Decision Discounting
            # Bootstrap non-terminal rollout boundaries with continuation value: -gamma * next_values
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(device.type == "cuda")):
                if use_pinned and device.type == "cuda":
                    t_obs_next = pinned_obs_t.to(device, non_blocking=True)
                    t_mask_next = pinned_mask_t.to(device, non_blocking=True).bool()
                else:
                    t_obs_next = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    t_mask_next = torch.as_tensor(masks, dtype=torch.bool, device=device)
                _, next_values, _ = net(t_obs_next, t_mask_next)

            gamma = 0.99
            gae_lambda = 0.95
            buf_advantages = torch.empty((steps_per_iter, num_envs), dtype=torch.float32, device=device)

            # Decision-aware discounting: eff_lambda is indexed at next state t+1 to eliminate
            # intermediate (1 - lambda) bootstrap distortion across forced moves
            is_decision_last = (t_mask_next.sum(dim=-1) > 1).float()
            eff_gamma_last = gamma * (buf_masks[-1].sum(dim=-1) > 1).float() + 1.0 * (buf_masks[-1].sum(dim=-1) <= 1).float()
            delta_last = torch.where(buf_dones[-1], buf_rewards[-1] - buf_values[-1], -eff_gamma_last * next_values - buf_values[-1])
            last_gae = delta_last
            buf_advantages[-1].copy_(last_gae)

            for t in reversed(range(steps_per_iter - 1)):
                is_decision_next = (buf_masks[t+1].sum(dim=-1) > 1).float()
                eff_lambda_next = (gae_lambda ** is_decision_next)
                is_decision_curr = (buf_masks[t].sum(dim=-1) > 1).float()
                eff_gamma_curr = gamma * is_decision_curr + 1.0 * (1.0 - is_decision_curr)
                # In alternating zero-sum, next state value from current player perspective is -buf_values[t+1]
                delta = torch.where(buf_dones[t], buf_rewards[t] - buf_values[t], -eff_gamma_curr * buf_values[t+1] - buf_values[t])
                last_gae = torch.where(buf_dones[t], delta, delta - (eff_gamma_curr * eff_lambda_next) * last_gae)
                buf_advantages[t].copy_(last_gae)

            buf_returns = buf_advantages + buf_values

            # Lookahead Auxiliary Targets without cross-episode leakage:
            # Advance lookahead up to lookahead_steps (8), freezing target when an episode terminates.
            lookahead_steps = 8
            pad_dones = torch.cat([buf_dones, torch.ones(lookahead_steps, num_envs, dtype=torch.bool, device=device)], dim=0)
            dones_windows = pad_dones.unfold(0, lookahead_steps + 1, 1)
            has_done = dones_windows.any(dim=-1)
            first_done_offset = dones_windows.to(torch.int64).argmax(dim=-1)
            eff_offset = torch.where(has_done, first_done_offset, torch.tensor(lookahead_steps, device=device))
            target_idx = torch.clamp(torch.arange(steps_per_iter, device=device).unsqueeze(-1) + eff_offset, max=steps_per_iter - 1)
            buf_aux_targets = torch.gather(buf_aux_targets, 0, target_idx)

            # Validity mask: valid if an episode ended in window OR step is far enough from buffer end
            step_indices = torch.arange(steps_per_iter, device=device).unsqueeze(-1)
            buf_aux_valid = has_done | (step_indices + lookahead_steps < steps_per_iter)

            # Zero-copy flat views
            b_obs = buf_obs.view(-1, 16, 8, 8)
            b_masks = buf_masks.view(-1, 1024)
            b_actions = buf_actions.view(-1)
            b_returns = buf_returns.view(-1)
            b_old_values = buf_values.view(-1)
            b_old_logprobs = buf_logprobs.view(-1)
            b_aux_targets = buf_aux_targets.view(-1)
            b_aux_valid = buf_aux_valid.view(-1)
            b_is_decision = (b_masks.sum(dim=-1) > 1).float()

            # Advantage estimation: standardize strictly across genuine decision steps to avoid forced-move dilution
            b_adv = buf_advantages.view(-1)
            dec_mask = b_is_decision.bool()
            dec_adv = b_adv[dec_mask]
            if dec_adv.numel() > 1:
                advantages = (b_adv - dec_adv.mean()) / (dec_adv.std() + 1e-8)
            else:
                advantages = b_adv - b_adv.mean()

            # Step 3: Multi-Epoch PPO Shuffled Optimization
            # Cosine learning rate decay with floor for indefinite overnight stability
            max_decay_iters = 25000
            if iteration < max_decay_iters:
                cos_decay = 0.5 * (1.0 + math.cos(math.pi * iteration / max_decay_iters))
                current_lr = min_lr + (lr - min_lr) * cos_decay
            else:
                current_lr = min_lr
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr

            net.train()
            total_samples = steps_per_iter * num_envs

            total_p_loss_t = torch.zeros((), device=device)
            total_v_loss_t = torch.zeros((), device=device)
            total_a_loss_t = torch.zeros((), device=device)
            total_ent_t = torch.zeros((), device=device)
            update_count = 0

            for epoch in range(ppo_epochs):
                perm = torch.randperm(total_samples, device=device)
                early_stop = False

                for mb_start in range(0, total_samples, mini_batch_size):
                    mb_end = min(mb_start + mini_batch_size, total_samples)
                    mb_idx = perm[mb_start:mb_end]

                    mb_obs = b_obs[mb_idx]
                    mb_masks = b_masks[mb_idx]
                    mb_actions = b_actions[mb_idx]
                    mb_returns = b_returns[mb_idx]
                    mb_old_lp = b_old_logprobs[mb_idx]
                    mb_adv = advantages[mb_idx]
                    mb_aux = b_aux_targets[mb_idx]
                    mb_aux_valid = b_aux_valid[mb_idx]
                    mb_is_dec = b_is_decision[mb_idx]

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(device.type == 'cuda')):
                        logits, values, aux_scores, raw_logits = net(mb_obs, mb_masks, return_precap=True)
                        log_probs_all = torch.log_softmax(logits, dim=-1)
                        log_probs = log_probs_all.gather(-1, mb_actions.unsqueeze(-1)).squeeze(-1)

                        # PPO Clipped Surrogate Loss
                        log_ratio = log_probs - mb_old_lp
                        ratio = torch.exp(log_ratio)
                        surr1 = ratio * mb_adv
                        surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * mb_adv
                        surr = torch.min(surr1, surr2)

                        num_decisions = mb_is_dec.sum().clamp(min=1.0)

                        # Schulman k3 approximate KL divergence normalized strictly over decision plies
                        with torch.no_grad():
                            kl_per_sample = (ratio - 1.0) - log_ratio
                            approx_kl = (kl_per_sample * mb_is_dec).sum() / num_decisions

                        policy_loss = -(surr * mb_is_dec).sum() / num_decisions

                        # Masked entropy: explicitly mask out illegal action logits to eliminate
                        # the autograd chain-rule d(p log p)/dp ~ -9999 gradient hazard on 0.0 * (-10000)
                        probs = torch.exp(log_probs_all)
                        p_log_p = torch.where(mb_masks, probs * log_probs_all, torch.zeros_like(probs))
                        entropy_per_sample = -p_log_p.sum(dim=-1)
                        entropy = (entropy_per_sample * mb_is_dec).sum() / num_decisions

                        # Value Loss (Outcome prediction)
                        value_loss = nn.functional.mse_loss(values, mb_returns)

                        # Auxiliary Future Material Loss (supervised only on non-truncated lookahead targets)
                        num_aux = mb_aux_valid.sum().clamp(min=1.0)
                        aux_loss = (((aux_scores - mb_aux) ** 2) * mb_aux_valid).sum() / num_aux

                        # Adaptive entropy floor regularization
                        entropy_scale = torch.clamp(entropy_floor / (entropy.detach() + 1e-4), min=1.0, max=5.0)
                        effective_ent_coef = ent_coef * entropy_scale

                        # Shift-invariant legal logit centering penalty (z-loss) prevents sech^2 saturation dead-zones
                        legal_counts = mb_masks.sum(dim=-1).clamp(min=1.0)
                        legal_mean = (raw_logits * mb_masks).sum(dim=-1, keepdim=True) / legal_counts.unsqueeze(-1)
                        centered_raw = (raw_logits - legal_mean) * mb_masks
                        z_loss = (((centered_raw ** 2).sum(dim=-1) / legal_counts)).mean()

                        loss = policy_loss + 0.5 * value_loss + 0.25 * aux_loss - effective_ent_coef * entropy + 1e-3 * z_loss

                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                        optimizer.step()

                    total_p_loss_t += policy_loss.detach()
                    total_v_loss_t += value_loss.detach()
                    total_a_loss_t += aux_loss.detach()
                    total_ent_t += entropy.detach()
                    update_count += 1

                    if approx_kl.item() > target_kl:
                        early_stop = True
                        break

                if early_stop:
                    break

            total_p_loss = total_p_loss_t.item() / max(1, update_count)
            total_v_loss = total_v_loss_t.item() / max(1, update_count)
            total_a_loss = total_a_loss_t.item() / max(1, update_count)
            total_ent = total_ent_t.item() / max(1, update_count)

            # Save latest model checkpoint periodically to eliminate SSD write stalls
            if iteration % 5 == 0 or iteration == 1:
                hof.save_latest(net, iteration, total_steps)

            # Real-Time Diagnostics
            elapsed = time.time() - start_time
            session_steps = total_steps - initial_steps
            sps = session_steps / (elapsed if elapsed > 0 else 1)
            vram_mb = torch.cuda.memory_allocated(0) / (1024 ** 2) if device.type == 'cuda' else 0

            iter_display = f"{iteration}" if total_iterations <= 0 else f"{iteration}/{total_iterations}"
            print(f"[Iter {iter_display:>6}] Steps: {total_steps:8d} | "
                  f"P-Loss: {total_p_loss:+.4f} | V-Loss: {total_v_loss:.4f} | Aux-Loss: {total_a_loss:.4f} | "
                  f"Entropy: {total_ent:.3f} | LR: {current_lr:.1e} | Speed: {sps:,.0f} steps/s | VRAM: {vram_mb:.1f} MB")

            # Periodic Hall of Fame Gauntlet Tournament
            if iteration % eval_interval == 0:
                try:
                    hof.evaluate_candidate(
                        candidate_net=net,
                        current_iter=iteration,
                        tournament_games=tournament_games,
                        ai_depth=ai_depth,
                        total_steps=total_steps
                    )
                except Exception as e:
                    print(f"[HoF Tournament Warning] Exception during tournament at iteration {iteration}: {e}")

            iteration += 1

    except KeyboardInterrupt:
        print("\n" + "!" * 70)
        print("  [INTERRUPT] Received Ctrl+C! Gracefully stopping training...")
        print("!" * 70)

    finally:
        # Graceful checkpoint saving & Hall of Fame summary
        print("\nSaving final model states...")
        hof.async_saver.flush()
        hof.save_latest(net, iteration - 1, total_steps)
        hof.async_saver.flush()
        print(f"  -> Latest Model saved to: {hof.latest_model_path}")
        print(f"  -> Hall of Fame Best Model: {hof.best_model_path}")

        # Display final Hall of Fame Leaderboard
        hof.print_leaderboard()

        elapsed = time.time() - start_time
        session_steps = total_steps - initial_steps
        print(f"Training session concluded gracefully.")
        print(f"Session Steps: {session_steps:,} | Total Steps: {total_steps:,} | Total Time: {elapsed:.1f}s | Final Iteration: {iteration - 1}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Poddavki Expert RL Trainer (Infinite Self-Play with Hall of Fame)"
    )
    parser.add_argument("--envs", type=int, default=1024, help="Number of parallel C++ environments (default: 1024 for optimal Tensor Core throughput)")
    parser.add_argument("--iters", type=int, default=0, help="Total training iterations (default: 0 = infinite overnight run until Ctrl+C)")
    parser.add_argument("--steps", type=int, default=64, help="Rollout steps per iteration (default: 64 -> 65,536 steps/iter)")
    parser.add_argument("--lr", type=float, default=5e-4, help="Initial learning rate (default: 5e-4 with cosine decay floor)")
    parser.add_argument("--min-lr", type=float, default=1e-4, help="Minimum learning rate floor for infinite fine-tuning (default: 1e-4)")
    parser.add_argument("--mini-batch-size", type=int, default=4096, help="PPO mini-batch size (default: 4096 for GA102 5MB L2 cache residency and Tensor Core saturation)")
    parser.add_argument("--ppo-epochs", type=int, default=3, help="Number of PPO optimization epochs per iteration (default: 3)")
    parser.add_argument("--target-kl", type=float, default=0.02, help="Target KL threshold for early stopping (default: 0.02)")
    parser.add_argument("--ent-coef", type=float, default=0.02, help="Base entropy loss coefficient (default: 0.02)")
    parser.add_argument("--entropy-floor", type=float, default=0.35, help="Target minimum policy entropy floor (default: 0.35)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Rollout sampling temperature (default: 1.0 for on-policy PPO)")
    parser.add_argument("--ai-depth", type=int, default=2, help="Minimax bot search depth for tournament (default: 2)")
    parser.add_argument("--blocks", type=int, default=6, help="Number of SE-ResNet blocks")
    parser.add_argument("--hidden", type=int, default=128, help="Hidden channels")
    parser.add_argument("--models-dir", type=str, default="models", help="Directory for models and Hall of Fame")
    parser.add_argument("--eval-interval", type=int, default=100, help="Iterations between Hall of Fame tournaments (default: 100)")
    parser.add_argument("--tournament-games", type=int, default=10, help="Games per tournament matchup")
    parser.add_argument("--resume", type=str, default="latest", help="Checkpoint to resume: 'latest' (default), 'best', 'fresh' (start new), or custom path")

    args = parser.parse_args()

    train(
        num_envs=args.envs,
        total_iterations=args.iters,
        steps_per_iter=args.steps,
        lr=args.lr,
        min_lr=args.min_lr,
        mini_batch_size=args.mini_batch_size,
        ppo_epochs=args.ppo_epochs,
        target_kl=args.target_kl,
        ent_coef=args.ent_coef,
        entropy_floor=args.entropy_floor,
        rollout_temperature=args.temperature,
        ai_depth=args.ai_depth,
        num_blocks=args.blocks,
        hidden_dim=args.hidden,
        models_dir=args.models_dir,
        eval_interval=args.eval_interval,
        tournament_games=args.tournament_games,
        resume_path=args.resume
    )
