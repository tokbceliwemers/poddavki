"""
Poddavki AI Training Example with PyTorch & High-Performance C++ Vectorized Environment.
Demonstrates:
  1. Neural Network Architecture (Policy-Value Network for Poddavki)
  2. Masked Categorical distribution for legal action selection
  3. Vectorized Self-Play & Actor-Critic / PPO style policy updates
  4. GPU Tensor Core Acceleration (PyTorch CUDA + AMP FP16)
  5. Periodic evaluation against C++ Alpha-Beta search bot
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "python"))
from poddavki import PoddavkiEnv, VecPoddavkiEnv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. Neural Network: Policy-Value Network
# ==========================================
class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)

class PoddavkiNet(nn.Module):
    def __init__(self, in_channels: int = 5, num_res_blocks: int = 4, hidden_dim: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        self.res_blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_res_blocks)])

        # Policy Head (1024 discrete actions)
        self.policy_head = nn.Sequential(
            nn.Conv2d(hidden_dim, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 1024)
        )

        # Value Head (win probability scalar in [-1, +1])
        self.value_head = nn.Sequential(
            nn.Conv2d(hidden_dim, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(16 * 8 * 8, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Tanh()
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        """
        x: (batch, 5, 8, 8)
        mask: (batch, 1024) boolean tensor of legal actions
        """
        feat = self.stem(x)
        for block in self.res_blocks:
            feat = block(feat)

        policy_logits = self.policy_head(feat)
        value = self.value_head(feat).squeeze(-1)

        if mask is not None:
            # Mask illegal actions by setting logits to large negative value
            policy_logits = torch.where(mask, policy_logits, torch.tensor(-1e9, device=policy_logits.device))

        return policy_logits, value

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, mask: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Select action for batch of observations and masks."""
        self.eval()
        t_obs = torch.as_tensor(np.ascontiguousarray(obs), dtype=torch.float32, device=device)
        t_mask = torch.as_tensor(np.ascontiguousarray(mask), dtype=torch.bool, device=device)

        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            logits, _ = self.forward(t_obs, t_mask)
            probs = torch.softmax(logits, dim=-1)

        if deterministic:
            actions = torch.argmax(probs, dim=-1).cpu().numpy()
        else:
            dist = torch.distributions.Categorical(probs)
            actions = dist.sample().cpu().numpy()
        return actions

# ==========================================
# 2. Evaluation Against Benchmark Opponents
# ==========================================
def evaluate_agent(net: PoddavkiNet, num_games: int = 10, ai_depth: int = 4):
    """Evaluate trained agent against C++ Alpha-Beta minimax bot."""
    net.eval()
    single_env = PoddavkiEnv(canonical=True)
    wins, losses, draws = 0, 0, 0

    for g in range(num_games):
        obs, info = single_env.reset()
        net_plays_white = (g % 2 == 0)

        while not single_env.is_terminal:
            is_net_turn = (single_env.side_to_move == 0 and net_plays_white) or \
                          (single_env.side_to_move == 1 and not net_plays_white)

            if is_net_turn:
                mask = single_env.get_legal_mask()
                action = net.select_action(obs[np.newaxis, ...], mask[np.newaxis, ...], deterministic=True)[0]
                obs, reward, done, trunc, info = single_env.step(action)
            else:
                # C++ Alpha-Beta Bot
                best_act = single_env.ai_search(max_depth=ai_depth, time_limit_ms=200)
                obs, reward, done, trunc, info = single_env.step(best_act)

        res = single_env.result
        if (res == 1 and net_plays_white) or (res == 2 and not net_plays_white):
            wins += 1
        elif res == 3:
            draws += 1
        else:
            losses += 1

    return wins, losses, draws

# ==========================================
# 3. Main Training Loop (Vectorized Self-Play)
# ==========================================
def train(
    num_envs: int = 64,
    total_iterations: int = 50,
    steps_per_iter: int = 128,
    lr: float = 1e-3,
    save_path: str = "poddavki_model.pt"
):
    print("=" * 65)
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"CUDA Hardware Detected: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        print(f"PyTorch CUDA Acceleration: ACTIVE (FP16 Tensor Cores enabled)")
    else:
        print("Running on CPU")
    print(f"Parallel Envs: {num_envs} | Steps/Iter: {steps_per_iter} | Total Iters: {total_iterations}")
    print("=" * 65)

    vec_env = VecPoddavkiEnv(num_envs=num_envs)
    net = PoddavkiNet(num_res_blocks=4, hidden_dim=64).to(device)
    optimizer = optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    obs, masks = vec_env.reset()
    start_time = time.time()
    total_steps = 0

    for iteration in range(1, total_iterations + 1):
        net.train()
        buffer_obs = []
        buffer_masks = []
        buffer_actions = []
        buffer_rewards = []
        buffer_values = []
        buffer_logprobs = []

        # Collect rollout batch from parallel environments
        for _ in range(steps_per_iter):
            t_obs = torch.as_tensor(obs, dtype=torch.float32, device=device)
            t_mask = torch.as_tensor(masks, dtype=torch.bool, device=device)

            with torch.no_grad():
                with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                    logits, values = net(t_obs, t_mask)
                    dist = torch.distributions.Categorical(logits=logits)
                    actions = dist.sample()
                    log_probs = dist.log_prob(actions)

            actions_np = actions.cpu().numpy()

            next_obs, rewards, dones, next_masks = vec_env.step(actions_np)

            buffer_obs.append(t_obs)
            buffer_masks.append(t_mask)
            buffer_actions.append(actions)
            buffer_rewards.append(torch.as_tensor(rewards, dtype=torch.float32, device=device))
            buffer_values.append(values)
            buffer_logprobs.append(log_probs)

            obs = next_obs
            masks = next_masks
            total_steps += num_envs

        # Flatten batch
        b_obs = torch.cat(buffer_obs, dim=0)
        b_masks = torch.cat(buffer_masks, dim=0)
        b_actions = torch.cat(buffer_actions, dim=0)
        b_rewards = torch.cat(buffer_rewards, dim=0)
        b_old_logprobs = torch.cat(buffer_logprobs, dim=0)
        b_old_values = torch.cat(buffer_values, dim=0)

        # Compute Monte Carlo returns / advantages
        returns = b_rewards
        advantages = returns - b_old_values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Policy & Value Optimization with CUDA AMP
        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            logits, values = net(b_obs, b_masks)
            dist = torch.distributions.Categorical(logits=logits)
            new_logprobs = dist.log_prob(b_actions)
            entropy = dist.entropy().mean()

            # Ratio and surrogate loss
            ratio = torch.exp(new_logprobs - b_old_logprobs)
            policy_loss = -(ratio * advantages).mean()
            value_loss = nn.functional.mse_loss(values, returns)
            total_loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        # Periodic status & evaluation
        if iteration % 10 == 0 or iteration == total_iterations:
            elapsed = time.time() - start_time
            sps = total_steps / (elapsed if elapsed > 0 else 1)
            vram_used = torch.cuda.memory_allocated(0) / (1024 ** 2) if device.type == 'cuda' else 0
            print(f"[Iter {iteration:3d}/{total_iterations}] Steps: {total_steps:7d} | "
                  f"P-Loss: {policy_loss.item():.4f} | V-Loss: {value_loss.item():.4f} | "
                  f"Entropy: {entropy.item():.3f} | Speed: {sps:,.0f} steps/s | VRAM: {vram_used:.1f} MB")

            # Quick evaluation against AI
            wins, losses, draws = evaluate_agent(net, num_games=6, ai_depth=3)
            print(f"       -> Eval vs Depth-3 AI (6 games): {wins} Wins, {losses} Losses, {draws} Draws")

    # Save trained checkpoint
    torch.save(net.state_dict(), save_path)
    print(f"\nTraining completed! Saved model checkpoint to {save_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Poddavki AI Training")
    parser.add_argument("--envs", type=int, default=128, help="Number of parallel C++ environments")
    parser.add_argument("--iters", type=int, default=30, help="Training iterations")
    parser.add_argument("--steps", type=int, default=64, help="Rollout steps per iteration")
    parser.add_argument("--save", type=str, default="poddavki_model.pt", help="Model output path")
    args = parser.parse_args()

    train(
        num_envs=args.envs,
        total_iterations=args.iters,
        steps_per_iter=args.steps,
        save_path=args.save
    )
