"""
Suite 5: PyTorch CUDA AI Training Pipeline Unit Tests
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
from poddavki import VecPoddavkiEnv

# Import network from train_example
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from train_example import PoddavkiNet, device

def test_cuda_hardware_detection():
    print("  [1/5] CUDA Hardware & Device Verification... ", end="")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        assert vram > 1.0, "VRAM must be at least 1 GB"
        print(f"PASSED (Device: {gpu_name}, {vram:.1f} GB)")
    else:
        print("PASSED (CPU Mode)")

def test_neural_net_action_masking_strictness():
    print("  [2/5] Action Masking Probability Strictness (Zero for illegal)... ", end="")
    net = PoddavkiNet(num_res_blocks=2, hidden_dim=32).to(device)
    net.eval()

    # Batch of 4 random observations
    dummy_obs = torch.randn(4, 5, 8, 8, device=device)
    # Mask with only 3 legal actions out of 1024
    dummy_mask = torch.zeros(4, 1024, dtype=torch.bool, device=device)
    dummy_mask[:, [10, 25, 100]] = True

    with torch.no_grad():
        logits, values = net(dummy_obs, dummy_mask)
        probs = torch.softmax(logits, dim=-1)

    # Illegal actions MUST have probability exactly 0.0
    illegal_mask = ~dummy_mask
    assert torch.all(probs[illegal_mask] == 0.0), "Illegal actions must have probability 0.0"

    # Legal actions MUST sum to 1.0
    prob_sums = probs.sum(dim=-1)
    assert torch.allclose(prob_sums, torch.ones(4, device=device), atol=1e-5), "Legal action probabilities must sum to 1.0"
    print("PASSED")

def test_cuda_amp_fp16_gradient_flow():
    print("  [3/5] CUDA AMP FP16 Forward & Backward Gradient Flow... ", end="")
    net = PoddavkiNet(num_res_blocks=2, hidden_dim=32).to(device)
    optimizer = optim.AdamW(net.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    obs = torch.randn(16, 5, 8, 8, device=device)
    mask = torch.ones(16, 1024, dtype=torch.bool, device=device)
    target_values = torch.zeros(16, device=device)
    target_actions = torch.randint(0, 1024, (16,), device=device)

    optimizer.zero_grad()
    with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
        logits, values = net(obs, mask)
        dist = torch.distributions.Categorical(logits=logits)
        log_prob = dist.log_prob(target_actions)
        loss = -log_prob.mean() + nn.functional.mse_loss(values, target_values)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    # Check all parameter gradients are valid
    for name, param in net.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has None gradient"
            assert not torch.isnan(param.grad).any(), f"Parameter {name} gradient contains NaN"
            assert not torch.isinf(param.grad).any(), f"Parameter {name} gradient contains Inf"
    print("PASSED")

def test_optimizer_parameter_update():
    print("  [4/5] Parameter Weights Clean Update... ", end="")
    net = PoddavkiNet(num_res_blocks=2, hidden_dim=32).to(device)
    optimizer = optim.SGD(net.parameters(), lr=0.1)

    # Save copy of initial weights
    initial_weights = {k: v.clone() for k, v in net.state_dict().items()}

    obs = torch.randn(8, 5, 8, 8, device=device)
    logits, values = net(obs)
    loss = logits.mean() + values.mean()
    loss.backward()
    optimizer.step()

    # Verify at least some weights changed
    changed = False
    for k, v in net.state_dict().items():
        if not torch.equal(initial_weights[k], v):
            changed = True
            break
    assert changed, "Optimizer must update network parameters"
    print("PASSED")

def test_vec_env_to_cuda_pipeline():
    print("  [5/5] VecEnv to CUDA Full Pipeline Rollout & Step... ", end="")
    N = 32
    vec = VecPoddavkiEnv(num_envs=N)
    net = PoddavkiNet(num_res_blocks=2, hidden_dim=32).to(device)

    obs, masks = vec.reset()

    # Run 5 iterations of rollout -> inference -> step
    for _ in range(5):
        t_obs = torch.as_tensor(obs, device=device)
        t_masks = torch.as_tensor(masks, device=device)

        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                logits, _ = net(t_obs, t_masks)
                actions = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()

        obs, rewards, dones, masks = vec.step(actions)

    print("PASSED")

if __name__ == "__main__":
    print("====================================================")
    print("    SUITE 5: PYTORCH CUDA AI TRAINING PIPELINE      ")
    print("====================================================")
    test_cuda_hardware_detection()
    test_neural_net_action_masking_strictness()
    test_cuda_amp_fp16_gradient_flow()
    test_optimizer_parameter_update()
    test_vec_env_to_cuda_pipeline()
    print("====================================================")
    print("  >>> ALL 5 TRAINING PIPELINE TESTS PASSED! <<<     ")
    print("====================================================")
