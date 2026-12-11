"""
Neural Monte Carlo Tree Search (Neural MCTS) for Russian Poddavki
AlphaZero / KataGo Architecture

Combines:
  - Deep SE-ResNet-6 Prior Policy Network: π(a | s)
  - Deep SE-ResNet-6 Value Head Network: V(s) ∈ [-1, +1]
  - PUCT (Predictor Upper Confidence Bounds for Trees) formula
  - Negamax zero-sum state updates
  - In-tree C++ step/undo zero-copy simulation traversal
  - Exact terminal resolution (sacrifices and block wins)
  - Transposition evaluation caching
  - Principal Variation (PV line) extraction
"""

import time
import math
from typing import Optional, List, Dict, Tuple, Any
import numpy as np
import torch


class MCTSNode:
    """Represents a game state node in the Monte Carlo search tree."""
    __slots__ = [
        'parent', 'action', 'prior', 'visit_count', 'value_sum',
        'children', 'is_terminal', 'terminal_value'
    ]

    def __init__(self, parent: Optional['MCTSNode'] = None, action: int = -1, prior: float = 1.0):
        self.parent = parent
        self.action = action
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.children: Dict[int, MCTSNode] = {}
        self.is_terminal = False
        self.terminal_value = 0.0

    @property
    def q_value(self) -> float:
        """Mean value estimate from this node player's perspective."""
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0


class NeuralMCTS:
    """
    AlphaZero-style Neural Monte Carlo Tree Searcher for Russian Poddavki.
    """
    def __init__(
        self,
        net: torch.nn.Module,
        device: torch.device,
        c_puct: float = 1.5,
        default_simulations: int = 200,
        cache_evaluations: bool = True
    ):
        self.net = net
        self.device = device
        self.c_puct = c_puct
        self.default_simulations = default_simulations
        self.cache_evaluations = cache_evaluations
        self.eval_cache: Dict[Any, Tuple[float, List[Tuple[int, float]]]] = {}

        # Preallocated pinned GPU memory tensors
        self._buf_obs = torch.zeros(1, 16, 8, 8, dtype=torch.float32, device=self.device)
        self._buf_mask = torch.zeros(1, 1024, dtype=torch.bool, device=self.device)

        # TorchScript trace optimization for high-throughput CUDA execution
        self.traced_net = None
        if self.net is not None:
            try:
                self.net.eval()
                with torch.no_grad():
                    self.traced_net = torch.jit.trace(self.net, (self._buf_obs, self._buf_mask))
            except Exception:
                self.traced_net = self.net

    def clear_cache(self):
        """Clears the evaluation cache."""
        self.eval_cache.clear()

    def init_search(self, env) -> Optional[MCTSNode]:
        """Initializes and expands the root search node for a given position."""
        if env.is_terminal:
            return None
        legals = env.get_legal_actions()
        if not legals:
            return None
        root = MCTSNode(parent=None, action=-1, prior=1.0)
        self._expand_and_evaluate(env, root)
        return root

    def step_simulations(
        self,
        env,
        root: MCTSNode,
        num_sims: int = 15,
        max_depth_so_far: int = 0
    ) -> Tuple[int, int]:
        """
        Executes a chunk of MCTS simulations from the existing root node.
        Returns (sims_completed, max_depth_reached).
        """
        if not root.children or root.is_terminal:
            return 0, max_depth_so_far

        max_d = max_depth_so_far
        sims_done = 0

        for _ in range(num_sims):
            curr = root
            depth = 0

            # 1. Selection
            while curr.children and not curr.is_terminal:
                sqrt_total = math.sqrt(max(1, curr.visit_count))
                parent_q = -curr.q_value
                best_act, best_score, best_child = -1, -1e9, None

                for act, child in curr.children.items():
                    q = -child.q_value if child.visit_count > 0 else parent_q
                    u = self.c_puct * child.prior * sqrt_total / (1.0 + child.visit_count)
                    score = q + u
                    if score > best_score:
                        best_score = score
                        best_act = act
                        best_child = child

                env.step(best_act)
                curr = best_child
                depth += 1

            if depth > max_d:
                max_d = depth

            # 2. Expansion & Leaf Evaluation
            leaf_value = self._expand_and_evaluate(env, curr)

            # 3. Undo in-tree steps back to root
            for _ in range(depth):
                env.undo()

            # 4. Backpropagation (Negamax alternating turn inversion)
            node = curr
            v = leaf_value
            while node is not None:
                node.visit_count += 1
                node.value_sum += v
                v = -v
                node = node.parent

            sims_done += 1

        return sims_done, max_d

    def get_results(
        self,
        env,
        root: Optional[MCTSNode],
        elapsed_sec: float = 0.0,
        temperature: float = 0.0,
        max_depth: int = 0
    ) -> Dict[str, Any]:
        """Extracts search results, policy, top moves, and PV from root node."""
        if root is None or env.is_terminal:
            return {
                'best_action': -1,
                'root_value': 0.0,
                'policy': np.zeros(1024, dtype=np.float32),
                'top_moves': [],
                'pv': [],
                'telemetry': {'simulations': 0, 'elapsed_ms': elapsed_sec * 1000.0, 'depth': 0, 'nps': 0, 'cache_size': len(self.eval_cache)}
            }

        legals = env.get_legal_actions()
        if len(legals) == 1:
            forced_act = legals[0]
            policy = np.zeros(1024, dtype=np.float32)
            policy[forced_act] = 1.0
            return {
                'best_action': forced_act,
                'root_value': 0.0,
                'policy': policy,
                'top_moves': [(forced_act, 1, 100.0, 0.0, 1.0)],
                'pv': [forced_act],
                'telemetry': {'simulations': 1, 'elapsed_ms': elapsed_sec * 1000.0, 'depth': 1, 'nps': 1000, 'cache_size': len(self.eval_cache)}
            }

        total_visits = sum(child.visit_count for child in root.children.values())
        policy = np.zeros(1024, dtype=np.float32)

        top_moves = []
        for act, child in root.children.items():
            pct = (child.visit_count / total_visits * 100.0) if total_visits > 0 else 0.0
            top_moves.append((act, child.visit_count, pct, child.q_value, child.prior))
            if temperature == 0.0:
                policy[act] = child.visit_count
            else:
                policy[act] = math.pow(child.visit_count, 1.0 / max(0.05, temperature))

        top_moves.sort(key=lambda item: item[1], reverse=True)

        if policy.sum() > 0:
            policy /= policy.sum()

        if temperature == 0.0 or total_visits == 0:
            best_action = top_moves[0][0] if top_moves else (legals[0] if legals else -1)
        else:
            best_action = int(np.random.choice(1024, p=policy))

        # Extract Principal Variation (PV Line)
        pv = []
        pv_curr = root
        while pv_curr and pv_curr.children and len(pv) < 8:
            top_child = max(pv_curr.children.values(), key=lambda c: c.visit_count, default=None)
            if top_child and top_child.visit_count > 0:
                pv.append(top_child.action)
                pv_curr = top_child
            else:
                break

        depth_reported = max(max_depth, len(pv))
        nps = int(total_visits / max(0.0001, elapsed_sec))

        return {
            'best_action': best_action,
            'root_value': root.q_value,
            'policy': policy,
            'top_moves': top_moves,
            'pv': pv,
            'telemetry': {
                'simulations': total_visits,
                'elapsed_ms': elapsed_sec * 1000.0,
                'depth': depth_reported,
                'nps': nps,
                'cache_size': len(self.eval_cache)
            }
        }

    def search(
        self,
        env,
        num_simulations: Optional[int] = None,
        time_limit_sec: Optional[float] = None,
        temperature: float = 0.0,
        stop_check = None
    ) -> Dict[str, Any]:
        """
        Runs MCTS search on the given environment state and returns:
          - 'best_action': best canonical action to play
          - 'root_value': expected outcome from root player perspective
          - 'policy': visit distribution array of length 1024
          - 'top_moves': ranked list of (action, visits, visit_pct, q_value, prior)
          - 'pv': list of actions in Principal Variation line
          - 'telemetry': search statistics
        """
        if env.is_terminal:
            return self.get_results(env, None)

        legals = env.get_legal_actions()
        if not legals:
            return self.get_results(env, None)

        # Forced move shortcut: if only 1 legal action, return immediately
        if len(legals) == 1:
            return self.get_results(env, None)

        sim_budget = num_simulations if num_simulations is not None else self.default_simulations
        t_limit = time_limit_sec if time_limit_sec is not None else 999999.0

        root = self.init_search(env)
        start_time = time.time()
        max_depth_reached = 0
        chunk = 20
        sims_so_far = 0

        while sims_so_far < sim_budget:
            if stop_check and stop_check():
                break
            if (time.time() - start_time) >= t_limit and sims_so_far > 10:
                break

            to_run = min(chunk, sim_budget - sims_so_far)
            done, max_depth_reached = self.step_simulations(env, root, num_sims=to_run, max_depth_so_far=max_depth_reached)
            sims_so_far += done
            if done == 0:
                break

        elapsed = max(0.0001, time.time() - start_time)
        return self.get_results(env, root, elapsed_sec=elapsed, temperature=temperature, max_depth=max_depth_reached)

    def _expand_and_evaluate(self, env, node: MCTSNode) -> float:
        """Evaluates leaf node using neural network or terminal game result, then expands children."""
        if env.is_terminal:
            node.is_terminal = True
            res = env.result
            side = env.side_to_move
            if res == 1:
                val = 1.0 if side == 0 else -1.0
            elif res == 2:
                val = 1.0 if side == 1 else -1.0
            else:
                val = 0.0
            node.terminal_value = val
            return val

        legals = env.get_legal_actions()
        if not legals:
            node.is_terminal = True
            # In Poddavki: having NO legal moves is a WIN for player to move!
            node.terminal_value = 1.0
            return 1.0

        h_key = env.get_hash() if hasattr(env, 'get_hash') else env.to_fen()
        if self.cache_evaluations and h_key in self.eval_cache:
            v, child_priors = self.eval_cache[h_key]
        else:
            obs = env.get_observation()
            mask = env.get_legal_mask()
            self._buf_obs[0].copy_(torch.from_numpy(obs), non_blocking=True)
            self._buf_mask[0].copy_(torch.from_numpy(mask), non_blocking=True)

            model = self.traced_net if self.traced_net is not None else self.net
            with torch.no_grad():
                logits, val, _ = model(self._buf_obs, self._buf_mask)
                v = float(val.item())
                probs = torch.softmax(logits[0], dim=-1).cpu().numpy()

            sub_probs = [probs[a] for a in legals]
            sub_sum = sum(sub_probs)
            if sub_sum <= 1e-7:
                sub_sum = 1.0
                sub_probs = [1.0 / len(legals)] * len(legals)

            child_priors = [(a, float(p / sub_sum)) for a, p in zip(legals, sub_probs)]
            if self.cache_evaluations:
                self.eval_cache[h_key] = (v, child_priors)

        for a, p in child_priors:
            node.children[a] = MCTSNode(parent=node, action=a, prior=p)

        return v
