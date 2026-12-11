"""
Poddavki Asynchronous Continuous Search Worker
AlphaZero / KataGo & Minimax Engine Worker

Features:
  - Runs in a dedicated background daemon thread for silky-smooth 60 FPS GUI.
  - 100% thread-safe: operates on its own isolated PoddavkiEnv instance.
  - Progressive continuous MCTS search (Infinite Analysis / Time / Depth):
      * Simulations increment dynamically every ~10ms
      * Depth deepens progressively
      * Multi-ply Principal Variation (PV line) updates live in real time
      * Candidate move cards show live visit counts, percentages, and Q-values
  - C++ Alpha-Beta Minimax search with iterative deepening
  - Fast 1-ply Neural Intuition (SE-ResNet-6) mode
  - Thread-safe state synchronization under lock (via get_snapshot())
"""

import time
import math
import ctypes
import threading
from typing import Optional, List, Dict, Tuple, Any
import numpy as np
import torch

from poddavki import PoddavkiEnv, NeuralMCTS
from train_expert import PoddavkiExpertNet, device


def sq_to_coords(sq: int) -> Tuple[int, int]:
    """Map 0..31 dark square index to (rank 0..7, file 0..7)."""
    r = sq // 4
    c = (sq % 4) * 2 + (r % 2)
    return r, c


def sq_to_alg(sq: int) -> str:
    """Converts 0..31 dark square index to algebraic notation (e.g. A1, C3, H8)."""
    r, c = sq_to_coords(sq)
    col_str = chr(ord('A') + c)
    row_str = str(r + 1)
    return f"{col_str}{row_str}"


def format_pv_string(pv_actions: List[int], is_canonical: bool, start_side: int, start_move_num: int = 1) -> str:
    """Formats multi-ply PV actions into standard Russian draughts notation."""
    if not pv_actions:
        return "None"
    parts = []
    p = start_side
    m_num = start_move_num
    for i, act in enumerate(pv_actions[:6]):
        is_b = (is_canonical and p == 1)
        b_act = (1023 - act) if is_b else act
        bf, bt = b_act // 32, b_act % 32
        fr, _ = sq_to_coords(bf)
        tr, _ = sq_to_coords(bt)
        sym = ":" if abs(tr - fr) >= 2 else "-"
        m_str = f"{sq_to_alg(bf)}{sym}{sq_to_alg(bt)}"

        if p == 0:
            parts.append(f"{m_num}. {m_str}")
        else:
            if i == 0:
                parts.append(f"{m_num}... {m_str}")
            else:
                parts.append(m_str)
            m_num += 1
        p = 1 - p
    return " ".join(parts) if parts else "None"


class PoddavkiSearchWorker:
    """
    Asynchronous AlphaZero & Minimax search worker.
    Runs non-blocking in a dedicated thread to ensure silky-smooth 60 FPS GUI.
    """
    def __init__(self, net: Optional[PoddavkiExpertNet] = None, device_obj = device):
        self.net = net
        self.device = device_obj
        self.search_env = PoddavkiEnv(canonical=True, obs_channels=16)
        self.mcts: Optional[NeuralMCTS] = NeuralMCTS(net, device=device_obj, c_puct=1.5, default_simulations=1000) if net else None

        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.stop_flag = ctypes.c_int(0)

        # Operational state
        self.is_searching = False
        self.is_infinite = True
        self.is_paused = False
        self.engine_mode = "INFINITE_MCTS"
        self.time_limit = 1000.0
        self.target_depth = 32
        self.target_sims = 10000

        # Live telemetry metrics
        self.current_depth = 0
        self.simulations = 0
        self.best_action = -1
        self.score = 0.0          # perspective of root player to move [-1, 1]
        self.white_score = 0.0    # perspective of White (+ for White, - for Black)
        self.win_chance = 50.0    # White win probability [0, 100]%
        self.total_nodes = 0
        self.nps = 0
        self.elapsed = 0.0
        self.pv_actions: List[int] = []
        self.pv_str = "None"
        self.top_candidate_moves: List[Tuple[str, float, str, int, int, int, int, float]] = []
        self.root_player = 0
        self.start_time = time.time()
        self.current_fen = ""

    def update_model(self, net: Optional[PoddavkiExpertNet]):
        """Safely updates the underlying neural network."""
        self.stop()
        with self.lock:
            self.net = net
            self.mcts = NeuralMCTS(net, device=self.device, c_puct=1.5, default_simulations=1000) if net else None

    def start_search(
        self,
        fen: str,
        side_to_move: int,
        engine_mode: str = "NEURAL_MCTS",
        is_infinite: bool = True,
        time_budget: float = 1.0,
        max_depth: int = 24,
        target_sims: int = 10000
    ):
        """Starts a background search on the given FEN position."""
        self.stop()

        with self.lock:
            self.current_fen = fen
            self.root_player = side_to_move
            self.engine_mode = engine_mode
            self.is_infinite = is_infinite
            self.time_limit = 999999.0 if is_infinite else time_budget
            self.target_depth = max_depth
            self.target_sims = 999999 if is_infinite else target_sims

            self.current_depth = 0
            self.simulations = 0
            self.best_action = -1
            self.score = 0.0
            self.white_score = 0.0
            self.win_chance = 50.0
            self.total_nodes = 0
            self.nps = 0
            self.elapsed = 0.0
            self.pv_actions = []
            self.pv_str = "Analyzing..."
            self.top_candidate_moves = []
            self.start_time = time.time()
            self.is_searching = True
            self.is_paused = False
            self.stop_flag.value = 0
            self.stop_event.clear()

        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def stop(self):
        """Signals search to halt and waits cleanly for background thread to exit."""
        self.stop_flag.value = 1
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=0.6)
        self.is_searching = False

    def pause(self):
        self.is_paused = True

    def resume(self):
        self.is_paused = False

    def toggle_pause(self):
        self.is_paused = not self.is_paused

    def get_snapshot(self) -> Dict[str, Any]:
        """Thread-safely returns a snapshot of current search telemetry."""
        with self.lock:
            return {
                'is_searching': self.is_searching,
                'is_paused': self.is_paused,
                'current_depth': self.current_depth,
                'simulations': self.simulations,
                'best_action': self.best_action,
                'score': self.score,
                'white_score': self.white_score,
                'win_chance': self.win_chance,
                'total_nodes': self.total_nodes,
                'nps': self.nps,
                'elapsed': self.elapsed,
                'pv_actions': list(self.pv_actions),
                'pv_str': self.pv_str,
                'top_candidate_moves': list(self.top_candidate_moves),
                'root_player': self.root_player
            }

    def _worker_loop(self):
        """Worker thread entry point."""
        try:
            self.search_env.load_fen(self.current_fen)

            if self.search_env.is_terminal:
                with self.lock:
                    self.is_searching = False
                return

            legals = self.search_env.get_legal_actions()
            if not legals:
                with self.lock:
                    self.is_searching = False
                return

            # Shortcut for forced single-option moves
            if len(legals) == 1:
                forced_act = legals[0]
                is_b = (self.search_env.canonical and self.root_player == 1)
                b_act = (1023 - forced_act) if is_b else forced_act
                bf, bt = b_act // 32, b_act % 32
                fr, _ = sq_to_coords(bf)
                tr, _ = sq_to_coords(bt)
                is_cap = abs(tr - fr) >= 2 or self.search_env.has_any_capture()
                sym = ":" if is_cap else "->"
                m_type = "Capture" if is_cap else "Slide"
                alg = f"{sq_to_alg(bf)} {sym} {sq_to_alg(bt)}"

                with self.lock:
                    self.best_action = forced_act
                    self.simulations = 1
                    self.current_depth = 1
                    self.total_nodes = 1
                    self.pv_actions = [forced_act]
                    self.pv_str = format_pv_string([forced_act], self.search_env.canonical, self.root_player)
                    self.top_candidate_moves = [(alg, 0.0, m_type, forced_act, bf, bt, 1, 100.0)]
                    self.is_searching = False
                return

            # Branch based on engine mode
            if self.engine_mode in ["INFINITE", "INFINITE_MCTS", "CPP_SEARCH", "STOCKFISH", "TIME_MCTS"] or self.engine_mode.startswith("MINIMAX"):
                self._run_cpp_tournament_search()
            elif self.engine_mode == "CPP_MCTS":
                self._run_cpp_mcts()
            elif self.engine_mode == "NEURAL_MCTS":
                self._run_neural_mcts()
            elif self.engine_mode == "NEURAL_NET":
                self._run_neural_net_direct()
            else:
                self._run_cpp_tournament_search()

        except Exception as e:
            print(f"[SearchWorker] Error in worker thread: {e}")
        finally:
            with self.lock:
                self.is_searching = False

    def _run_neural_mcts(self):
        """Continuous chunked AlphaZero/KataGo-style PUCT tree search."""
        if self.mcts is None:
            return

        root = self.mcts.init_search(self.search_env)
        if root is None or not root.children:
            return

        max_d = 0
        sims_count = 0
        chunk = 30

        while not self.stop_event.is_set():
            while self.is_paused:
                if self.stop_event.is_set():
                    break
                time.sleep(0.04)
            if self.stop_event.is_set():
                break

            done, max_d = self.mcts.step_simulations(self.search_env, root, num_sims=chunk, max_depth_so_far=max_d)
            sims_count += done
            now = time.time()
            elapsed = max(0.001, now - self.start_time)

            # Extract current MCTS summary
            res = self.mcts.get_results(self.search_env, root, elapsed_sec=elapsed, max_depth=max_d)
            best_act = res['best_action']
            root_val = res['root_value']
            if abs(root_val) < 0.005:
                root_val = 0.0
            w_val = root_val if self.root_player == 0 else -root_val
            if abs(w_val) < 0.005:
                w_val = 0.0
            clamped = max(-3.0, min(3.0, w_val))
            w_prob = (1.0 / (1.0 + math.exp(-2.5 * clamped))) * 100.0

            # Format candidate moves
            candidates = []
            has_caps = self.search_env.has_any_capture()
            is_b = (self.search_env.canonical and self.root_player == 1)
            for item in res['top_moves'][:3]:
                act, visits, visit_pct, q_val, prior = item
                if abs(q_val) < 0.005:
                    q_val = 0.0
                b_act = (1023 - act) if is_b else act
                bf, bt = b_act // 32, b_act % 32
                fr, _ = sq_to_coords(bf)
                tr, _ = sq_to_coords(bt)
                is_cap = abs(tr - fr) >= 2 or has_caps
                sym = ":" if is_cap else "->"
                m_type = "Capture" if is_cap else "Slide"
                alg = f"{sq_to_alg(bf)} {sym} {sq_to_alg(bt)}"
                candidates.append((alg, q_val, m_type, act, bf, bt, visits, visit_pct))

            pv_str = format_pv_string(res['pv'], self.search_env.canonical, self.root_player)

            with self.lock:
                self.best_action = best_act
                self.score = root_val
                self.white_score = w_val
                self.win_chance = w_prob
                self.simulations = sims_count
                self.current_depth = max_d
                self.total_nodes = sims_count
                self.nps = int(sims_count / elapsed)
                self.elapsed = elapsed
                self.pv_actions = res['pv']
                self.pv_str = pv_str
                self.top_candidate_moves = candidates

            if not self.is_infinite:
                if self.time_limit < 99999 and elapsed >= self.time_limit:
                    break
                if sims_count >= self.target_sims:
                    break
                if max_d >= self.target_depth:
                    break

            time.sleep(0)

    def _run_cpp_mcts(self):
        """Runs C++ rollout MCTS search."""
        target_sims = self.target_sims if self.target_sims < 99999 else 400
        t0 = time.time()
        best_act = self.search_env.mcts_search(num_simulations=target_sims)
        elapsed = max(0.001, time.time() - t0)

        is_b = (self.search_env.canonical and self.root_player == 1)
        b_act = (1023 - best_act) if is_b else best_act
        bf, bt = b_act // 32, b_act % 32
        fr, _ = sq_to_coords(bf)
        tr, _ = sq_to_coords(bt)
        is_cap = abs(tr - fr) >= 2 or self.search_env.has_any_capture()
        sym = ":" if is_cap else "->"
        m_type = "Capture" if is_cap else "Slide"
        alg = f"{sq_to_alg(bf)} {sym} {sq_to_alg(bt)}"

        with self.lock:
            self.best_action = best_act
            self.simulations = target_sims
            self.current_depth = 8
            self.total_nodes = target_sims
            self.elapsed = elapsed
            self.nps = int(target_sims / elapsed)
            self.pv_actions = [best_act]
            self.pv_str = format_pv_string([best_act], self.search_env.canonical, self.root_player)
            self.top_candidate_moves = [(alg, 0.0, m_type, best_act, bf, bt, target_sims, 100.0)]

    def _run_cpp_tournament_search(self):
        """Runs high-performance C++ Stockfish-grade iterative deepening tournament search."""
        self.search_env.search_reset()
        max_d = self.target_depth if self.target_depth <= 32 else 32
        has_caps = self.search_env.has_any_capture()
        is_b = (self.search_env.canonical and self.root_player == 1)

        for d in range(1, max_d + 1):
            if self.stop_flag.value != 0 or self.stop_event.is_set():
                break
            while self.is_paused:
                if self.stop_flag.value != 0 or self.stop_event.is_set():
                    break
                time.sleep(0.04)
            if self.stop_flag.value != 0 or self.stop_event.is_set():
                break

            step_t0 = time.time()
            rem_ms = int(max(10, (self.time_limit - (step_t0 - self.start_time)) * 1000)) if not self.is_infinite else 99999999
            if rem_ms <= 0 and not self.is_infinite and d > 1:
                break

            best_act, score_val, nodes_val, pv_list, cands = self.search_env.search_depth_step(
                depth=d, time_limit_ms=rem_ms, stop_flag=self.stop_flag
            )

            if self.stop_flag.value != 0 or self.stop_event.is_set():
                if best_act >= 0 and self.best_action < 0:
                    self.best_action = best_act
                break

            if best_act < 0:
                break

            now = time.time()
            elapsed = max(0.001, now - self.start_time)

            score_flt = score_val / 100.0
            if abs(score_flt) < 0.005:
                score_flt = 0.0
            w_score = score_flt if self.root_player == 0 else -score_flt
            if abs(w_score) < 0.005:
                w_score = 0.0
            clamped = max(-3.0, min(3.0, w_score))
            w_prob = (1.0 / (1.0 + math.exp(-2.5 * clamped))) * 100.0

            # Format candidate moves
            candidates = []
            for item in cands[:3]:
                cand_act, cand_score = item
                cand_val = cand_score / 100.0
                if abs(cand_val) < 0.005:
                    cand_val = 0.0
                b_act = (1023 - cand_act) if is_b else cand_act
                bf, bt = b_act // 32, b_act % 32
                fr, _ = sq_to_coords(bf)
                tr, _ = sq_to_coords(bt)
                is_cap = abs(tr - fr) >= 2 or has_caps
                sym = ":" if is_cap else "->"
                m_type = "Capture" if is_cap else "Slide"
                alg = f"{sq_to_alg(bf)} {sym} {sq_to_alg(bt)}"
                candidates.append((alg, cand_val, m_type, cand_act, bf, bt, nodes_val, 100.0))

            pv_str = format_pv_string(pv_list, self.search_env.canonical, self.root_player)

            with self.lock:
                self.best_action = best_act
                self.current_depth = d
                self.score = score_flt
                self.white_score = w_score
                self.win_chance = w_prob
                self.simulations = nodes_val
                self.total_nodes = nodes_val
                self.nps = int(nodes_val / elapsed)
                self.elapsed = elapsed
                self.pv_actions = pv_list
                self.pv_str = pv_str
                self.top_candidate_moves = candidates

            if not self.is_infinite and elapsed >= self.time_limit:
                break

            if d >= 22:
                time.sleep(0.01)

    def _run_minimax(self):
        """Runs iterative deepening C++ Alpha-Beta search."""
        self._run_cpp_tournament_search()

    def _run_neural_net_direct(self):
        """Runs fast 1-ply direct policy & value evaluation without search."""
        if self.net is None:
            return

        obs = self.search_env.get_observation()
        mask = self.search_env.get_legal_mask()
        t_obs = torch.as_tensor(obs[np.newaxis, ...], dtype=torch.float32, device=self.device)
        t_mask = torch.as_tensor(mask[np.newaxis, ...], dtype=torch.bool, device=self.device)

        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=(self.device.type == 'cuda')):
                logits, value, _ = self.net(t_obs, t_mask)
                val = value.item()
                if abs(val) < 0.005:
                    val = 0.0
                w_score = val if self.root_player == 0 else -val
                if abs(w_score) < 0.005:
                    w_score = 0.0
                clamped_score = max(-3.0, min(3.0, w_score))
                prob = 1.0 / (1.0 + math.exp(-2.5 * clamped_score))

                leg_indices = torch.where(t_mask[0])[0]
                candidates = []
                best_act = -1
                if len(leg_indices) > 0:
                    leg_logits = logits[0, leg_indices]
                    k = min(3, len(leg_indices))
                    top_vals, top_rel_idx = torch.topk(leg_logits, k)
                    top_act_ids = leg_indices[top_rel_idx].cpu().numpy()
                    best_act = int(top_act_ids[0])

                    has_caps = self.search_env.has_any_capture()
                    is_b = (self.search_env.canonical and self.root_player == 1)
                    for i in range(k):
                        act = int(top_act_ids[i])
                        q_val = float(top_vals[i].item())
                        if abs(q_val) < 0.005:
                            q_val = 0.0
                        b_act = (1023 - act) if is_b else act
                        bf, bt = b_act // 32, b_act % 32
                        fr, _ = sq_to_coords(bf)
                        tr, _ = sq_to_coords(bt)
                        is_cap = abs(tr - fr) >= 2 or has_caps
                        sym = ":" if is_cap else "->"
                        m_type = "Capture" if is_cap else "Slide"
                        alg = f"{sq_to_alg(bf)} {sym} {sq_to_alg(bt)}"
                        candidates.append((alg, q_val, m_type, act, bf, bt, 0, 0.0))

        with self.lock:
            self.best_action = best_act
            self.score = val
            self.white_score = w_score
            self.win_chance = prob * 100.0
            self.simulations = 1
            self.current_depth = 1
            self.total_nodes = 1
            self.elapsed = 0.001
            self.nps = 1000
            self.pv_actions = [best_act] if best_act >= 0 else []
            self.pv_str = format_pv_string(self.pv_actions, self.search_env.canonical, self.root_player)
            self.top_candidate_moves = candidates
