import ctypes
import numpy as np
from typing import Tuple, Dict, Any, List, Optional
from .bindings import get_lib

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GymBase = gym.Env
except ImportError:
    try:
        import gym
        from gym import spaces
        _GymBase = gym.Env
    except ImportError:
        _GymBase = object
        spaces = None

# Result enum
RESULT_ONGOING = 0
RESULT_WIN_WHITE = 1
RESULT_WIN_BLACK = 2
RESULT_DRAW = 3

class PoddavkiEnv(_GymBase):
    """
    Gymnasium/Gym-compatible environment for Russian Give-away draughts (Poddavki).
    Goal: Lose all pieces or be blocked to win!
    """
    metadata = {"render_modes": ["ansi", "human"]}

    def __init__(self, max_halfmoves: int = 200, canonical: bool = True, obs_channels: int = 5, render_mode: Optional[str] = None):
        if _GymBase is not object:
            super().__init__()
        self.lib = get_lib()
        self.max_halfmoves = max_halfmoves
        self.canonical = canonical
        self.obs_channels = obs_channels
        self.render_mode = render_mode
        self.ptr = self.lib.poddavki_game_create(max_halfmoves)

        if spaces is not None:
            self.action_space = spaces.Discrete(1024)
            low_val = -1.0 if obs_channels == 16 else 0.0
            self.observation_space = spaces.Box(
                low=low_val, high=1.0, shape=(obs_channels, 8, 8), dtype=np.float32
            )

        self._obs_size = obs_channels * 64
        self._obs_buf = (ctypes.c_float * self._obs_size)()
        self._mask_buf = (ctypes.c_uint8 * 1024)()
        self._render_buf = ctypes.create_string_buffer(2048)

    def __del__(self):
        self.close()

    def close(self):
        if hasattr(self, 'ptr') and self.ptr:
            self.lib.poddavki_game_destroy(self.ptr)
            self.ptr = None

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if _GymBase is not object and hasattr(super(), 'reset'):
            super().reset(seed=seed)
        self.lib.poddavki_game_reset(self.ptr)
        obs = self.get_observation()
        mask = self.get_legal_mask()
        info = {
            "action_mask": mask,
            "legal_mask": mask,
            "side_to_move": self.side_to_move,
            "fen": self.to_fen()
        }
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        player_who_moved = self.side_to_move
        actual_action = int(action)
        if self.canonical and player_who_moved == 1:
            actual_action = 1023 - actual_action
        legal = self.lib.poddavki_game_apply_action(self.ptr, actual_action)

        if not legal and not self.is_terminal:
            # Illegal action penalty
            obs = self.get_observation()
            mask = self.get_legal_mask()
            return obs, -1.0, True, False, {"error": "illegal_move", "action_mask": mask, "legal_mask": mask}

        is_term = bool(self.is_terminal)
        res = self.result
        truncated = is_term and (res == RESULT_DRAW)
        terminated = is_term and not truncated
        reward = self.lib.poddavki_game_get_reward(self.ptr, player_who_moved)

        obs = self.get_observation()
        mask = self.get_legal_mask()
        info = {
            "action_mask": mask,
            "legal_mask": mask,
            "side_to_move": self.side_to_move,
            "result": res,
            "fen": self.to_fen()
        }
        return obs, reward, terminated, truncated, info

    def has_any_capture(self) -> bool:
        if not hasattr(self, 'ptr') or not self.ptr:
            return False
        return bool(self.lib.poddavki_game_has_any_capture(self.ptr))

    def get_observation(self) -> np.ndarray:
        if self.obs_channels == 16:
            self.lib.poddavki_game_get_observation_16x8x8(
                self.ptr,
                self._obs_buf,
                1 if self.canonical else 0
            )
            return np.ctypeslib.as_array(self._obs_buf).reshape((16, 8, 8)).copy()
        else:
            self.lib.poddavki_game_get_observation_8x8(
                self.ptr,
                self._obs_buf,
                1 if self.canonical else 0
            )
            return np.ctypeslib.as_array(self._obs_buf).reshape((5, 8, 8)).copy()

    def get_legal_mask(self) -> np.ndarray:
        self.lib.poddavki_game_get_action_mask(self.ptr, self._mask_buf)
        mask = np.ctypeslib.as_array(self._mask_buf).astype(bool).copy()
        if self.canonical and self.side_to_move == 1:
            mask = mask[::-1].copy()
        return mask

    def get_legal_actions(self) -> List[int]:
        buf = (ctypes.c_int * 256)()
        count = self.lib.poddavki_game_get_legal_moves(self.ptr, buf, 256)
        actions = [buf[i] for i in range(count)]
        if self.canonical and self.side_to_move == 1:
            actions = [1023 - a for a in actions]
        return actions

    @property
    def side_to_move(self) -> int:
        return self.lib.poddavki_game_get_side_to_move(self.ptr)

    @property
    def is_terminal(self) -> bool:
        return bool(self.lib.poddavki_game_is_terminal(self.ptr))

    @property
    def result(self) -> int:
        return self.lib.poddavki_game_get_result(self.ptr)

    def undo(self) -> bool:
        return bool(self.lib.poddavki_game_undo(self.ptr))

    def to_fen(self) -> str:
        buf = ctypes.create_string_buffer(256)
        self.lib.poddavki_game_get_fen(self.ptr, buf, 256)
        return buf.value.decode("utf-8")

    def get_hash(self) -> int:
        return int(self.lib.poddavki_game_get_hash(self.ptr))

    def load_fen(self, fen: str) -> bool:
        return bool(self.lib.poddavki_game_load_fen(self.ptr, fen.encode("utf-8")))

    def render(self) -> str:
        self.lib.poddavki_game_render(self.ptr, self._render_buf, 2048)
        return self._render_buf.value.decode("utf-8")

    def ai_search(self, max_depth: int = 6, time_limit_ms: int = 500) -> int:
        """Call high-performance C++ Alpha-Beta search bot."""
        action = self.lib.poddavki_ai_search(self.ptr, max_depth, time_limit_ms)
        if self.canonical and self.side_to_move == 1 and action >= 0:
            action = 1023 - action
        return action

    def mcts_search(self, num_simulations: int = 400, c_puct: float = 1.5) -> int:
        """Call high-performance C++ Rollout MCTS search bot."""
        action = self.lib.poddavki_mcts_search(self.ptr, int(num_simulations), ctypes.c_float(c_puct))
        if self.canonical and self.side_to_move == 1 and action >= 0:
            action = 1023 - action
        return action

    def perft(self, depth: int) -> int:
        """Run C++ perft to count leaf nodes at depth."""
        return self.lib.poddavki_perft(self.ptr, depth)

    def search_reset(self):
        """Reset transposition table and search heuristics of the C++ searcher."""
        self.lib.poddavki_search_reset()

    def search_depth_step(
        self,
        depth: int,
        time_limit_ms: int = 1000,
        stop_flag: Optional[ctypes.c_int] = None
    ) -> Tuple[int, int, int, List[int], List[Tuple[int, int]]]:
        """
        Executes one iterative deepening depth step of C++ Tournament Search.
        Returns:
            (best_action, score, nodes_searched, pv_actions, candidate_moves)
            where candidate_moves is a list of (action_id, score).
        """
        out_score = ctypes.c_int(0)
        out_nodes = ctypes.c_uint64(0)
        pv_buf = (ctypes.c_int * 64)()
        out_pv_len = ctypes.c_int(0)
        cand_act_buf = (ctypes.c_int * 8)()
        cand_score_buf = (ctypes.c_int * 8)()
        out_cand_count = ctypes.c_int(0)

        p_stop = ctypes.byref(stop_flag) if stop_flag is not None else None

        best_act = self.lib.poddavki_search_depth_step(
            self.ptr,
            int(depth),
            int(time_limit_ms),
            p_stop,
            ctypes.byref(out_score),
            ctypes.byref(out_nodes),
            pv_buf,
            ctypes.byref(out_pv_len),
            cand_act_buf,
            cand_score_buf,
            ctypes.byref(out_cand_count)
        )

        pv_list = [int(pv_buf[i]) for i in range(out_pv_len.value)]
        cands = [
            (int(cand_act_buf[i]), int(cand_score_buf[i]))
            for i in range(out_cand_count.value)
        ]

        if self.canonical and self.side_to_move == 1:
            if best_act >= 0:
                best_act = 1023 - best_act
            pv_list = [(1023 - a) if a >= 0 else a for a in pv_list]
            cands = [((1023 - a), s) for a, s in cands]

        return best_act, out_score.value, out_nodes.value, pv_list, cands
