import ctypes
import numpy as np
from typing import Tuple, Optional
from .bindings import get_lib

class VecPoddavkiEnv:
    """
    High-performance Vectorized C++ Environment for Reinforcement Learning.
    Supports both 16-channel expert representation and standard 5-channel representation.
    """

    def __init__(self, num_envs: int = 64, max_halfmoves: int = 200, obs_channels: int = 5, pin_memory: bool = False):
        self.lib = get_lib()
        self.num_envs = num_envs
        self.max_halfmoves = max_halfmoves
        self.obs_channels = obs_channels
        self.pin_memory = pin_memory
        self.ptr = self.lib.poddavki_vec_create(num_envs, max_halfmoves)

        # Allocate contiguous shared buffers (optionally pinned for zero-copy PCIe DMA)
        self._pinned_obs_t = None
        self._pinned_mask_t = None
        if pin_memory:
            try:
                import torch
                if torch.cuda.is_available():
                    self._pinned_obs_t = torch.zeros((num_envs, obs_channels, 8, 8), dtype=torch.float32, pin_memory=True)
                    self._pinned_mask_t = torch.zeros((num_envs, 1024), dtype=torch.uint8, pin_memory=True)
                    self.obs_buf = self._pinned_obs_t.numpy()
                    self.mask_buf = self._pinned_mask_t.numpy()
            except Exception:
                self._pinned_obs_t = None
                self._pinned_mask_t = None

        if self._pinned_obs_t is None:
            self.obs_buf = np.zeros((num_envs, obs_channels, 8, 8), dtype=np.float32)
            self.mask_buf = np.zeros((num_envs, 1024), dtype=np.uint8)

        self.rewards_buf = np.zeros(num_envs, dtype=np.float32)
        self.dones_buf = np.zeros(num_envs, dtype=np.uint8)
        self.aux_scores_buf = np.zeros(num_envs, dtype=np.float32)

        # ctypes pointers
        self._obs_p = self.obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._mask_p = self.mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._rewards_p = self.rewards_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._dones_p = self.dones_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._aux_p = self.aux_scores_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def close(self):
        """Release underlying C++ vectorized environment."""
        if hasattr(self, 'ptr') and self.ptr:
            self.lib.poddavki_vec_destroy(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """Reset all environments and return batched observations and legal masks."""
        if self.obs_channels == 16:
            self.lib.poddavki_vec_reset_all_16ch(self.ptr, self._obs_p, self._mask_p)
        else:
            self.lib.poddavki_vec_reset_all(self.ptr, self._obs_p, self._mask_p)
        return self.obs_buf, self.mask_buf.view(bool)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Step all environments in parallel.
        Returns: (obs_batch, rewards_batch, dones_batch, legal_masks_batch)
        """
        if not isinstance(actions, np.ndarray) or actions.dtype != np.int32 or not actions.flags.c_contiguous:
            actions = np.ascontiguousarray(actions, dtype=np.int32)

        actions_p = actions.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

        if self.obs_channels == 16:
            self.lib.poddavki_vec_step_16ch(
                self.ptr,
                actions_p,
                self._rewards_p,
                self._dones_p,
                self._obs_p,
                self._mask_p,
                self._aux_p
            )
        else:
            self.lib.poddavki_vec_step(
                self.ptr,
                actions_p,
                self._rewards_p,
                self._dones_p,
                self._obs_p,
                self._mask_p
            )

        return self.obs_buf, self.rewards_buf, self.dones_buf.view(bool), self.mask_buf.view(bool)

    def get_aux_scores(self) -> np.ndarray:
        """Returns the material imbalance differential for auxiliary head supervision."""
        return self.aux_scores_buf.copy()

    @property
    def pinned_tensors(self):
        """Returns (obs_tensor, mask_tensor) in pinned memory if pin_memory was enabled."""
        return self._pinned_obs_t, self._pinned_mask_t
