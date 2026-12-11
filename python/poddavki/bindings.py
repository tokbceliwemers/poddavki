import ctypes
import os
import sys
import numpy as np

# Find DLL / shared library
_dll_name = "libpoddavki_engine.dll" if sys.platform == "win32" else "libpoddavki_engine.so"
_search_dirs = [
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "build")),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
    os.path.abspath(os.path.dirname(__file__)),
    os.getcwd(),
]

_lib = None
for d in _search_dirs:
    p = os.path.join(d, _dll_name)
    if os.path.exists(p):
        _lib = ctypes.CDLL(p)
        break

if _lib is None:
    raise FileNotFoundError(
        f"Could not find {_dll_name} in search paths: {_search_dirs}. "
        "Please build the engine first using cmake or ninja."
    )

# C API bindings
_lib.poddavki_init.argtypes = []
_lib.poddavki_init.restype = None

_lib.poddavki_game_create.argtypes = [ctypes.c_uint16]
_lib.poddavki_game_create.restype = ctypes.c_void_p

_lib.poddavki_game_destroy.argtypes = [ctypes.c_void_p]
_lib.poddavki_game_destroy.restype = None

_lib.poddavki_game_reset.argtypes = [ctypes.c_void_p]
_lib.poddavki_game_reset.restype = None

_lib.poddavki_game_load_fen.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_lib.poddavki_game_load_fen.restype = ctypes.c_int

_lib.poddavki_game_get_fen.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
_lib.poddavki_game_get_fen.restype = None

_lib.poddavki_game_get_hash.argtypes = [ctypes.c_void_p]
_lib.poddavki_game_get_hash.restype = ctypes.c_uint64

_lib.poddavki_game_apply_action.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.poddavki_game_apply_action.restype = ctypes.c_int

_lib.poddavki_game_undo.argtypes = [ctypes.c_void_p]
_lib.poddavki_game_undo.restype = ctypes.c_int

_lib.poddavki_game_is_terminal.argtypes = [ctypes.c_void_p]
_lib.poddavki_game_is_terminal.restype = ctypes.c_int

_lib.poddavki_game_get_result.argtypes = [ctypes.c_void_p]
_lib.poddavki_game_get_result.restype = ctypes.c_int

_lib.poddavki_game_get_side_to_move.argtypes = [ctypes.c_void_p]
_lib.poddavki_game_get_side_to_move.restype = ctypes.c_int

_lib.poddavki_game_get_reward.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.poddavki_game_get_reward.restype = ctypes.c_float

_lib.poddavki_game_get_observation_8x8.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int
]
_lib.poddavki_game_get_observation_8x8.restype = None

_lib.poddavki_game_get_observation_16x8x8.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int
]
_lib.poddavki_game_get_observation_16x8x8.restype = None

_lib.poddavki_game_get_observation_compact.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int
]
_lib.poddavki_game_get_observation_compact.restype = None

_lib.poddavki_game_get_action_mask.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint8)
]
_lib.poddavki_game_get_action_mask.restype = None

_lib.poddavki_game_get_legal_moves.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int
]
_lib.poddavki_game_get_legal_moves.restype = ctypes.c_int

_lib.poddavki_game_render.argtypes = [
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_int
]
_lib.poddavki_game_render.restype = None

_lib.poddavki_game_has_any_capture.argtypes = [ctypes.c_void_p]
_lib.poddavki_game_has_any_capture.restype = ctypes.c_int

_lib.poddavki_ai_search.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
_lib.poddavki_ai_search.restype = ctypes.c_int

_lib.poddavki_mcts_search.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
_lib.poddavki_mcts_search.restype = ctypes.c_int

_lib.poddavki_perft.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.poddavki_perft.restype = ctypes.c_uint64

# High-Performance Tournament Searcher API
_lib.poddavki_search_reset.argtypes = []
_lib.poddavki_search_reset.restype = None

_lib.poddavki_search_depth_step.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int)
]
_lib.poddavki_search_depth_step.restype = ctypes.c_int

# Vectorized Environment C API bindings
_lib.poddavki_vec_create.argtypes = [ctypes.c_int, ctypes.c_uint16]
_lib.poddavki_vec_create.restype = ctypes.c_void_p

_lib.poddavki_vec_destroy.argtypes = [ctypes.c_void_p]
_lib.poddavki_vec_destroy.restype = None

_lib.poddavki_vec_reset_all.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8)
]
_lib.poddavki_vec_reset_all.restype = None

_lib.poddavki_vec_reset_all_16ch.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8)
]
_lib.poddavki_vec_reset_all_16ch.restype = None

_lib.poddavki_vec_reset_env.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8)
]
_lib.poddavki_vec_reset_env.restype = None

_lib.poddavki_vec_reset_env_16ch.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8)
]
_lib.poddavki_vec_reset_env_16ch.restype = None

_lib.poddavki_vec_step.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8)
]
_lib.poddavki_vec_step.restype = None

_lib.poddavki_vec_step_16ch.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_float)
]
_lib.poddavki_vec_step_16ch.restype = None

# Initialize tables
_lib.poddavki_init()

def get_lib():
    return _lib
