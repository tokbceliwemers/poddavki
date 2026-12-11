"""
Poddavki (Russian Give-away Draughts / Шашки-Поддавки) Interactive GUI
Tournament-Grade Pygame Application

Features:
  - Exact Visual Style & Architecture matching Russian Corners Arena:
    * Vertical Evaluation Bar on far left with floating animated score pill and center equality notch
    * Tournament Draughts Board with wooden frame, bevels, coordinates (A-H, 1-8), last-move highlights, piece hover
    * 3D Tournament Checkers Pieces (White & Black) with gold vector crowns for Flying Kings
    * Pulsing crimson highlights on mandatory capture pieces
    * Anti-aliased best-move arrow pointing from source to target with animated sinusoidal pulse
    * Side Panel with Model Selector, Engine Live Eval Card, Best Move Button (Space), Candidate Move Cards
    * Interactive Move History Sheet with 2-column notation (WHITE vs BLACK) and replay navigation (|<<, <, >, >>)
    * Match Status Card with piece counters, turn indicator, and Poddavki win state
    * Side Selector (White 1st / Black 2nd)
    * Engine Modes: Neural Net (HoF SE-ResNet-6), Minimax (Depth 2, 4, 6), Greedy Capture, Pass & Play 2P
    * Dedicated Autoplay (Watch AI vs AI) with smooth move delay
    * Quick tools: Help modal, Rotate/Flip board, Toggle best-move arrow, Toggle Fullscreen
    * Bottom Action Dock: Undo Move (U) and Restart Match (R) with safe two-step confirmation
"""

import os
import sys
import time
import math
import threading
from typing import Tuple, List, Optional, Dict, Any
import numpy as np
import pygame
import torch

# Path resolution to allow launching from gui/ directory or project root
GUI_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(GUI_DIR, ".."))

for p in [PROJECT_ROOT, os.path.join(PROJECT_ROOT, "python"), GUI_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from poddavki import PoddavkiEnv, NeuralMCTS
from train_expert import PoddavkiExpertNet, device
from search_worker import PoddavkiSearchWorker, format_pv_string

# =========================================================================
# COLOR PALETTE & VISUAL THEME (Modern Slate, Walnut & Tournament Draughts)
# =========================================================================
BG_COLOR = (18, 20, 26)
PANEL_COLOR = (26, 30, 40)
PANEL_BORDER = (46, 52, 68)
CARD_BG = (21, 24, 32)
CARD_BORDER = (42, 48, 64)

TEXT_COLOR = (240, 244, 252)
TEXT_MUTED = (136, 144, 162)
TEXT_ACCENT = (90, 175, 255)

# Board & Tiles
BOARD_FRAME = (44, 32, 22)
BOARD_FRAME_BORDER = (86, 62, 42)
BOARD_BEVEL = (26, 18, 12)
SQ_LIGHT = (238, 216, 184)
SQ_DARK = (168, 118, 78)

# Highlights & Indicators
HIGHLIGHT_SELECT = (255, 215, 0)
HIGHLIGHT_SELECT_GLOW = (255, 215, 0, 70)
HIGHLIGHT_HOVER = (60, 180, 255, 90)
HIGHLIGHT_LAST_FROM = (70, 140, 240, 110)
HIGHLIGHT_LAST_TO = (50, 160, 255, 160)
COLOR_MANDATORY_CAP = (255, 50, 50)

# Checkers Pieces (3D Tournament Draughts)
WHITE_PIECE = (246, 248, 252)
WHITE_RIM = (192, 198, 210)
WHITE_RIDGE = (220, 225, 235)
BLACK_PIECE = (34, 36, 44)
BLACK_RIM = (68, 74, 86)
BLACK_RIDGE = (52, 56, 66)
GOLD_CROWN = (255, 215, 0)
GOLD_CROWN_BORDER = (160, 130, 10)

# UI Elements & Buttons
BTN_COLOR = (38, 43, 56)
BTN_HOVER = (52, 58, 76)
BTN_ACTIVE = (45, 120, 215)
BTN_SUCCESS = (34, 145, 78)
BTN_SUCCESS_HOVER = (42, 175, 94)
BTN_DANGER = (160, 48, 48)
BTN_DANGER_HOVER = (190, 60, 60)

# Arrows
ARROW_COLOR = (45, 215, 120, 225)
ARROW_BORDER = (12, 50, 26, 245)
ARROW_PREVIEW = (60, 190, 255, 210)


# =========================================================================
# COORDINATE CONVERSIONS & CHESS / DRAUGHTS NOTATION
# =========================================================================
def sq_to_coords(sq: int) -> Tuple[int, int]:
    """Map 0..31 dark square index to (rank 0..7, file 0..7)."""
    r = sq // 4
    c = (sq % 4) * 2 + (r % 2)
    return r, c


def coords_to_sq(r: int, c: int) -> Optional[int]:
    """Map (rank 0..7, file 0..7) to 0..31 dark square index, or None if light square."""
    if (r + c) % 2 == 0 and 0 <= r < 8 and 0 <= c < 8:
        return r * 4 + c // 2
    return None


def sq_to_alg(sq: int) -> str:
    """Converts 0..31 dark square index to algebraic notation (e.g. A1, C3, H8)."""
    r, c = sq_to_coords(sq)
    col_str = chr(ord('A') + c)
    row_str = str(r + 1)
    return f"{col_str}{row_str}"


def parse_fen_pieces(fen: str) -> Dict[int, Tuple[int, bool]]:
    """
    Parses FEN into {sq_idx (0..31): (side (0:White, 1:Black), is_king (bool))}
    Exact absolute board coordinates matching Russian draughts squares 1..32.
    """
    parts = fen.split(":")
    pieces = {}
    for part in parts[1:]:
        if not part:
            continue
        side = 0 if part[0] == "W" else 1
        for token in part[1:].split(","):
            if not token:
                continue
            is_king = token.startswith("K")
            sq_num = int(token[1:] if is_king else token)
            pieces[sq_num - 1] = (side, is_king)
    return pieces


def find_default_checkpoint() -> str:
    """Intelligently locate the strongest available trained AI checkpoint."""
    candidates = [
        os.path.join(PROJECT_ROOT, "models", "poddavki_hall_of_fame_best.pt"),
        os.path.join(PROJECT_ROOT, "models", "poddavki_expert_latest.pt"),
        os.path.join(PROJECT_ROOT, "poddavki_expert.pt"),
        os.path.join(GUI_DIR, "models", "poddavki_hall_of_fame_best.pt"),
        os.path.join(GUI_DIR, "poddavki_expert.pt"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return os.path.join(PROJECT_ROOT, "models", "poddavki_hall_of_fame_best.pt")


def list_available_checkpoints() -> List[Tuple[str, str]]:
    """Return list of (file_path, display_label) for all available checkpoints."""
    ckpts = []
    defs = [
        (os.path.join(PROJECT_ROOT, "models", "poddavki_hall_of_fame_best.pt"), "HoF Reigning Champion (Gen 10.5k)"),
        (os.path.join(PROJECT_ROOT, "models", "poddavki_expert_latest.pt"), "Latest Training Checkpoint"),
        (os.path.join(PROJECT_ROOT, "poddavki_expert.pt"), "Exported Root Model"),
        (os.path.join(PROJECT_ROOT, "models", "hall_of_fame", "ancestor_gen_000.pt"), "Gen 0 Seed Ancestor"),
    ]
    for p, label in defs:
        if os.path.isfile(p):
            ckpts.append((os.path.abspath(p), label))
    return ckpts


# =========================================================================
# PROCEDURAL VECTOR ICONS ENGINE (Zero Missing Glyphs, Crystal Sharp)
# =========================================================================
def draw_vector_rotate(surf: pygame.Surface, cx: int, cy: int, radius: int, color: tuple, width: int = 2):
    """Draws a smooth circular arrow representing 180° rotation."""
    rect = pygame.Rect(cx - radius, cy - radius, radius * 2, radius * 2)
    start_angle = math.radians(35)
    end_angle = math.radians(290)
    pygame.draw.arc(surf, color, rect, start_angle, end_angle, width)
    tip_x = cx + radius * math.cos(end_angle)
    tip_y = cy - radius * math.sin(end_angle)
    tangent_angle = end_angle + math.pi / 2
    head_len = radius * 0.55
    head_w = radius * 0.45
    p1 = (tip_x, tip_y)
    p2 = (tip_x - head_len * math.cos(tangent_angle) + head_w * math.sin(tangent_angle),
          tip_y + head_len * math.sin(tangent_angle) + head_w * math.cos(tangent_angle))
    p3 = (tip_x - head_len * math.cos(tangent_angle) - head_w * math.sin(tangent_angle),
          tip_y + head_len * math.sin(tangent_angle) - head_w * math.cos(tangent_angle))
    pygame.draw.polygon(surf, color, [p1, p2, p3])


def draw_vector_arrow(surf: pygame.Surface, cx: int, cy: int, size: int, color: tuple, angle: float = 0.0):
    """Draws a directional arrow (default pointing right angle=0)."""
    w = size
    h = size * 0.6
    shaft_w = max(2.0, h * 0.4)
    head_len = w * 0.45
    pts = [
        (-w / 2, -shaft_w / 2),
        (w / 2 - head_len, -shaft_w / 2),
        (w / 2 - head_len, -h / 2),
        (w / 2, 0),
        (w / 2 - head_len, h / 2),
        (w / 2 - head_len, shaft_w / 2),
        (-w / 2, shaft_w / 2)
    ]
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    rot_pts = [(cx + x * cos_a - y * sin_a, cy + x * sin_a + y * cos_a) for x, y in pts]
    pygame.draw.polygon(surf, color, rot_pts)


def draw_vector_target(surf: pygame.Surface, cx: int, cy: int, radius: int, color: tuple):
    """Draws a bullseye / target reticle."""
    pygame.draw.circle(surf, color, (cx, cy), radius, 2)
    pygame.draw.circle(surf, color, (cx, cy), max(2, radius // 3))
    tick_len = radius * 0.4
    pygame.draw.line(surf, color, (cx, cy - radius - tick_len), (cx, cy - radius + 2), 2)
    pygame.draw.line(surf, color, (cx, cy + radius - 2), (cx, cy + radius + tick_len), 2)
    pygame.draw.line(surf, color, (cx - radius - tick_len, cy), (cx - radius + 2, cy), 2)
    pygame.draw.line(surf, color, (cx + radius - 2, cy), (cx + radius + tick_len, cy), 2)


def draw_vector_undo(surf: pygame.Surface, cx: int, cy: int, size: int, color: tuple):
    """Draws a curved undo arrow pointing counter-clockwise back."""
    r = size // 2
    rect = pygame.Rect(cx - r, cy - r, r * 2, r * 2)
    pygame.draw.arc(surf, color, rect, math.radians(30), math.radians(200), 2)
    tip_x = cx + r * math.cos(math.radians(200))
    tip_y = cy - r * math.sin(math.radians(200))
    pts = [(tip_x, tip_y), (tip_x + 5, tip_y - 4), (tip_x + 1, tip_y + 6)]
    pygame.draw.polygon(surf, color, pts)


def draw_vector_restart(surf: pygame.Surface, cx: int, cy: int, radius: int, color: tuple):
    """Draws a circular refresh / restart arrow."""
    draw_vector_rotate(surf, cx, cy, radius, color, width=2)


def draw_vector_pause(surf: pygame.Surface, cx: int, cy: int, size: int, color: tuple):
    """Draws two vertical pause bars."""
    bar_w = max(2, size // 4)
    bar_h = size
    gap = max(2, size // 4)
    pygame.draw.rect(surf, color, (cx - gap - bar_w // 2, cy - bar_h // 2, bar_w, bar_h), border_radius=1)
    pygame.draw.rect(surf, color, (cx + gap - bar_w // 2, cy - bar_h // 2, bar_w, bar_h), border_radius=1)


def draw_vector_play(surf: pygame.Surface, cx: int, cy: int, size: int, color: tuple):
    """Draws a right-pointing play triangle."""
    w = size
    h = size
    pts = [(cx - w // 3, cy - h // 2), (cx + 2 * w // 3, cy), (cx - w // 3, cy + h // 2)]
    pygame.draw.polygon(surf, color, pts)


def draw_vector_stone(surf: pygame.Surface, cx: int, cy: int, radius: int, player: int):
    """Draws a miniature 3D tournament draughts stone (0=White, 1=Black)."""
    if player == 0:  # White piece
        pygame.draw.circle(surf, (0, 0, 0, 50), (cx + 1, cy + 2), radius)
        pygame.draw.circle(surf, WHITE_PIECE, (cx, cy), radius)
        pygame.draw.circle(surf, WHITE_RIM, (cx, cy), radius, 2)
        pygame.draw.circle(surf, WHITE_RIDGE, (cx, cy), max(2, radius - 3), 1)
        pygame.draw.circle(surf, (255, 255, 255, 180), (cx - radius // 3, cy - radius // 3), max(2, radius // 3))
    else:  # Black piece
        pygame.draw.circle(surf, (0, 0, 0, 80), (cx + 1, cy + 2), radius)
        pygame.draw.circle(surf, BLACK_PIECE, (cx, cy), radius)
        pygame.draw.circle(surf, BLACK_RIM, (cx, cy), radius, 2)
        pygame.draw.circle(surf, BLACK_RIDGE, (cx, cy), max(2, radius - 3), 1)
        pygame.draw.circle(surf, (110, 118, 135, 120), (cx - radius // 3, cy - radius // 3), max(2, radius // 3))


def draw_vector_crown(surf: pygame.Surface, cx: int, cy: int, size: int, color: tuple = GOLD_CROWN):
    """Draws a sharp, elegant 3-point gold crown for Flying Kings (Дамки)."""
    w = size
    h = int(size * 0.7)
    left = cx - w // 2
    top = cy - h // 2

    # Crown points
    pts = [
        (left, top + h),
        (left, top + int(h * 0.3)),
        (left + int(w * 0.25), top + int(h * 0.5)),
        (cx, top),
        (left + int(w * 0.75), top + int(h * 0.5)),
        (left + w, top + int(h * 0.3)),
        (left + w, top + h),
    ]
    pygame.draw.polygon(surf, color, pts)
    pygame.draw.polygon(surf, GOLD_CROWN_BORDER, pts, 1)

    # Base band and pearl jewels
    pygame.draw.rect(surf, GOLD_CROWN_BORDER, (left, top + h - 2, w, 2))
    jewel_r = max(1, int(size * 0.1))
    pygame.draw.circle(surf, (255, 255, 255), (left, top + int(h * 0.3)), jewel_r)
    pygame.draw.circle(surf, (255, 255, 255), (cx, top), jewel_r)
    pygame.draw.circle(surf, (255, 255, 255), (left + w, top + int(h * 0.3)), jewel_r)


def draw_vector_folder(surf: pygame.Surface, cx: int, cy: int, size: int, color: tuple):
    """Draws a crisp folder icon."""
    w = size
    h = int(size * 0.75)
    tab_w = int(w * 0.45)
    tab_h = max(2, int(h * 0.25))
    x = cx - w // 2
    y = cy - h // 2
    pygame.draw.rect(surf, color, (x, y + tab_h, w, h - tab_h), border_radius=2)
    pygame.draw.polygon(surf, color, [(x, y + tab_h), (x, y), (x + tab_w, y), (x + tab_w + 3, y + tab_h)])


def draw_vector_help(surf: pygame.Surface, cx: int, cy: int, radius: int, color: tuple):
    """Draws a question mark circle."""
    pygame.draw.circle(surf, color, (cx, cy), radius, 2)
    pygame.draw.circle(surf, color, (cx, cy - radius // 3), max(2, radius // 4), 1)
    pygame.draw.circle(surf, color, (cx, cy + radius // 2), max(1, radius // 6))


def draw_vector_fullscreen(surf: pygame.Surface, cx: int, cy: int, size: int, color: tuple, is_fs: bool):
    """Draws a clean fullscreen toggle icon."""
    r = size // 2
    arm = max(3, r // 2)
    w = 2
    if not is_fs:
        pygame.draw.lines(surf, color, False, [(cx - r + arm, cy - r), (cx - r, cy - r), (cx - r, cy - r + arm)], w)
        pygame.draw.lines(surf, color, False, [(cx + r - arm, cy - r), (cx + r, cy - r), (cx + r, cy - r + arm)], w)
        pygame.draw.lines(surf, color, False, [(cx - r + arm, cy + r), (cx - r, cy + r), (cx - r, cy + r - arm)], w)
        pygame.draw.lines(surf, color, False, [(cx + r - arm, cy + r), (cx + r, cy + r), (cx + r, cy + r - arm)], w)
    else:
        pygame.draw.lines(surf, color, False, [(cx - r, cy - arm), (cx - arm, cy - arm), (cx - arm, cy - r)], w)
        pygame.draw.lines(surf, color, False, [(cx + r, cy - arm), (cx + arm, cy - arm), (cx + arm, cy - r)], w)
        pygame.draw.lines(surf, color, False, [(cx - r, cy + arm), (cx - arm, cy + arm), (cx - arm, cy + r)], w)
        pygame.draw.lines(surf, color, False, [(cx + r, cy + arm), (cx + arm, cy + arm), (cx + arm, cy + r)], w)


def draw_vector_nav(surf: pygame.Surface, cx: int, cy: int, size: int, color: tuple, nav_type: str):
    """Draws history navigation symbols: 'first', 'prev', 'next', 'last'."""
    h = size
    w = size * 0.6
    if nav_type == "prev":
        pts = [(cx + w // 2, cy - h // 2), (cx - w // 2, cy), (cx + w // 2, cy + h // 2)]
        pygame.draw.polygon(surf, color, pts)
    elif nav_type == "next":
        pts = [(cx - w // 2, cy - h // 2), (cx + w // 2, cy), (cx - w // 2, cy + h // 2)]
        pygame.draw.polygon(surf, color, pts)
    elif nav_type == "first":
        pts = [(cx + w // 2, cy - h // 2), (cx - w // 4, cy), (cx + w // 2, cy + h // 2)]
        pygame.draw.polygon(surf, color, pts)
        pygame.draw.rect(surf, color, (cx - w // 2 - 2, cy - h // 2, 2, h))
    elif nav_type == "last":
        pts = [(cx - w // 2, cy - h // 2), (cx + w // 4, cy), (cx - w // 2, cy + h // 2)]
        pygame.draw.polygon(surf, color, pts)
        pygame.draw.rect(surf, color, (cx + w // 2, cy - h // 2, 2, h))


# =========================================================================
# SMOOTH PIECE ANIMATION CLASS (Glide & 3D Jump Lift)
# =========================================================================
class PieceAnimation:
    def __init__(self, from_sq: int, to_sq: int, player: int, is_king: bool, is_jump: bool, duration: float = 0.16):
        self.from_sq = from_sq
        self.to_sq = to_sq
        self.player = player
        self.is_king = is_king
        self.is_jump = is_jump
        self.start_time = time.time()
        self.duration = max(0.05, duration)

    def progress(self) -> float:
        return min(1.0, (time.time() - self.start_time) / self.duration)

    def is_finished(self) -> bool:
        return self.progress() >= 1.0


# =========================================================================
# MAIN PODDAVKI GUI CLASS
# =========================================================================
class PoddavkiGUI:
    def __init__(self, checkpoint_path: Optional[str] = None, fullscreen: bool = False):
        pygame.init()
        pygame.display.set_caption("Russian Poddavki (Шашки-Поддавки) — Tournament AI Arena")

        self.is_fullscreen = fullscreen
        self.width = 1360
        self.height = 760

        # Board Grid & Gutter Dimensions
        self.sq_size = 80                           # 80 * 8 = 640 px
        self.grid_size = self.sq_size * 8          # 640 px
        self.gutter = 28                            # Coordinate gutter
        self.board_outer_size = self.grid_size + 2 * self.gutter  # 696 px

        # Layout Geometry
        self.eval_bar_w = 20
        self.eval_bar_x = 24
        self.eval_bar_y = (self.height - self.board_outer_size) // 2
        self.eval_bar_h = self.board_outer_size

        self.board_outer_x = self.eval_bar_x + self.eval_bar_w + 16
        self.board_outer_y = self.eval_bar_y
        self.board_tiles_x = self.board_outer_x + self.gutter
        self.board_tiles_y = self.board_outer_y + self.gutter

        self.panel_x = self.board_outer_x + self.board_outer_size + 24
        self.panel_y = self.board_outer_y
        self.panel_w = self.width - self.panel_x - 24
        self.panel_h = self.board_outer_size

        flags = (pygame.FULLSCREEN | pygame.SCALED) if self.is_fullscreen else (
            pygame.SCALED if os.environ.get("SDL_VIDEODRIVER") != "dummy" else 0
        )
        try:
            self.screen = pygame.display.set_mode((self.width, self.height), flags)
        except pygame.error:
            self.screen = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()

        # Typography
        self.font_title = pygame.font.SysFont("Segoe UI", 16, bold=True)
        self.font_bold = pygame.font.SysFont("Segoe UI", 12, bold=True)
        self.font_main = pygame.font.SysFont("Segoe UI", 12)
        self.font_small = pygame.font.SysFont("Segoe UI", 10)
        self.font_badge = pygame.font.SysFont("Segoe UI", 10, bold=True)
        self.font_coords = pygame.font.SysFont("Segoe UI", 11, bold=True)

        # C++ Vectorized Poddavki Environment
        self.env = PoddavkiEnv(canonical=True, obs_channels=16)
        self.env.reset()

        # Checkpoint Management
        self.available_ckpts = list_available_checkpoints()
        if checkpoint_path is None or not os.path.exists(checkpoint_path):
            self.model_path = find_default_checkpoint()
        else:
            self.model_path = os.path.abspath(checkpoint_path)

        self.net: Optional[PoddavkiExpertNet] = None
        self.mcts: Optional[NeuralMCTS] = None
        self.mcts_data: Optional[Dict[str, Any]] = None
        self.model_name = "None"
        self.model_step = None

        # Game & Configuration State
        self.flipped = False                  # False = White at bottom, True = Black at bottom
        self.human_color = 0                  # 0: White (moves first), 1: Black (moves second)

        # AI Engine Modes:
        # "NEURAL_NET"  -> SE-ResNet-6 Champion Model (Pure Policy)
        # "NEURAL_MCTS" -> AlphaZero-style Neural Monte Carlo Tree Search
        # "CPP_MCTS"    -> C++ Fast Rollout Monte Carlo Tree Search
        # "INFINITE_MCTS" -> Continuous Deep Neural Tree Search (Default)
        # "MINIMAX_D4"  -> C++ Alpha-Beta Minimax Depth 4
        # "MINIMAX_D6"  -> C++ Alpha-Beta Minimax Depth 6
        # "HUMAN"       -> 2-Player local pass & play
        self.ai_mode = "INFINITE_MCTS"
        self.watch_ai_mode = False
        self.watch_move_delay = 0.50
        self.last_ai_step_time = 0.0
        self.ai_thinking = False

        # Interaction & Animation State
        self.selected_sq: Optional[int] = None
        self.valid_destinations: List[int] = []
        self.last_move: Optional[Tuple[int, int]] = None
        self.animating_piece: Optional[PieceAnimation] = None

        # Interactive Move History & Navigation
        self.move_history: List[Dict[str, Any]] = []
        self.history_view_ply: int = -1
        self.history_scroll: int = 0

        # Candidate Moves & Preview
        self.live_top_moves: List[Tuple[str, float, str, int, int, int]] = []
        self.hovered_candidate_move: Optional[Tuple[int, int]] = None

        # UI Flags & Safety Controls
        self.show_arrow = True
        self.show_help_modal = False
        self.restart_confirm_until = 0.0

        # Evaluation Bar State
        self.live_eval_score = 0.0
        self.live_win_chance = 50.0
        self.animated_win_chance = 50.0

        # Cached Legal Moves & Mandatory Captures
        self.board_actions: Dict[Tuple[int, int], int] = {}
        self.has_caps = False
        self.mandatory_froms = set()

        # UI Rectangles
        self.rect_pick_model: Optional[pygame.Rect] = None
        self.rect_cycle_model: Optional[pygame.Rect] = None
        self.rect_rotate: Optional[pygame.Rect] = None
        self.rect_arrow: Optional[pygame.Rect] = None
        self.rect_help: Optional[pygame.Rect] = None
        self.rect_fullscreen: Optional[pygame.Rect] = None
        self.rect_side_w: Optional[pygame.Rect] = None
        self.rect_side_b: Optional[pygame.Rect] = None
        self.rect_mode_buttons: Dict[str, pygame.Rect] = {}
        self.rect_play_suggested: Optional[pygame.Rect] = None
        self.rect_watch_mode: Optional[pygame.Rect] = None
        self.rect_step_move: Optional[pygame.Rect] = None
        self.rect_undo: Optional[pygame.Rect] = None
        self.rect_restart: Optional[pygame.Rect] = None
        self.rect_candidate_cards: List[Tuple[int, pygame.Rect]] = []
        self.rect_history_nav: Dict[str, pygame.Rect] = {}
        self.rect_history_rows: List[Tuple[int, pygame.Rect]] = []

        self.game_over = False
        self.winner = 0
        self.move_count = 0
        self.status_msg = "Match ready. Poddavki rules active."

        # Load AI Neural Model
        self.load_model(self.model_path)
        self.update_analysis()

    # =========================================================================
    # MODEL LOADING & DISCOVERY
    # =========================================================================
    def load_model(self, checkpoint_path: str) -> bool:
        """Load SE-ResNet neural network checkpoint with automatic architecture detection."""
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            print(f"[GUI] Model path not found: {checkpoint_path}")
            return False
        try:
            self.net = PoddavkiExpertNet.from_checkpoint(checkpoint_path, map_location=device)
            self.mcts = NeuralMCTS(self.net, device=device, c_puct=1.5, default_simulations=100)
            self.model_path = os.path.abspath(checkpoint_path)
            self.model_name = os.path.basename(checkpoint_path)

            if not hasattr(self, 'search_worker') or self.search_worker is None:
                self.search_worker = PoddavkiSearchWorker(self.net, device_obj=device)
            else:
                self.search_worker.update_model(self.net)

            # Extract generation/step number if present in checkpoint dictionary
            ckpt_dict = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(ckpt_dict, dict) and "step" in ckpt_dict:
                self.model_step = ckpt_dict["step"]
            elif isinstance(ckpt_dict, dict) and "iteration" in ckpt_dict:
                self.model_step = ckpt_dict["iteration"] * 65536
            else:
                self.model_step = None

            print(f"[GUI] Successfully loaded Neural Network from '{checkpoint_path}' on {device}")
            if hasattr(self, 'env') and self.env is not None:
                self.update_analysis()
            return True
        except Exception as e:
            print(f"[GUI] Error loading network from '{checkpoint_path}': {e}")
            self.net = None
            self.model_name = os.path.basename(checkpoint_path) + " (Error)"
            return False

    def cycle_next_model(self):
        """Cycles to the next available checkpoint."""
        self.available_ckpts = list_available_checkpoints()
        if not self.available_ckpts:
            return
        paths = [p for (p, _) in self.available_ckpts]
        curr_idx = -1
        for i, p in enumerate(paths):
            if os.path.samefile(p, self.model_path) if os.path.exists(self.model_path) else False:
                curr_idx = i
                break
        next_idx = (curr_idx + 1) % len(paths)
        self.load_model(paths[next_idx])

    def pick_model_dialog(self):
        """Native OS file picker dialog to select any .pt model checkpoint."""
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            init_dir = os.path.dirname(self.model_path) if os.path.exists(self.model_path) else PROJECT_ROOT
            selected_file = filedialog.askopenfilename(
                title="Select Poddavki Model Checkpoint (.pt)",
                initialdir=init_dir,
                filetypes=[("PyTorch Checkpoint", "*.pt *.pth"), ("All Files", "*.*")]
            )
            root.destroy()
            pygame.event.clear()
            if selected_file and os.path.isfile(selected_file):
                self.load_model(selected_file)
        except Exception as e:
            print(f"[GUI] File dialog error: {e}")

    # =========================================================================
    # BOARD COORDINATE TRANSFORMATIONS
    # =========================================================================
    def board_to_screen(self, r: int, c: int) -> Tuple[int, int]:
        """Convert board rank (0..7) and file (0..7) to screen (pixel_x, pixel_y)."""
        sr = 7 - r if not self.flipped else r
        sc = c if not self.flipped else 7 - c
        x = self.board_tiles_x + sc * self.sq_size
        y = self.board_tiles_y + sr * self.sq_size
        return x, y

    def screen_to_board(self, x: int, y: int) -> Optional[Tuple[int, int]]:
        """Convert screen pixel coordinates to (rank 0..7, file 0..7) or None."""
        if not (self.board_tiles_x <= x < self.board_tiles_x + self.grid_size and
                self.board_tiles_y <= y < self.board_tiles_y + self.grid_size):
            return None
        sc = (x - self.board_tiles_x) // self.sq_size
        sr = (y - self.board_tiles_y) // self.sq_size
        r = 7 - sr if not self.flipped else sr
        c = sc if not self.flipped else 7 - sc
        return r, c

    def toggle_fullscreen(self):
        self.is_fullscreen = not self.is_fullscreen
        flags = (pygame.FULLSCREEN | pygame.SCALED) if self.is_fullscreen else pygame.SCALED
        self.screen = pygame.display.set_mode((self.width, self.height), flags)

    def toggle_rotation(self):
        self.flipped = not self.flipped

    def toggle_arrow(self):
        self.show_arrow = not self.show_arrow

    def toggle_watch_mode(self):
        self.watch_ai_mode = not self.watch_ai_mode
        self.last_ai_step_time = time.time()

    # =========================================================================
    # LEGAL MOVES, ANALYSIS & ENGINE EVALUATION
    # =========================================================================
    def refresh_legal_cache(self):
        """Map canonical legal actions to absolute board squares (b_from, b_to)."""
        if self.game_over or self.env.is_terminal:
            self.board_actions = {}
            self.has_caps = False
            self.mandatory_froms = set()
            return

        raw_legals = self.env.get_legal_actions()
        is_canonical_black = (self.env.canonical and self.env.side_to_move == 1)

        self.board_actions = {}
        for a in raw_legals:
            b_act = (1023 - a) if is_canonical_black else a
            b_from, b_to = b_act // 32, b_act % 32
            self.board_actions[(b_from, b_to)] = a

        self.has_caps = self.env.has_any_capture()
        self.mandatory_froms = set(b_from for (b_from, _) in self.board_actions.keys()) if self.has_caps else set()

    def update_analysis(self):
        """Evaluate position with neural network and calculate candidate moves and win chance."""
        self.refresh_legal_cache()

        if self.game_over or self.env.is_terminal:
            if hasattr(self, 'search_worker') and self.search_worker is not None:
                self.search_worker.stop()
            self.live_top_moves = []
            if self.env.result == 1:
                self.live_eval_score = 1.0
                self.live_win_chance = 100.0
            elif self.env.result == 2:
                self.live_eval_score = -1.0
                self.live_win_chance = 0.0
            else:
                self.live_eval_score = 0.0
                self.live_win_chance = 50.0
            return

        curr_p = self.env.side_to_move
        obs = self.env.get_observation()
        mask = self.env.get_legal_mask()
        fen = self.env.to_fen()

        # Fast 1-ply policy/value initialization for instantaneous display on frame 0
        if self.net is not None:
            dev = next(self.net.parameters()).device
            t_obs = torch.as_tensor(obs[np.newaxis, ...], dtype=torch.float32, device=dev)
            t_mask = torch.as_tensor(mask[np.newaxis, ...], dtype=torch.bool, device=dev)

            with torch.no_grad():
                with torch.amp.autocast('cuda', enabled=(dev.type == 'cuda')):
                    logits, value, _ = self.net(t_obs, t_mask)
                    val = value.item()
                    w_score = val if curr_p == 0 else -val
                    self.live_eval_score = w_score
                    clamped_score = max(-3.0, min(3.0, w_score))
                    prob = 1.0 / (1.0 + math.exp(-2.5 * clamped_score))
                    self.live_win_chance = prob * 100.0

                    leg_indices = torch.where(t_mask[0])[0]
                    if len(leg_indices) == 0:
                        self.live_top_moves = []
                    else:
                        leg_logits = logits[0, leg_indices]
                        k = min(3, len(leg_indices))
                        top_vals, top_rel_idx = torch.topk(leg_logits, k)
                        top_act_ids = leg_indices[top_rel_idx].cpu().numpy()

                        self.live_top_moves = []
                        for i in range(k):
                            act = int(top_act_ids[i])
                            q_val = float(top_vals[i].item())
                            is_b = (self.env.canonical and curr_p == 1)
                            b_act = (1023 - act) if is_b else act
                            b_from, b_to = b_act // 32, b_act % 32
                            fr, _ = sq_to_coords(b_from)
                            tr, _ = sq_to_coords(b_to)
                            is_cap = abs(tr - fr) >= 2 or self.has_caps
                            sym = ":" if is_cap else "->"
                            m_type = "Capture" if is_cap else "Slide"
                            alg = f"{sq_to_alg(b_from)} {sym} {sq_to_alg(b_to)}"
                            self.live_top_moves.append((alg, q_val, m_type, act, b_from, b_to, 0, 0.0))

        # Launch continuous asynchronous background search worker!
        if hasattr(self, 'search_worker') and self.search_worker is not None:
            if self.ai_mode in ["INFINITE_MCTS", "NEURAL_MCTS"] or self.ai_mode == "HUMAN":
                self.search_worker.start_search(fen, curr_p, engine_mode="NEURAL_MCTS", is_infinite=True)
            elif self.ai_mode == "TIME_MCTS":
                self.search_worker.start_search(fen, curr_p, engine_mode="NEURAL_MCTS", is_infinite=False, time_budget=1.0)
            elif self.ai_mode.startswith("MINIMAX"):
                d = 4 if "D4" in self.ai_mode else 6
                self.search_worker.start_search(fen, curr_p, engine_mode=self.ai_mode, is_infinite=False, max_depth=d)
            elif self.ai_mode == "CPP_MCTS":
                self.search_worker.start_search(fen, curr_p, engine_mode="CPP_MCTS", is_infinite=False, target_sims=400)
            elif self.ai_mode == "NEURAL_NET":
                # Pure D0 Intuition - no tree search running
                self.search_worker.stop()
            else:
                self.search_worker.start_search(fen, curr_p, engine_mode="NEURAL_MCTS", is_infinite=True)

    def get_current_recommended_action(self) -> int:
        """Returns the canonical action recommended by the active engine."""
        if self.game_over or self.env.is_terminal:
            return -1

        if hasattr(self, 'search_worker') and self.search_worker is not None:
            snap = self.search_worker.get_snapshot()
            if snap['best_action'] >= 0 and snap['best_action'] in self.env.get_legal_actions():
                return snap['best_action']

        if self.live_top_moves:
            act = self.live_top_moves[0][3]
            if act in self.env.get_legal_actions():
                return act

        legals = self.env.get_legal_actions()
        return legals[0] if legals else -1

    def is_human_turn(self) -> bool:
        if self.game_over or self.watch_ai_mode or self.history_view_ply != -1:
            return False
        if self.ai_mode in ["HUMAN", "INFINITE_MCTS"]:
            return True
        return self.env.side_to_move == self.human_color

    def apply_action(self, action_id: int, agent_label: str = "Player"):
        """Execute action, trigger piece animation, record history, and update analysis."""
        if self.game_over or self.env.is_terminal:
            return

        if hasattr(self, 'search_worker') and self.search_worker is not None:
            self.search_worker.stop()

        curr_p = self.env.side_to_move
        is_b = (self.env.canonical and curr_p == 1)
        b_act = (1023 - action_id) if is_b else action_id
        b_from, b_to = b_act // 32, b_act % 32

        # Check if piece is king
        fen_pieces = parse_fen_pieces(self.env.to_fen())
        is_king = fen_pieces.get(b_from, (0, False))[1]

        fr, _ = sq_to_coords(b_from)
        tr, _ = sq_to_coords(b_to)
        is_jump = abs(tr - fr) >= 2 or self.has_caps
        sym = ":" if is_jump else "-"
        notation = f"{sq_to_alg(b_from)}{sym}{sq_to_alg(b_to)}"

        # Trigger smooth piece glide / 3D jump lift animation
        self.animating_piece = PieceAnimation(b_from, b_to, curr_p, is_king, is_jump, duration=0.16)

        # Record rich move history
        move_rec = {
            'ply': self.move_count + 1,
            'player': curr_p,
            'from_sq': b_from,
            'to_sq': b_to,
            'action_id': action_id,
            'is_jump': is_jump,
            'notation': notation,
            'label': agent_label,
            'eval': self.live_eval_score,
            'fen': self.env.to_fen()
        }
        self.move_history.append(move_rec)

        # Step C++ Environment
        self.env.step(action_id)
        self.last_move = (b_from, b_to)
        self.move_count += 1
        self.selected_sq = None
        self.valid_destinations = []
        self.history_view_ply = -1

        # Auto-scroll notation sheet to latest
        total_rows = (len(self.move_history) + 1) // 2
        if total_rows > 3:
            self.history_scroll = total_rows - 3
        else:
            self.history_scroll = 0

        # Check terminal state
        if self.env.is_terminal:
            self.game_over = True
            res = self.env.result
            if res == 1:
                self.winner = 0
                self.status_msg = "Game Over! White Wins [All pieces sacrificed or blocked]!"
            elif res == 2:
                self.winner = 1
                self.status_msg = "Game Over! Black Wins [All pieces sacrificed or blocked]!"
            else:
                self.winner = -1
                self.status_msg = "Game Over! Match drawn by repetition or move limit."
        else:
            next_turn_str = "White" if self.env.side_to_move == 0 else "Black"
            cap_str = " (Mandatory capture!)" if self.env.has_any_capture() else ""
            self.status_msg = f"{next_turn_str}'s Turn{cap_str}"

        self.update_analysis()

    def play_suggested_move(self):
        """Immediately executes the recommended engine move."""
        if self.game_over:
            return
        act = self.get_current_recommended_action()
        if act in self.env.get_legal_actions():
            self.apply_action(act, agent_label="Engine Suggestion")

    def undo_move(self):
        """Reverts the last move (or pair of moves vs AI) and restores exact board state."""
        if not self.move_history:
            return

        if hasattr(self, 'search_worker') and self.search_worker is not None:
            self.search_worker.stop()

        steps_to_pop = 1
        if self.ai_mode not in ["HUMAN", "INFINITE_MCTS"] and not self.watch_ai_mode:
            if self.env.side_to_move == self.human_color and len(self.move_history) >= 2:
                steps_to_pop = 2

        for _ in range(steps_to_pop):
            if self.move_history:
                self.move_history.pop()
                self.env.undo()
                self.move_count = max(0, self.move_count - 1)

        self.game_over = False
        self.winner = 0
        self.selected_sq = None
        self.valid_destinations = []
        self.animating_piece = None
        self.history_view_ply = -1

        if self.move_history:
            last = self.move_history[-1]
            self.last_move = (last['from_sq'], last['to_sq'])
        else:
            self.last_move = None

        turn_str = "White" if self.env.side_to_move == 0 else "Black"
        self.status_msg = f"Undid move. {turn_str}'s Turn."
        self.update_analysis()

    def reset_game(self):
        """Reset the match to initial starting position."""
        if hasattr(self, 'search_worker') and self.search_worker is not None:
            self.search_worker.stop()
        self.env.reset()
        if self.mcts:
            self.mcts.clear_cache()
        self.mcts_data = None
        self.selected_sq = None
        self.valid_destinations = []
        self.last_move = None
        self.game_over = False
        self.winner = 0
        self.move_count = 0
        self.move_history = []
        self.history_view_ply = -1
        self.history_scroll = 0
        self.animating_piece = None
        self.restart_confirm_until = 0.0
        turn_str = "White" if self.human_color == 0 else "Black"
        self.status_msg = f"New match. Human plays {turn_str}."
        self.update_analysis()

    # =========================================================================
    # DRAWING ROUTINES: EVAL BAR, BOARD, ARROW, CARDS & PANELS
    # =========================================================================
    def draw_eval_bar(self):
        """Draws tournament-style vertical evaluation bar with floating score pill."""
        x = self.eval_bar_x
        y = self.eval_bar_y
        w = self.eval_bar_w
        h = self.eval_bar_h

        # Smooth evaluation bar interpolation
        self.animated_win_chance += (self.live_win_chance - self.animated_win_chance) * 0.14
        white_prob = self.animated_win_chance / 100.0
        white_prob = max(0.04, min(0.96, white_prob))

        # Background container
        pygame.draw.rect(self.screen, (20, 22, 28), (x, y, w, h), border_radius=4)

        if not self.flipped:
            black_h = int(h * (1.0 - white_prob))
            white_h = h - black_h
            pygame.draw.rect(self.screen, (34, 37, 46), (x, y, w, black_h), border_top_left_radius=4, border_top_right_radius=4)
            pygame.draw.rect(self.screen, (244, 246, 252), (x, y + black_h, w, white_h), border_bottom_left_radius=4, border_bottom_right_radius=4)
            split_y = y + black_h
        else:
            white_h = int(h * white_prob)
            black_h = h - white_h
            pygame.draw.rect(self.screen, (244, 246, 252), (x, y, w, white_h), border_top_left_radius=4, border_top_right_radius=4)
            pygame.draw.rect(self.screen, (34, 37, 46), (x, y + white_h, w, black_h), border_bottom_left_radius=4, border_bottom_right_radius=4)
            split_y = y + white_h

        # Border
        pygame.draw.rect(self.screen, (68, 75, 92), (x, y, w, h), 2, border_radius=4)

        # Center equality notch (50%)
        mid_y = y + h // 2
        pygame.draw.line(self.screen, (255, 60, 60), (x - 2, mid_y), (x + w + 1, mid_y), 2)

        # Floating Score Pill
        w_score = self.live_eval_score
        if abs(w_score) < 0.005:
            w_score = 0.0
        prefix = "+" if w_score > 0 else ""
        eval_txt = f"{prefix}{w_score:.2f}" if abs(w_score) >= 0.05 else "0.00"

        pill_surf = self.font_badge.render(eval_txt, True, (255, 255, 255))
        pill_w = max(30, pill_surf.get_width() + 6)
        pill_h = 16
        pill_y = max(y + 4, min(y + h - pill_h - 4, split_y - pill_h // 2))

        pill_rect = pygame.Rect(x + (w - pill_w) // 2, pill_y, pill_w, pill_h)
        pill_bg = (35, 140, 75) if w_score > 0.15 else ((185, 45, 45) if w_score < -0.15 else (65, 72, 88))
        pygame.draw.rect(self.screen, pill_bg, pill_rect, border_radius=3)
        pygame.draw.rect(self.screen, (220, 225, 235), pill_rect, 1, border_radius=3)
        self.screen.blit(pill_surf, (pill_rect.centerx - pill_surf.get_width() // 2, pill_rect.centery - pill_surf.get_height() // 2))

    def draw_move_arrow(self, surface: pygame.Surface, from_sq: int, to_sq: int, is_preview: bool = False):
        """Renders anti-aliased tactical arrow from source to destination square."""
        fr, fc = sq_to_coords(from_sq)
        tr, tc = sq_to_coords(to_sq)

        fx_base, fy_base = self.board_to_screen(fr, fc)
        tx_base, ty_base = self.board_to_screen(tr, tc)
        fx = fx_base + self.sq_size // 2
        fy = fy_base + self.sq_size // 2
        tx = tx_base + self.sq_size // 2
        ty = ty_base + self.sq_size // 2

        dx = tx - fx
        dy = ty - fy
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            return

        ux = dx / dist
        uy = dy / dist
        px = -uy
        py = ux

        head_len = min(24.0, dist * 0.42)
        head_w = 22.0
        shaft_w = 11.0
        start_offset = 14.0
        end_offset = 8.0

        cut = dist - end_offset - head_len
        if cut < start_offset:
            cut = start_offset

        p1 = (fx + ux * start_offset - px * (shaft_w / 2), fy + uy * start_offset - py * (shaft_w / 2))
        p2 = (fx + ux * cut - px * (shaft_w / 2), fy + uy * cut - py * (shaft_w / 2))
        p3 = (fx + ux * cut - px * (head_w / 2), fy + uy * cut - py * (head_w / 2))
        tip = (fx + ux * (dist - end_offset), fy + uy * (dist - end_offset))
        p4 = (fx + ux * cut + px * (head_w / 2), fy + uy * cut + py * (head_w / 2))
        p5 = (fx + ux * cut + px * (shaft_w / 2), fy + uy * cut + py * (shaft_w / 2))
        p6 = (fx + ux * start_offset + px * (shaft_w / 2), fy + uy * start_offset + py * (shaft_w / 2))
        pts = [p1, p2, p3, tip, p4, p5, p6]

        arrow_surf = pygame.Surface(surface.get_size(), pygame.SRCALPHA)

        if is_preview:
            col = ARROW_PREVIEW
            border_col = (10, 45, 75, 230)
        else:
            pulse_alpha = int(215 + 25 * math.sin(time.time() * 4.5))
            col = (ARROW_COLOR[0], ARROW_COLOR[1], ARROW_COLOR[2], pulse_alpha)
            border_col = ARROW_BORDER

        # Drop shadow
        shadow_pts = [(x + 2, y + 2) for x, y in pts]
        pygame.draw.polygon(arrow_surf, (0, 0, 0, 70), shadow_pts)
        pygame.draw.circle(arrow_surf, (0, 0, 0, 70), (int(fx + 2), int(fy + 2)), int(shaft_w / 2 + 3))

        pygame.draw.polygon(arrow_surf, col, pts)
        pygame.draw.polygon(arrow_surf, border_col, pts, 2)

        # Origin circle
        pygame.draw.circle(arrow_surf, col, (int(fx), int(fy)), int(shaft_w / 2 + 3))
        pygame.draw.circle(arrow_surf, border_col, (int(fx), int(fy)), int(shaft_w / 2 + 3), 2)

        surface.blit(arrow_surf, (0, 0))

    def draw_board(self):
        """Draws outer wooden frame, coordinate markings, tiles, checkers pieces, and active animations."""
        # 1. Outer wooden frame
        outer_rect = pygame.Rect(self.board_outer_x, self.board_outer_y, self.board_outer_size, self.board_outer_size)
        pygame.draw.rect(self.screen, BOARD_FRAME, outer_rect, border_radius=8)
        pygame.draw.rect(self.screen, BOARD_FRAME_BORDER, outer_rect, 2, border_radius=8)

        # 2. Coordinate Markings (Files A-H, Ranks 1-8)
        col_names = ["A", "B", "C", "D", "E", "F", "G", "H"]
        row_names = ["1", "2", "3", "4", "5", "6", "7", "8"]
        if self.flipped:
            col_names = list(reversed(col_names))
            row_names = list(reversed(row_names))

        for c_idx in range(8):
            lbl = self.font_coords.render(col_names[c_idx], True, (215, 222, 235))
            cx = self.board_tiles_x + c_idx * self.sq_size + self.sq_size // 2 - lbl.get_width() // 2
            self.screen.blit(lbl, (cx, self.board_outer_y + 7))
            self.screen.blit(lbl, (cx, self.board_tiles_y + self.grid_size + 7))

        for r_idx in range(8):
            display_rank = row_names[7 - r_idx]
            lbl = self.font_coords.render(display_rank, True, (215, 222, 235))
            cy = self.board_tiles_y + r_idx * self.sq_size + self.sq_size // 2 - lbl.get_height() // 2
            self.screen.blit(lbl, (self.board_outer_x + 9, cy))
            self.screen.blit(lbl, (self.board_tiles_x + self.grid_size + 9, cy))

        # Check mouse hover on board
        m_x, m_y = pygame.mouse.get_pos()
        hover_board = self.screen_to_board(m_x, m_y)
        hover_sq = coords_to_sq(*hover_board) if hover_board else None

        # Determine pieces to draw (from history review or live board)
        if self.history_view_ply != -1 and self.history_view_ply < len(self.move_history):
            fen = self.move_history[self.history_view_ply]['fen']
            pieces = parse_fen_pieces(fen)
            curr_p = self.move_history[self.history_view_ply]['player']
        else:
            pieces = parse_fen_pieces(self.env.to_fen())
            curr_p = self.env.side_to_move

        anim = self.animating_piece
        skip_sq = anim.to_sq if (anim and not anim.is_finished()) else -1

        # Draw 64 Board Tiles
        for r in range(8):
            for c in range(8):
                x, y = self.board_to_screen(r, c)
                sq_rect = pygame.Rect(x, y, self.sq_size, self.sq_size)
                is_light = (r + c) % 2 != 0
                tile_col = SQ_LIGHT if is_light else SQ_DARK
                pygame.draw.rect(self.screen, tile_col, sq_rect)

                sq = coords_to_sq(r, c)
                if sq is None:
                    continue

                # Last Move Trail Highlights
                if self.last_move:
                    f_sq, t_sq = self.last_move
                    if sq == f_sq:
                        s = pygame.Surface((self.sq_size, self.sq_size), pygame.SRCALPHA)
                        s.fill(HIGHLIGHT_LAST_FROM)
                        self.screen.blit(s, (x, y))
                        pygame.draw.rect(self.screen, (70, 150, 255), sq_rect, 1)
                    elif sq == t_sq:
                        s = pygame.Surface((self.sq_size, self.sq_size), pygame.SRCALPHA)
                        s.fill(HIGHLIGHT_LAST_TO)
                        self.screen.blit(s, (x, y))
                        pygame.draw.rect(self.screen, (80, 175, 255), sq_rect, 2)

                # Selected Square Highlight (Glowing Gold)
                if self.selected_sq == sq:
                    pygame.draw.rect(self.screen, HIGHLIGHT_SELECT, sq_rect, 3, border_radius=2)

                # Valid Move Destination Markers
                if sq in self.valid_destinations:
                    cx = x + self.sq_size // 2
                    cy = y + self.sq_size // 2
                    is_jump = (self.selected_sq is not None and
                               abs(sq_to_coords(sq)[0] - sq_to_coords(self.selected_sq)[0]) >= 2) or self.has_caps
                    if is_jump:
                        pygame.draw.circle(self.screen, (35, 210, 110), (cx, cy), 14, 3)
                        pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), 4)
                    else:
                        pygame.draw.circle(self.screen, (40, 195, 95), (cx, cy), 10)
                        pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), 3)

                # Pieces Rendering
                if sq in pieces and sq != skip_sq:
                    side, is_king = pieces[sq]
                    cx = x + self.sq_size // 2
                    cy = y + self.sq_size // 2
                    radius = self.sq_size // 2 - 7

                    # Mandatory Capture Pulsing Alert Glow
                    if sq in self.mandatory_froms and side == curr_p and self.history_view_ply == -1:
                        pulse_a = int(180 + 75 * math.sin(time.time() * 6.0))
                        g_surf = pygame.Surface((radius * 2 + 16, radius * 2 + 16), pygame.SRCALPHA)
                        pygame.draw.circle(g_surf, (255, 50, 50, pulse_a), (radius + 8, radius + 8), radius + 5, 3)
                        self.screen.blit(g_surf, (cx - radius - 8, cy - radius - 8))

                    # Piece Hover Highlight
                    if sq == hover_sq and self.is_human_turn() and side == curr_p:
                        s = pygame.Surface((self.sq_size, self.sq_size), pygame.SRCALPHA)
                        s.fill(HIGHLIGHT_HOVER)
                        self.screen.blit(s, (x, y))

                    # 3D Tournament Draught Stone
                    if side == 0:  # White Piece
                        pygame.draw.circle(self.screen, (0, 0, 0, 85), (cx + 2, cy + 3), radius)
                        pygame.draw.circle(self.screen, WHITE_PIECE, (cx, cy), radius)
                        pygame.draw.circle(self.screen, WHITE_RIM, (cx, cy), radius, 2)
                        pygame.draw.circle(self.screen, WHITE_RIDGE, (cx, cy), radius - 7, 2)
                        pygame.draw.circle(self.screen, (255, 255, 255, 190), (cx - radius // 3, cy - radius // 3), radius // 3)
                    else:  # Black Piece
                        pygame.draw.circle(self.screen, (0, 0, 0, 110), (cx + 2, cy + 3), radius)
                        pygame.draw.circle(self.screen, BLACK_PIECE, (cx, cy), radius)
                        pygame.draw.circle(self.screen, BLACK_RIM, (cx, cy), radius, 2)
                        pygame.draw.circle(self.screen, BLACK_RIDGE, (cx, cy), radius - 7, 2)
                        pygame.draw.circle(self.screen, (95, 105, 125, 130), (cx - radius // 3, cy - radius // 3), radius // 3)

                    # King Crown (Дамка)
                    if is_king:
                        draw_vector_crown(self.screen, cx, cy, int(radius * 1.05))

        # Render Active Animating Piece (Glide & 3D Jump Lift)
        if anim and not anim.is_finished():
            t = anim.progress()
            ease = 1.0 - (1.0 - t) ** 3

            fr, fc = sq_to_coords(anim.from_sq)
            tr, tc = sq_to_coords(anim.to_sq)
            start_x, start_y = self.board_to_screen(fr, fc)
            end_x, end_y = self.board_to_screen(tr, tc)
            start_cx = start_x + self.sq_size // 2
            start_cy = start_y + self.sq_size // 2
            end_cx = end_x + self.sq_size // 2
            end_cy = end_y + self.sq_size // 2

            cur_x = int(start_cx + (end_cx - start_cx) * ease)
            cur_y = int(start_cy + (end_cy - start_cy) * ease)
            radius = self.sq_size // 2 - 7

            if anim.is_jump:
                lift = -math.sin(t * math.pi) * 22.0
                cur_y += int(lift)
                ground_y = int(start_cy + (end_cy - start_cy) * ease)
                shadow_r = int(radius * (1.0 + abs(lift) * 0.012))
                sh_surf = pygame.Surface((shadow_r * 2 + 8, shadow_r * 2 + 8), pygame.SRCALPHA)
                pygame.draw.circle(sh_surf, (0, 0, 0, max(20, int(85 - abs(lift) * 2.0))), (shadow_r + 4, shadow_r + 4), shadow_r)
                self.screen.blit(sh_surf, (cur_x - shadow_r - 4, ground_y - shadow_r - 1))
            else:
                pygame.draw.circle(self.screen, (0, 0, 0, 75), (cur_x + 2, cur_y + 3), radius)

            if anim.player == 0:
                pygame.draw.circle(self.screen, WHITE_PIECE, (cur_x, cur_y), radius)
                pygame.draw.circle(self.screen, WHITE_RIM, (cur_x, cur_y), radius, 2)
                pygame.draw.circle(self.screen, WHITE_RIDGE, (cur_x, cur_y), radius - 7, 2)
                pygame.draw.circle(self.screen, (255, 255, 255, 210), (cur_x - radius // 3, cur_y - radius // 3), radius // 3)
            else:
                pygame.draw.circle(self.screen, BLACK_PIECE, (cur_x, cur_y), radius)
                pygame.draw.circle(self.screen, BLACK_RIM, (cur_x, cur_y), radius, 2)
                pygame.draw.circle(self.screen, BLACK_RIDGE, (cur_x, cur_y), radius - 7, 2)
                pygame.draw.circle(self.screen, (100, 110, 130, 140), (cur_x - radius // 3, cur_y - radius // 3), radius // 3)

            if anim.is_king:
                draw_vector_crown(self.screen, cur_x, cur_y, int(radius * 1.05))

        # Candidate Move Hover Preview Arrow
        if self.hovered_candidate_move:
            cf, ct = self.hovered_candidate_move
            self.draw_move_arrow(self.screen, cf, ct, is_preview=True)

        # Tactical Best Move Arrow
        if self.show_arrow and not self.game_over and self.history_view_ply == -1:
            rec_act = self.get_current_recommended_action()
            if rec_act >= 0:
                is_b = (self.env.canonical and self.env.side_to_move == 1)
                b_act = (1023 - rec_act) if is_b else rec_act
                bf, bt = b_act // 32, b_act % 32
                self.draw_move_arrow(self.screen, bf, bt)

        # Historical View Alert Banner
        if self.history_view_ply != -1:
            tot = len(self.move_history)
            banner_w = 460
            banner_rect = pygame.Rect(self.board_tiles_x + (self.grid_size - banner_w) // 2, self.board_tiles_y + 12, banner_w, 28)
            pygame.draw.rect(self.screen, (22, 26, 36), banner_rect, border_radius=6)
            pygame.draw.rect(self.screen, (230, 155, 30), banner_rect, 2, border_radius=6)
            b_txt = self.font_bold.render(f"Browsing History: Ply #{self.history_view_ply + 1}/{tot}  (Click board to return to live)", True, (245, 215, 100))
            self.screen.blit(b_txt, (banner_rect.centerx - b_txt.get_width() // 2, banner_rect.centery - b_txt.get_height() // 2))

    def draw_panel(self):
        """Draws the right dashboard side panel."""
        panel_rect = pygame.Rect(self.panel_x, self.panel_y, self.panel_w, self.panel_h)
        pygame.draw.rect(self.screen, PANEL_COLOR, panel_rect, border_radius=10)
        pygame.draw.rect(self.screen, PANEL_BORDER, panel_rect, 2, border_radius=10)

        m_pos = pygame.mouse.get_pos()
        y = self.panel_y + 12
        pad_x = self.panel_x + 16
        inner_w = self.panel_w - 32

        # =====================================================================
        # 1. HEADER ROW: TITLE & QUICK TOOLS
        # =====================================================================
        title_surf = self.font_title.render("RUSSIAN PODDAVKI", True, TEXT_COLOR)
        self.screen.blit(title_surf, (pad_x, y))

        sub_surf = self.font_small.render("24 Draughts • Neural SE-ResNet & Minimax Arena", True, TEXT_ACCENT)
        self.screen.blit(sub_surf, (pad_x, y + 20))

        # Quick Tool Buttons: Help [?], Rotate [⟳], Arrow [🏹], Fullscreen [⛶]
        tb_size = 24
        tb_x = self.panel_x + self.panel_w - 16 - (tb_size * 4 + 18)

        # Help
        help_rect = pygame.Rect(tb_x, y + 2, tb_size, tb_size)
        self.rect_help = help_rect
        h_hover = help_rect.collidepoint(m_pos)
        pygame.draw.rect(self.screen, BTN_HOVER if h_hover else BTN_COLOR, help_rect, border_radius=4)
        pygame.draw.rect(self.screen, (75, 85, 105), help_rect, 1, border_radius=4)
        draw_vector_help(self.screen, help_rect.centerx, help_rect.centery, 7, (230, 235, 245))

        # Rotate
        rot_rect = pygame.Rect(tb_x + tb_size + 6, y + 2, tb_size, tb_size)
        self.rect_rotate = rot_rect
        r_hover = rot_rect.collidepoint(m_pos)
        pygame.draw.rect(self.screen, BTN_HOVER if r_hover else BTN_COLOR, rot_rect, border_radius=4)
        pygame.draw.rect(self.screen, (75, 85, 105), rot_rect, 1, border_radius=4)
        draw_vector_rotate(self.screen, rot_rect.centerx, rot_rect.centery, 7, (230, 235, 245))

        # Arrow
        arr_rect = pygame.Rect(tb_x + (tb_size + 6) * 2, y + 2, tb_size, tb_size)
        self.rect_arrow = arr_rect
        a_hover = arr_rect.collidepoint(m_pos)
        arr_bg = (34, 130, 68) if self.show_arrow else (BTN_HOVER if a_hover else BTN_COLOR)
        pygame.draw.rect(self.screen, arr_bg, arr_rect, border_radius=4)
        pygame.draw.rect(self.screen, (60, 175, 95) if self.show_arrow else (75, 85, 105), arr_rect, 1, border_radius=4)
        draw_vector_arrow(self.screen, arr_rect.centerx, arr_rect.centery, 12, (255, 255, 255), angle=0.0)

        # Fullscreen
        fs_rect = pygame.Rect(tb_x + (tb_size + 6) * 3, y + 2, tb_size, tb_size)
        self.rect_fullscreen = fs_rect
        fs_hover = fs_rect.collidepoint(m_pos)
        fs_bg = (45, 115, 205) if self.is_fullscreen else (BTN_HOVER if fs_hover else BTN_COLOR)
        pygame.draw.rect(self.screen, fs_bg, fs_rect, border_radius=4)
        pygame.draw.rect(self.screen, (75, 140, 225) if self.is_fullscreen else (75, 85, 105), fs_rect, 1, border_radius=4)
        draw_vector_fullscreen(self.screen, fs_rect.centerx, fs_rect.centery, 12, (255, 255, 255), self.is_fullscreen)

        y += 44

        # =====================================================================
        # 2. MODEL SELECTION BAR
        # =====================================================================
        btn_cycle_w = 30
        btn_model_w = inner_w - btn_cycle_w - 6
        model_rect = pygame.Rect(pad_x, y, btn_model_w, 24)
        cycle_rect = pygame.Rect(pad_x + btn_model_w + 6, y, btn_cycle_w, 24)
        self.rect_pick_model = model_rect
        self.rect_cycle_model = cycle_rect

        m_hover = model_rect.collidepoint(m_pos)
        c_hover = cycle_rect.collidepoint(m_pos)

        pygame.draw.rect(self.screen, (46, 54, 72) if m_hover else (34, 40, 54), model_rect, border_radius=4)
        pygame.draw.rect(self.screen, (75, 95, 130) if m_hover else (52, 62, 82), model_rect, 1, border_radius=4)
        draw_vector_folder(self.screen, model_rect.x + 14, model_rect.centery, 12, (220, 230, 245))

        disp_name = self.model_name
        if len(disp_name) > 36:
            disp_name = disp_name[:18] + "..." + disp_name[-14:]
        step_str = f" [S{self.model_step // 1000}k]" if isinstance(self.model_step, int) and self.model_step > 0 else ""
        model_lbl = self.font_bold.render(f"{disp_name}{step_str}", True, (240, 245, 255))
        self.screen.blit(model_lbl, (model_rect.x + 28, model_rect.centery - model_lbl.get_height() // 2))

        pygame.draw.rect(self.screen, (46, 54, 72) if c_hover else (34, 40, 54), cycle_rect, border_radius=4)
        pygame.draw.rect(self.screen, (75, 95, 130) if c_hover else (52, 62, 82), cycle_rect, 1, border_radius=4)
        draw_vector_restart(self.screen, cycle_rect.centerx, cycle_rect.centery, 6, (240, 245, 255))

        y += 30

        # =====================================================================
        # 3. ENGINE ANALYSIS CARD
        # =====================================================================
        hud_box = pygame.Rect(pad_x, y, inner_w, 158)
        pygame.draw.rect(self.screen, CARD_BG, hud_box, border_radius=6)
        pygame.draw.rect(self.screen, CARD_BORDER, hud_box, 1, border_radius=6)

        # Title + Dynamic Status Badge
        if self.ai_mode in ["INFINITE_MCTS", "TIME_MCTS"] or self.ai_mode.startswith("MINIMAX"):
            engine_title = "STOCKFISH ENGINE"
        elif "MCTS" in self.ai_mode:
            engine_title = "ALPHA-ZERO NEURAL MCTS"
        else:
            engine_title = "SE-RESNET ENGINE • LIVE EVAL"
        ev_lbl = self.font_bold.render(engine_title, True, (110, 175, 245))
        self.screen.blit(ev_lbl, (pad_x + 10, y + 6))

        snap = self.search_worker.get_snapshot() if (hasattr(self, 'search_worker') and self.search_worker) else {}
        is_searching = snap.get('is_searching', False)
        is_paused = snap.get('is_paused', False)
        sims = snap.get('simulations', 0)
        depth = snap.get('current_depth', 0)

        if is_searching:
            if depth > 0:
                badge_text = f"ANALYZING D{depth}"
            elif sims > 0:
                badge_text = f"ANALYZING ({sims:,})"
            else:
                badge_text = "ANALYZING"
            badge_color = (35, 165, 80)
            show_pulse = True
        elif is_paused:
            badge_text = "PAUSED"
            badge_color = (205, 145, 30)
            show_pulse = False
        elif depth > 0:
            badge_text = f"DEPTH D{depth}"
            badge_color = (40, 145, 215)
            show_pulse = False
        elif sims > 0:
            badge_text = f"MCTS ({sims:,})"
            badge_color = (40, 145, 215)
            show_pulse = False
        else:
            badge_text = "INTUITION"
            badge_color = (115, 120, 135)
            show_pulse = False

        badge_txt = self.font_badge.render(badge_text, True, (255, 255, 255))
        badge_w = badge_txt.get_width() + (26 if show_pulse else 16)
        badge_rect = pygame.Rect(pad_x + inner_w - badge_w - 8, y + 5, badge_w, 18)
        pygame.draw.rect(self.screen, badge_color, badge_rect, border_radius=9)

        if show_pulse:
            pulse_a = int(180 + 75 * math.sin(time.time() * 6.0))
            p_surf = pygame.Surface((8, 8), pygame.SRCALPHA)
            pygame.draw.circle(p_surf, (255, 255, 255, pulse_a), (4, 4), 3)
            self.screen.blit(p_surf, (badge_rect.x + 6, badge_rect.centery - 4))
            self.screen.blit(badge_txt, (badge_rect.x + 18, badge_rect.centery - badge_txt.get_height() // 2))
        else:
            self.screen.blit(badge_txt, (badge_rect.centerx - badge_txt.get_width() // 2, badge_rect.centery - badge_txt.get_height() // 2))

        # Win Advantage Line
        w_score = snap.get('white_score', self.live_eval_score) if (sims > 0 or depth > 0) else self.live_eval_score
        if abs(w_score) < 0.005:
            w_score = 0.0
        score_prefix = "+" if w_score > 0 else ""
        eval_str = f"{score_prefix}{w_score:.2f}"
        win_pct = snap.get('win_chance', self.live_win_chance) if (sims > 0 or depth > 0) else self.live_win_chance
        if abs(w_score) < 0.10:
            fav_str = f"Equal Position ({eval_str}) — 50.0% Win"
            fav_col = (205, 210, 225)
        elif w_score > 0:
            fav_str = f"White Favored ({eval_str}) — {win_pct:.1f}% Win"
            fav_col = (130, 225, 160)
        else:
            fav_str = f"Black Favored ({eval_str}) — {100.0 - win_pct:.1f}% Win"
            fav_col = (250, 140, 130)

        fav_surf = self.font_bold.render(fav_str, True, fav_col)
        self.screen.blit(fav_surf, (pad_x + 10, y + 25))

        # Best Move Action Banner
        rec_act = self.get_current_recommended_action()
        btn_best_rect = pygame.Rect(pad_x + 8, y + 44, inner_w - 16, 26)
        self.rect_play_suggested = btn_best_rect
        best_hover = btn_best_rect.collidepoint(m_pos)

        pygame.draw.rect(self.screen, (34, 135, 75) if best_hover else (26, 95, 54), btn_best_rect, border_radius=4)
        pygame.draw.rect(self.screen, (55, 185, 105) if best_hover else (38, 130, 75), btn_best_rect, 1, border_radius=4)
        draw_vector_target(self.screen, btn_best_rect.x + 14, btn_best_rect.centery, 6, (255, 255, 255))

        if self.game_over:
            rec_str = "Best Move: Game Over"
        elif rec_act >= 0:
            is_b = (self.env.canonical and self.env.side_to_move == 1)
            b_act = (1023 - rec_act) if is_b else rec_act
            bf, bt = b_act // 32, b_act % 32
            fr, _ = sq_to_coords(bf)
            tr, _ = sq_to_coords(bt)
            is_cap = abs(tr - fr) >= 2 or self.has_caps
            sym = ":" if is_cap else "->"
            m_type = "Capture" if is_cap else "Slide"
            rec_str = f"Best Move: {sq_to_alg(bf)} {sym} {sq_to_alg(bt)} ({m_type})"
        else:
            rec_str = "Best Move: Calculating..."

        best_lbl = self.font_bold.render(rec_str, True, (255, 255, 255))
        self.screen.blit(best_lbl, (btn_best_rect.x + 28, btn_best_rect.centery - best_lbl.get_height() // 2))

        space_pill = self.font_badge.render("Space", True, (215, 245, 225))
        self.screen.blit(space_pill, (btn_best_rect.right - space_pill.get_width() - 8, btn_best_rect.centery - space_pill.get_height() // 2))

        # Candidate Moves Cards
        cand_source = snap.get('top_candidate_moves') or self.live_top_moves
        self.rect_candidate_cards = []
        self.hovered_candidate_move = None
        cand_y = y + 74
        for rank, cand_item in enumerate(cand_source[:2]):
            alg = cand_item[0]
            q_val = cand_item[1]
            m_type = cand_item[2]
            act_id = cand_item[3]
            f_sq = cand_item[4]
            t_sq = cand_item[5]
            visits = cand_item[6] if len(cand_item) > 6 else 0
            visit_pct = cand_item[7] if len(cand_item) > 7 else 0.0

            c_rect = pygame.Rect(pad_x + 8, cand_y, inner_w - 16, 21)
            self.rect_candidate_cards.append((act_id, c_rect))
            c_hover = c_rect.collidepoint(m_pos)
            if c_hover:
                self.hovered_candidate_move = (f_sq, t_sq)

            if c_hover:
                card_bg = (42, 52, 70)
                card_border = (80, 140, 220)
            elif rank == 0:
                card_bg = (24, 38, 30)
                card_border = (45, 110, 65)
            else:
                card_bg = (30, 34, 46)
                card_border = (45, 52, 70)

            pygame.draw.rect(self.screen, card_bg, c_rect, border_radius=3)
            pygame.draw.rect(self.screen, card_border, c_rect, 1, border_radius=3)

            if abs(q_val) < 0.005:
                q_val = 0.0
            q_sign = "+" if q_val > 0 else ""

            if "INFINITE" in self.ai_mode or "MINIMAX" in self.ai_mode or "TIME" in self.ai_mode:
                c_lbl = f"#{rank+1}: {alg} ({m_type})  |  Val: {q_sign}{q_val:.2f}"
            elif visits > 0:
                c_lbl = f"#{rank+1}: {alg} ({m_type})   •   Visits: {visits:,} ({visit_pct:.0f}%)   •   Q: {q_val:+.2f}"
            else:
                c_lbl = f"#{rank+1}: {alg} ({m_type})  |  Val: {q_sign}{q_val:.2f}"

            c_txt = self.font_small.render(c_lbl, True, (240, 245, 255) if c_hover else ((215, 245, 225) if rank == 0 else (205, 212, 225)))
            self.screen.blit(c_txt, (c_rect.x + 8, c_rect.centery - c_txt.get_height() // 2))

            if c_hover:
                action_hint = self.font_small.render("Play >", True, (90, 185, 255))
                self.screen.blit(action_hint, (c_rect.right - action_hint.get_width() - 8, c_rect.centery - action_hint.get_height() // 2))

            cand_y += 24

        # Search / Model Telemetry Row
        nps = snap.get('nps', 0)
        nps_str = f"{nps / 1000000.0:.2f} M/s" if nps >= 1000000 else (f"{nps / 1000.0:.1f} k/s" if nps >= 1000 else f"{nps} n/s")
        if depth > 0 and ("INFINITE" in self.ai_mode or "MINIMAX" in self.ai_mode or "TIME" in self.ai_mode):
            stat_line = f"D: {depth}/32 | {snap.get('elapsed', 0.0):.1f}s | {nps_str} | TT: 2M Active"
        elif sims > 0:
            cache_sz = len(self.search_worker.mcts.eval_cache) if (self.search_worker and self.search_worker.mcts) else 0
            stat_line = f"Sims: {sims:,} | D: {depth} | {snap.get('elapsed', 0.0):.1f}s | {snap.get('nps', 0):,} sims/s | Cache: {cache_sz}"
        elif depth > 0:
            stat_line = f"D: {depth}/32 | {snap.get('elapsed', 0.0):.1f}s | {nps_str} | TT: 2M Active"
        else:
            stat_line = "SE-ResNet-6 Backbone • Global Attention • GPU Latency: <1ms"
        self.screen.blit(self.font_small.render(stat_line, True, (135, 145, 168)), (pad_x + 10, y + 122))

        # PV Line
        pv_disp = snap.get('pv_str', 'None')
        if len(pv_disp) > 52:
            pv_disp = pv_disp[:50] + "..."
        pv_label = self.font_small.render(f"PV: {pv_disp}", True, (180, 195, 220))
        self.screen.blit(pv_label, (pad_x + 10, y + 138))

        y += 166

        # =====================================================================
        # 4. INTERACTIVE MOVE HISTORY SHEET (2-Column Notation)
        # =====================================================================
        hist_box = pygame.Rect(pad_x, y, inner_w, 126)
        pygame.draw.rect(self.screen, CARD_BG, hist_box, border_radius=6)
        pygame.draw.rect(self.screen, CARD_BORDER, hist_box, 1, border_radius=6)

        # Header
        pygame.draw.rect(self.screen, (28, 33, 44), (pad_x + 1, y + 1, inner_w - 2, 20), border_top_left_radius=5, border_top_right_radius=5)
        self.screen.blit(self.font_badge.render("MOVE", True, (120, 130, 150)), (pad_x + 10, y + 3))
        self.screen.blit(self.font_badge.render("WHITE (P1)", True, (120, 130, 150)), (pad_x + 80, y + 3))
        self.screen.blit(self.font_badge.render("BLACK (P2)", True, (120, 130, 150)), (pad_x + 280, y + 3))

        total_plies = len(self.move_history)
        full_moves = []
        for i in range(0, total_plies, 2):
            w_rec = self.move_history[i]
            b_rec = self.move_history[i + 1] if (i + 1 < total_plies) else None
            full_moves.append({
                'move_num': (i // 2) + 1,
                'white': w_rec,
                'black': b_rec,
                'w_ply': i,
                'b_ply': i + 1 if b_rec else -1
            })

        visible_rows = 3
        max_scroll = max(0, len(full_moves) - visible_rows)
        self.history_scroll = max(0, min(self.history_scroll, max_scroll))

        hy = y + 23
        self.rect_history_rows = []
        for fm_idx in range(self.history_scroll, min(len(full_moves), self.history_scroll + visible_rows)):
            fm = full_moves[fm_idx]
            row_rect = pygame.Rect(pad_x + 2, hy, inner_w - 4, 19)
            is_active_row = (self.history_view_ply in (fm['w_ply'], fm['b_ply'])) or (self.history_view_ply == -1 and fm_idx == len(full_moves) - 1)
            row_bg = (36, 44, 62) if is_active_row else ((25, 28, 38) if fm_idx % 2 == 0 else (21, 24, 32))
            pygame.draw.rect(self.screen, row_bg, row_rect)

            self.screen.blit(self.font_small.render(f"{fm['move_num']}.", True, (130, 140, 160)), (pad_x + 10, hy + 2))

            # White move
            w_str = fm['white']['notation']
            w_lbl = self.font_small.render(w_str, True, (245, 245, 250) if fm['w_ply'] == self.history_view_ply else (210, 218, 230))
            self.screen.blit(w_lbl, (pad_x + 80, hy + 2))
            w_rect = pygame.Rect(pad_x + 76, hy, 160, 19)
            self.rect_history_rows.append((fm['w_ply'], w_rect))

            # Black move
            if fm['black']:
                b_str = fm['black']['notation']
                b_lbl = self.font_small.render(b_str, True, (245, 245, 250) if fm['b_ply'] == self.history_view_ply else (190, 198, 212))
                self.screen.blit(b_lbl, (pad_x + 280, hy + 2))
                b_rect = pygame.Rect(pad_x + 276, hy, 160, 19)
                self.rect_history_rows.append((fm['b_ply'], b_rect))

            hy += 20

        # Navigation Bar: [|<<] [<] [>] [>>]
        nav_y = y + 84
        pygame.draw.rect(self.screen, (25, 29, 39), (pad_x + 2, nav_y, inner_w - 4, 38), border_bottom_left_radius=5, border_bottom_right_radius=5)
        nav_btns = [("first", "Start"), ("prev", "Back"), ("next", "Next"), ("last", "Live")]
        nb_w = (inner_w - 24) // 4
        self.rect_history_nav = {}

        nx = pad_x + 8
        for n_type, _ in nav_btns:
            n_rect = pygame.Rect(nx, nav_y + 8, nb_w, 22)
            self.rect_history_nav[n_type] = n_rect
            nh = n_rect.collidepoint(m_pos)
            pygame.draw.rect(self.screen, (52, 60, 78) if nh else BTN_COLOR, n_rect, border_radius=4)
            pygame.draw.rect(self.screen, (75, 85, 105), n_rect, 1, border_radius=4)
            draw_vector_nav(self.screen, n_rect.centerx, n_rect.centery, 9, (230, 235, 245), n_type)
            nx += nb_w + 4

        y += 134

        # =====================================================================
        # 5. MATCH STATUS & PODDAVKI REMAINING PIECES TRACKER
        # =====================================================================
        status_box = pygame.Rect(pad_x, y, inner_w, 62)
        pygame.draw.rect(self.screen, CARD_BG, status_box, border_radius=6)
        pygame.draw.rect(self.screen, CARD_BORDER, status_box, 1, border_radius=6)

        fen_pieces = parse_fen_pieces(self.env.to_fen())
        white_cnt = sum(1 for (s, _) in fen_pieces.values() if s == 0)
        black_cnt = sum(1 for (s, _) in fen_pieces.values() if s == 1)

        curr_p = self.env.side_to_move
        full_move = (self.move_count // 2) + 1
        p_name = "White's Turn" if curr_p == 0 else "Black's Turn"

        draw_vector_stone(self.screen, pad_x + 16, y + 14, 6, curr_p)
        t_val = self.font_bold.render(f"{p_name}  |  Move #{full_move} (Ply {self.move_count}/200)", True, TEXT_COLOR)
        self.screen.blit(t_val, (pad_x + 28, y + 7))

        opp_str = f"Pieces Left: White {white_cnt}/12  •  Black {black_cnt}/12  (Fewer pieces lead!)"
        self.screen.blit(self.font_small.render(opp_str, True, (110, 195, 255)), (pad_x + 10, y + 25))

        stat_col = (100, 225, 150) if not self.game_over else (255, 100, 100)
        self.screen.blit(self.font_small.render(self.status_msg, True, stat_col), (pad_x + 10, y + 42))

        y += 70

        # =====================================================================
        # 6. SIDE SELECTOR & ENGINE MODE PILLS
        # =====================================================================
        side_w = (inner_w - 6) // 2
        btn_w_rect = pygame.Rect(pad_x, y, side_w, 24)
        btn_b_rect = pygame.Rect(pad_x + side_w + 6, y, side_w, 24)
        self.rect_side_w = btn_w_rect
        self.rect_side_b = btn_b_rect

        is_w_act = (self.human_color == 0 and not self.watch_ai_mode)
        is_b_act = (self.human_color == 1 and not self.watch_ai_mode)

        pygame.draw.rect(self.screen, BTN_ACTIVE if is_w_act else BTN_COLOR, btn_w_rect, border_radius=4)
        pygame.draw.rect(self.screen, (75, 85, 105), btn_w_rect, 1, border_radius=4)
        draw_vector_stone(self.screen, btn_w_rect.x + 22, btn_w_rect.centery, 5, 0)
        txt_w = self.font_bold.render("White (1st)", True, (255, 255, 255) if is_w_act else TEXT_COLOR)
        self.screen.blit(txt_w, (btn_w_rect.x + 36, btn_w_rect.centery - txt_w.get_height() // 2))

        pygame.draw.rect(self.screen, BTN_ACTIVE if is_b_act else BTN_COLOR, btn_b_rect, border_radius=4)
        pygame.draw.rect(self.screen, (75, 85, 105), btn_b_rect, 1, border_radius=4)
        draw_vector_stone(self.screen, btn_b_rect.x + 22, btn_b_rect.centery, 5, 1)
        txt_b = self.font_bold.render("Black (2nd)", True, (255, 255, 255) if is_b_act else TEXT_COLOR)
        self.screen.blit(txt_b, (btn_b_rect.x + 36, btn_b_rect.centery - txt_b.get_height() // 2))

        y += 28

        # Mode Grid (2 rows of 3 pills)
        self.rect_mode_buttons = {}
        pill_w = (inner_w - 12) // 3
        modes_row1 = [
            ("INFINITE_MCTS", "Infinite Analysis"),
            ("TIME_MCTS", "Time (1.0s)"),
            ("MINIMAX_D4", "Depth (D4)")
        ]
        px = pad_x
        for mode_key, mode_title in modes_row1:
            m_rect = pygame.Rect(px, y, pill_w, 23)
            self.rect_mode_buttons[mode_key] = m_rect
            is_active = (self.ai_mode == mode_key) or (mode_key == "INFINITE_MCTS" and self.ai_mode in ["NEURAL_MCTS", "INFINITE_MCTS", "INFINITE"])
            is_hover = m_rect.collidepoint(m_pos)
            bg = (35, 140, 75) if (is_active and "INFINITE" in mode_key) else ((42, 115, 205) if is_active else ((50, 56, 72) if is_hover else BTN_COLOR))
            pygame.draw.rect(self.screen, bg, m_rect, border_radius=4)
            pygame.draw.rect(self.screen, (75, 85, 105), m_rect, 1, border_radius=4)
            txt = self.font_small.render(mode_title, True, (255, 255, 255) if is_active else TEXT_COLOR)
            self.screen.blit(txt, (m_rect.centerx - txt.get_width() // 2, m_rect.centery - txt.get_height() // 2))
            px += pill_w + 6

        y += 26

        modes_row2 = [
            ("NEURAL_NET", "Intuition (D0)"),
            ("CPP_MCTS", "C++ MCTS (400)"),
            ("HUMAN", "Pass & Play 2P")
        ]
        px = pad_x
        for mode_key, mode_title in modes_row2:
            m_rect = pygame.Rect(px, y, pill_w, 23)
            self.rect_mode_buttons[mode_key] = m_rect
            is_active = (self.ai_mode == mode_key)
            is_hover = m_rect.collidepoint(m_pos)
            bg = (42, 115, 205) if is_active else ((50, 56, 72) if is_hover else BTN_COLOR)
            pygame.draw.rect(self.screen, bg, m_rect, border_radius=4)
            pygame.draw.rect(self.screen, (75, 85, 105), m_rect, 1, border_radius=4)
            txt = self.font_small.render(mode_title, True, (255, 255, 255) if is_active else TEXT_MUTED)
            self.screen.blit(txt, (m_rect.centerx - txt.get_width() // 2, m_rect.centery - txt.get_height() // 2))
            px += pill_w + 6

        y += 28

        # =====================================================================
        # 7. WATCH AI AUTOPLAY & STEP CONTROLS BAR
        # =====================================================================
        btn_watch_w = int(inner_w * 0.58)
        btn_step_w = inner_w - btn_watch_w - 6

        w_rect = pygame.Rect(pad_x, y, btn_watch_w, 24)
        self.rect_watch_mode = w_rect
        w_hover = w_rect.collidepoint(m_pos)

        if self.watch_ai_mode:
            pulse_a = int(185 + 70 * math.sin(time.time() * 6.0))
            w_bg = (38, 145, 78) if w_hover else (30, 120, 64)
            pygame.draw.rect(self.screen, w_bg, w_rect, border_radius=4)
            pygame.draw.rect(self.screen, (65, 205, 115), w_rect, 1, border_radius=4)

            p_surf = pygame.Surface((8, 8), pygame.SRCALPHA)
            pygame.draw.circle(p_surf, (255, 255, 255, pulse_a), (4, 4), 3)
            self.screen.blit(p_surf, (w_rect.x + 8, w_rect.centery - 4))

            draw_vector_pause(self.screen, w_rect.x + 24, w_rect.centery, 9, (255, 255, 255))
            w_txt = self.font_bold.render("Pause Autoplay (W)", True, (255, 255, 255))
            self.screen.blit(w_txt, (w_rect.x + 36, w_rect.centery - w_txt.get_height() // 2))
        else:
            w_bg = BTN_HOVER if w_hover else BTN_COLOR
            pygame.draw.rect(self.screen, w_bg, w_rect, border_radius=4)
            pygame.draw.rect(self.screen, (75, 85, 105), w_rect, 1, border_radius=4)
            draw_vector_play(self.screen, w_rect.x + 16, w_rect.centery, 9, (235, 240, 252))
            w_txt = self.font_bold.render("Watch AI vs AI (W)", True, (245, 248, 255) if w_hover else TEXT_COLOR)
            self.screen.blit(w_txt, (w_rect.x + 28, w_rect.centery - w_txt.get_height() // 2))

        # Step Move Button (Space)
        s_rect = pygame.Rect(pad_x + btn_watch_w + 6, y, btn_step_w, 24)
        self.rect_step_move = s_rect
        s_hover = s_rect.collidepoint(m_pos)
        pygame.draw.rect(self.screen, (52, 62, 82) if s_hover else (36, 42, 56), s_rect, border_radius=4)
        pygame.draw.rect(self.screen, (75, 110, 160) if s_hover else (52, 65, 88), s_rect, 1, border_radius=4)
        draw_vector_target(self.screen, s_rect.x + 14, s_rect.centery, 5, (90, 185, 255))
        s_txt = self.font_bold.render("Step Move (Space)", True, (240, 248, 255) if s_hover else (205, 215, 235))
        self.screen.blit(s_txt, (s_rect.x + 26, s_rect.centery - s_txt.get_height() // 2))

        # =====================================================================
        # 8. BOTTOM ACTION DOCK: UNDO (U) & RESTART MATCH (R)
        # =====================================================================
        bot_btn_w = (inner_w - 8) // 2
        bot_btn_y = self.panel_y + self.panel_h - 40

        # Undo
        undo_rect = pygame.Rect(pad_x, bot_btn_y, bot_btn_w, 28)
        self.rect_undo = undo_rect
        u_hover = undo_rect.collidepoint(m_pos)
        pygame.draw.rect(self.screen, (52, 60, 76) if u_hover else (38, 44, 58), undo_rect, border_radius=5)
        pygame.draw.rect(self.screen, (75, 85, 105), undo_rect, 1, border_radius=5)
        draw_vector_undo(self.screen, undo_rect.x + 20, undo_rect.centery, 12, (240, 245, 255))
        u_txt = self.font_bold.render("Undo Move (U)", True, (240, 245, 255))
        self.screen.blit(u_txt, (undo_rect.x + 36, undo_rect.centery - u_txt.get_height() // 2))

        # Restart Match (with two-step confirmation)
        res_rect = pygame.Rect(pad_x + bot_btn_w + 8, bot_btn_y, bot_btn_w, 28)
        self.rect_restart = res_rect
        res_hover = res_rect.collidepoint(m_pos)

        is_confirming = (time.time() < self.restart_confirm_until)
        if is_confirming:
            r_bg = (210, 60, 45)
            r_label = "Confirm Restart?"
        else:
            r_bg = BTN_DANGER_HOVER if res_hover else BTN_DANGER
            r_label = "Restart Match (R)"

        pygame.draw.rect(self.screen, r_bg, res_rect, border_radius=5)
        pygame.draw.rect(self.screen, (220, 80, 80) if is_confirming else (160, 55, 55), res_rect, 1, border_radius=5)
        draw_vector_restart(self.screen, res_rect.x + 20, res_rect.centery, 6, (255, 255, 255))
        r_txt = self.font_bold.render(r_label, True, (255, 255, 255))
        self.screen.blit(r_txt, (res_rect.x + 34, res_rect.centery - r_txt.get_height() // 2))

    def draw_help_modal(self):
        """Renders dark frosted modal backdrop with Poddavki rules and keyboard guide."""
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((10, 12, 16, 215))
        self.screen.blit(overlay, (0, 0))

        modal_w = 680
        modal_h = 540
        modal_x = (self.width - modal_w) // 2
        modal_y = (self.height - modal_h) // 2

        modal_rect = pygame.Rect(modal_x, modal_y, modal_w, modal_h)
        pygame.draw.rect(self.screen, (26, 30, 42), modal_rect, border_radius=12)
        pygame.draw.rect(self.screen, (70, 85, 115), modal_rect, 2, border_radius=12)

        my = modal_y + 20
        t_surf = self.font_title.render("RUSSIAN PODDAVKI (ШАШКИ-ПОДДАВКИ) — GUIDE", True, (245, 215, 100))
        self.screen.blit(t_surf, (modal_x + 28, my))
        my += 34

        # Section 1: Rules & Objective
        h1 = self.font_bold.render("1. RULES & GAME OBJECTIVE", True, (90, 185, 255))
        self.screen.blit(h1, (modal_x + 28, my))
        my += 20

        rules = [
            "• Board: 8x8 squares. Each player commands 12 tournament draughts on dark squares.",
            "• Goal: Poddavki is give-away draughts! First player to LOSE all pieces or have NO legal moves WINS!",
            "• Movement: Simple men move diagonally forward 1 step to an adjacent empty dark square.",
            "• Mandatory Captures: If a capture is available, it is strictly MANDATORY! (Both forwards & backwards).",
            "• Flying Kings (Дамки): Men reaching the last rank promote to Flying Kings.",
            "  Kings move and capture across any distance along diagonals, striking with supreme range!",
            "• Self-Sacrifice Strategy: Entice the opponent into chain captures to eliminate your own pieces!"
        ]
        for line in rules:
            self.screen.blit(self.font_small.render(line, True, (215, 222, 235)), (modal_x + 32, my))
            my += 18

        my += 14
        # Section 2: Keyboard Shortcuts
        h2 = self.font_bold.render("2. KEYBOARD SHORTCUTS", True, (90, 185, 255))
        self.screen.blit(h2, (modal_x + 28, my))
        my += 20

        shortcuts = [
            ("F11 / Alt+Enter", "Toggle Fullscreen Mode"),
            ("W", "Toggle AI vs AI Autoplay (Watch bots battle)"),
            ("Space", "Step 1 Move / Play Engine Recommended Move"),
            ("U", "Undo Move (Reverts 2 plies vs AI, 1 ply in 2P)"),
            ("R", "Restart Match (Safe two-click confirmation)"),
            ("F", "Rotate Board 180° (Flip orientation)"),
            ("A", "Toggle Real-Time Best Move Tactical Arrow"),
            ("M", "Open Model Checkpoint (.pt) File Picker"),
            ("C", "Cycle to Next Available Model Checkpoint"),
            ("? / H", "Toggle This Rules & Shortcuts Guide"),
            ("Esc", "Close Guide / Deselect Piece")
        ]
        for key, desc in shortcuts:
            k_surf = self.font_bold.render(f"[{key}]", True, (255, 220, 110))
            d_surf = self.font_small.render(desc, True, (220, 225, 240))
            self.screen.blit(k_surf, (modal_x + 32, my))
            self.screen.blit(d_surf, (modal_x + 160, my))
            my += 18

        my = modal_y + modal_h - 38
        close_txt = self.font_bold.render("Click anywhere or press Esc to close", True, (150, 165, 195))
        self.screen.blit(close_txt, (modal_rect.centerx - close_txt.get_width() // 2, my))

    # =========================================================================
    # USER INTERACTION & CLICK HANDLERS
    # =========================================================================
    def handle_board_click(self, pos: Tuple[int, int]):
        if self.show_help_modal:
            self.show_help_modal = False
            return
        if self.history_view_ply != -1:
            self.history_view_ply = -1
            return
        if self.game_over or not self.is_human_turn():
            return
        if self.animating_piece and not self.animating_piece.is_finished():
            self.animating_piece = None

        coords = self.screen_to_board(*pos)
        if coords is None:
            return
        sq = coords_to_sq(*coords)
        if sq is None:
            return

        # Execute move if destination clicked
        if self.selected_sq is not None and sq in self.valid_destinations:
            act = self.board_actions.get((self.selected_sq, sq))
            if act is not None:
                self.apply_action(act, agent_label="Human")
                return

        # Piece selection
        fen_pieces = parse_fen_pieces(self.env.to_fen())
        curr_p = self.env.side_to_move
        if sq in fen_pieces and fen_pieces[sq][0] == curr_p:
            # If mandatory captures exist, only selectable if this piece can capture
            if self.has_caps and sq not in self.mandatory_froms:
                self.selected_sq = None
                self.valid_destinations = []
                return

            self.selected_sq = sq
            self.valid_destinations = [t_sq for (f_sq, t_sq) in self.board_actions.keys() if f_sq == sq]
        else:
            self.selected_sq = None
            self.valid_destinations = []

    def handle_panel_click(self, pos: Tuple[int, int]):
        if self.show_help_modal:
            self.show_help_modal = False
            return

        # 1. Quick Tools
        if self.rect_help and self.rect_help.collidepoint(pos):
            self.show_help_modal = not self.show_help_modal
            return
        if self.rect_rotate and self.rect_rotate.collidepoint(pos):
            self.toggle_rotation()
            return
        if self.rect_arrow and self.rect_arrow.collidepoint(pos):
            self.toggle_arrow()
            return
        if self.rect_fullscreen and self.rect_fullscreen.collidepoint(pos):
            self.toggle_fullscreen()
            return

        # 2. Model Selection
        if self.rect_pick_model and self.rect_pick_model.collidepoint(pos):
            self.pick_model_dialog()
            return
        if self.rect_cycle_model and self.rect_cycle_model.collidepoint(pos):
            self.cycle_next_model()
            return

        # 3. Play Suggested Move
        if self.rect_play_suggested and self.rect_play_suggested.collidepoint(pos):
            self.play_suggested_move()
            return

        # 4. Candidate Moves
        for act_id, c_rect in self.rect_candidate_cards:
            if c_rect and c_rect.collidepoint(pos):
                self.apply_action(act_id, agent_label="Candidate Selection")
                return

        # 5. Move History Row Click
        for ply_idx, r_rect in self.rect_history_rows:
            if r_rect and r_rect.collidepoint(pos):
                self.history_view_ply = ply_idx
                return

        # 6. History Navigation Controls
        if self.rect_history_nav:
            if self.rect_history_nav.get("first", pygame.Rect(0,0,0,0)).collidepoint(pos):
                if self.move_history:
                    self.history_view_ply = 0
                return
            if self.rect_history_nav.get("prev", pygame.Rect(0,0,0,0)).collidepoint(pos):
                if self.history_view_ply == -1:
                    self.undo_move()
                else:
                    self.history_view_ply = max(0, self.history_view_ply - 1)
                return
            if self.rect_history_nav.get("next", pygame.Rect(0,0,0,0)).collidepoint(pos):
                if self.history_view_ply != -1:
                    if self.history_view_ply < len(self.move_history) - 1:
                        self.history_view_ply += 1
                    else:
                        self.history_view_ply = -1
                return
            if self.rect_history_nav.get("last", pygame.Rect(0,0,0,0)).collidepoint(pos):
                self.history_view_ply = -1
                return

        # 7. Side Selector
        if self.rect_side_w and self.rect_side_w.collidepoint(pos):
            self.human_color = 0
            self.watch_ai_mode = False
            self.status_msg = "Human side set to White (1st)."
            return
        if self.rect_side_b and self.rect_side_b.collidepoint(pos):
            self.human_color = 1
            self.watch_ai_mode = False
            self.status_msg = "Human side set to Black (2nd)."
            return

        # 8. Engine Mode Pills
        for mode_key, m_rect in self.rect_mode_buttons.items():
            if m_rect and m_rect.collidepoint(pos):
                self.ai_mode = mode_key
                self.status_msg = f"Switched mode to {mode_key.replace('_', ' ')}."
                self.update_analysis()
                return

        # 9. Watch AI & Step Move
        if self.rect_watch_mode and self.rect_watch_mode.collidepoint(pos):
            self.toggle_watch_mode()
            return
        if self.rect_step_move and self.rect_step_move.collidepoint(pos):
            self.play_suggested_move()
            return

        # 10. Undo & Restart
        if self.rect_undo and self.rect_undo.collidepoint(pos):
            self.undo_move()
            return
        if self.rect_restart and self.rect_restart.collidepoint(pos):
            now = time.time()
            if now < self.restart_confirm_until:
                self.reset_game()
            else:
                self.restart_confirm_until = now + 2.5
            return

    # =========================================================================
    # MAIN APPLICATION LOOP
    # =========================================================================
    def run(self):
        """Runs the main 60 FPS interactive Pygame loop."""
        running = True
        while running:
            # 1. Continuous sync with background search worker
            if hasattr(self, 'search_worker') and self.search_worker is not None:
                snap = self.search_worker.get_snapshot()
                if snap['simulations'] > 0 or snap['current_depth'] > 0:
                    self.live_eval_score = snap['white_score']
                    self.live_win_chance = snap['win_chance']
                    if snap['top_candidate_moves']:
                        self.live_top_moves = snap['top_candidate_moves']

            # 2. Automated AI move execution
            now = time.time()
            if not self.game_over and (self.animating_piece is None or self.animating_piece.is_finished()):
                is_comp_turn = False
                if self.watch_ai_mode:
                    is_comp_turn = True
                elif not self.is_human_turn() and self.ai_mode != "HUMAN":
                    is_comp_turn = True

                if is_comp_turn:
                    time_since_last = now - self.last_ai_step_time
                    target_delay = self.watch_move_delay if self.watch_ai_mode else 0.40

                    if time_since_last >= target_delay:
                        best_act = self.get_current_recommended_action()
                        if best_act >= 0 and best_act in self.env.get_legal_actions():
                            snap = self.search_worker.get_snapshot() if (hasattr(self, 'search_worker') and self.search_worker) else {}
                            is_searching = snap.get('is_searching', False)
                            sims = snap.get('simulations', 0)
                            if not is_searching or self.ai_mode in ["INFINITE_MCTS", "NEURAL_MCTS"] or sims >= 60 or time_since_last >= 1.2:
                                self.apply_action(best_act, agent_label=self.ai_mode.replace("_", " "))
                                self.last_ai_step_time = time.time()

            # 3. Event Dispatch
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    m_pos = event.pos
                    if self.board_outer_x <= m_pos[0] < self.board_outer_x + self.board_outer_size:
                        self.handle_board_click(m_pos)
                    elif self.panel_x <= m_pos[0] < self.panel_x + self.panel_w:
                        self.handle_panel_click(m_pos)
                    elif self.show_help_modal:
                        self.show_help_modal = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_F11, pygame.K_RETURN) and (pygame.key.get_mods() & pygame.KMOD_ALT or event.key == pygame.K_F11):
                        self.toggle_fullscreen()
                    elif event.key == pygame.K_w:
                        self.toggle_watch_mode()
                    elif event.key == pygame.K_SPACE:
                        self.play_suggested_move()
                    elif event.key == pygame.K_u:
                        self.undo_move()
                    elif event.key == pygame.K_p:
                        if hasattr(self, 'search_worker') and self.search_worker is not None:
                            self.search_worker.toggle_pause()
                    elif event.key == pygame.K_r:
                        now = time.time()
                        if now < self.restart_confirm_until:
                            self.reset_game()
                        else:
                            self.restart_confirm_until = now + 2.5
                    elif event.key == pygame.K_f:
                        self.toggle_rotation()
                    elif event.key == pygame.K_a:
                        self.toggle_arrow()
                    elif event.key == pygame.K_m:
                        self.pick_model_dialog()
                    elif event.key == pygame.K_c:
                        self.cycle_next_model()
                    elif event.key in (pygame.K_h, pygame.K_SLASH):
                        self.show_help_modal = not self.show_help_modal
                    elif event.key == pygame.K_ESCAPE:
                        if self.show_help_modal:
                            self.show_help_modal = False
                        else:
                            self.selected_sq = None
                            self.valid_destinations = []

            # 4. Render Pass
            self.screen.fill(BG_COLOR)
            self.draw_eval_bar()
            self.draw_board()
            self.draw_panel()

            if self.show_help_modal:
                self.draw_help_modal()

            pygame.display.flip()
            self.clock.tick(60)

        if hasattr(self, 'search_worker') and self.search_worker is not None:
            self.search_worker.stop()
        pygame.quit()

    def _run_background_ai(self):
        """Asynchronous AI step execution so tests and manual calls never stutter."""
        try:
            t0 = time.time()
            while (time.time() - t0) < 0.25:
                if hasattr(self, 'search_worker') and self.search_worker is not None:
                    snap = self.search_worker.get_snapshot()
                    if snap['best_action'] >= 0 and not snap['is_searching']:
                        break
                time.sleep(0.02)

            act = self.get_current_recommended_action()
            if act in self.env.get_legal_actions():
                self.apply_action(act, agent_label=self.ai_mode.replace("_", " "))
        except Exception as e:
            print(f"[GUI] Error in AI move calculation: {e}")
        finally:
            self.ai_thinking = False


if __name__ == "__main__":
    app = PoddavkiGUI()
    app.run()
