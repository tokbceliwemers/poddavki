#!/usr/bin/env python3
"""
Launcher for Poddavki Pygame Graphical Interface
Usage:
    python play_gui.py                              # Auto-loads Hall of Fame Best or Latest
    python play_gui.py models/poddavki_expert_latest.pt
    python play_gui.py models/hall_of_fame/ancestor_gen_000.pt
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "gui"))
from app import PoddavkiGUI

if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    print("[Launcher] Starting Poddavki GUI...")
    gui = PoddavkiGUI(checkpoint_path=ckpt)
    gui.run()
