#!/usr/bin/env python3
"""
Poddavki GUI Main Entry Point
Usage:
    python main.py
    python main.py ../models/poddavki_hall_of_fame_best.pt
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import PoddavkiGUI

if __name__ == "__main__":
    checkpoint = sys.argv[1] if len(sys.argv) > 1 else None
    app = PoddavkiGUI(checkpoint_path=checkpoint)
    app.run()
