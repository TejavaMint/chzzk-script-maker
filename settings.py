"""Root CLI entrypoint for CHZZK Script Maker settings."""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")

sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != ROOT_DIR]
if SRC_DIR in sys.path:
    sys.path.remove(SRC_DIR)
sys.path.insert(0, SRC_DIR)

from chzzk_script_maker.settings_cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
