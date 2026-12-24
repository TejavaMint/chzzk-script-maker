"""Root CLI entrypoint for CHZZK Script Maker live monitor."""

import os
import sys

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")

# Avoid shadowing the `chzzk_script_maker` package with this root script.
sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != ROOT_DIR]
if SRC_DIR in sys.path:
    sys.path.remove(SRC_DIR)
sys.path.insert(0, SRC_DIR)

from chzzk_script_maker.monitor import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
