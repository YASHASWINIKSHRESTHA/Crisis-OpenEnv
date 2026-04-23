"""
CrisisOS — HuggingFace Space / Kaggle entrypoint
Alias for demo_ui.py so HF Spaces picks up app.py automatically.

Launch:
    python app.py
"""

# ── ensure demo_ui can be found ───────────────────────────────────────────────
import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# ── import and run ────────────────────────────────────────────────────────────
from demo_ui import build_app

if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        quiet=False,
    )
