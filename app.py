\"\"\"
CrisisOS — HuggingFace Space / Production Entrypoint
This file allows HF Spaces to auto-detect the Gradio app.
\"\"\"

import os
import sys

# Ensure local imports work correctly
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from demo_ui import build_app

if __name__ == "__main__":
    # Launch with settings appropriate for cloud hosting
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
