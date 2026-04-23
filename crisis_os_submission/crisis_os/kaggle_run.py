"""
CrisisOS — Kaggle Execution Script
Run this cell-by-cell in a Kaggle notebook (CPU runtime)

Copy this entire file into a Kaggle notebook and run all cells.
"""

# ════════════════════════════════════════════════════
# CELL 1 — Setup & Installation
# ════════════════════════════════════════════════════

import subprocess, sys

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

# Only install what's not already available
try:
    import gradio
except ImportError:
    install("gradio")

try:
    import matplotlib
except ImportError:
    install("matplotlib")

print("✅ Dependencies ready")


# ════════════════════════════════════════════════════
# CELL 2 — Verify Project Files
# ════════════════════════════════════════════════════

import os

PROJECT_DIR = "/kaggle/working/crisis_os"
required_files = [
    "models.py",
    "server/__init__.py",
    "server/environment.py",
    "train_grpo.py",
    "demo_ui.py",
]

print(f"Checking project at: {PROJECT_DIR}")
all_ok = True
for f in required_files:
    path = os.path.join(PROJECT_DIR, f)
    exists = os.path.exists(path)
    status = "✅" if exists else "❌"
    print(f"  {status} {f}")
    if not exists:
        all_ok = False

if all_ok:
    print("\n✅ All files present — ready to train!")
else:
    print("\n❌ Some files missing. Upload the crisis_os/ folder to /kaggle/working/")


# ════════════════════════════════════════════════════
# CELL 3 — Run Training
# ════════════════════════════════════════════════════

import subprocess
result = subprocess.run(
    [sys.executable, os.path.join(PROJECT_DIR, "train_grpo.py")],
    capture_output=True, text=True
)
print(result.stdout)
if result.returncode != 0:
    print("STDERR:", result.stderr)


# ════════════════════════════════════════════════════
# CELL 4 — Verify Outputs
# ════════════════════════════════════════════════════

import json

output_dir = "/kaggle/working"
results_path = os.path.join(output_dir, "results.json")

print("Output directory contents:")
for f in os.listdir(output_dir):
    size = os.path.getsize(os.path.join(output_dir, f))
    print(f"  {f:40s} {size:>8,} bytes")

if os.path.exists(results_path):
    with open(results_path) as f:
        data = json.load(f)
    summary = data.get("summary", {})
    print(f"\n📊 Training Results:")
    print(f"  Episodes:          {summary.get('total_episodes')}")
    print(f"  Avg reward first 10: {summary.get('avg_reward_first_10'):.4f}")
    print(f"  Avg reward last 10:  {summary.get('avg_reward_last_10'):.4f}")
    print(f"  Improvement:         +{summary.get('improvement'):.4f}")
    print(f"  Max reward:          {summary.get('max_reward'):.4f}")
    print(f"  Final completion:    {summary.get('final_completion_pct')}%")


# ════════════════════════════════════════════════════
# CELL 5 — Quick Reward Plot (inline Kaggle)
# ════════════════════════════════════════════════════

import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams['figure.facecolor'] = '#050D1A'
matplotlib.rcParams['axes.facecolor']   = '#0B1E3A'
matplotlib.rcParams['text.color']       = '#8BA8CC'
matplotlib.rcParams['axes.labelcolor']  = '#8BA8CC'
matplotlib.rcParams['xtick.color']      = '#8BA8CC'
matplotlib.rcParams['ytick.color']      = '#8BA8CC'
matplotlib.rcParams['axes.edgecolor']   = '#1A3558'
matplotlib.rcParams['grid.color']       = '#1A3558'

with open(results_path) as f:
    data = json.load(f)

rewards     = data["reward_curve"]
completions = data["completion_curve"]
episodes    = list(range(1, len(rewards)+1))
stages      = data.get("curriculum_stages", [])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("CrisisOS — GRPO Training Results", color='white', fontsize=14, fontweight='bold', y=1.01)

# Reward curve
ax = axes[0]
window = max(1, len(rewards)//12)
smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
x_sm = np.linspace(1, len(episodes), len(smoothed))

ax.fill_between(episodes, rewards, alpha=0.15, color='#3BA4FF')
ax.plot(episodes, rewards, color='#3BA4FF', alpha=0.4, linewidth=1)
ax.plot(x_sm, smoothed, color='#00D4FF', linewidth=2.5, label='Smoothed reward')

stage_colors = ['#3BA4FF', '#FFB830', '#FF6B6B']
for i, stage in enumerate(stages):
    ax.axvspan(stage['start_ep'], stage['end_ep'], alpha=0.08, color=stage_colors[i%3],
               label=f"{stage['label']} (diff {stage['difficulty']})")
    ax.axvline(x=stage['start_ep'], color=stage_colors[i%3], alpha=0.4, linestyle='--', linewidth=1)

ax.set_title("📈 Reward Curve + Curriculum Stages", color='white', fontsize=11, pad=8)
ax.set_xlabel("Episode"); ax.set_ylabel("Avg Step Reward")
ax.legend(fontsize=8, facecolor='#0B1E3A', edgecolor='#1A3558', labelcolor='#8BA8CC')
ax.grid(axis='y', alpha=0.5)

# Completion curve
ax2 = axes[1]
window2 = max(1, len(completions)//12)
sm_comp = np.convolve(completions, np.ones(window2)/window2, mode='valid')
x_c = np.linspace(1, len(episodes), len(sm_comp))
ax2.fill_between(episodes, completions, alpha=0.15, color='#00E5A0')
ax2.plot(episodes, completions, color='#00E5A0', alpha=0.4, linewidth=1)
ax2.plot(x_c, sm_comp, color='#00E5A0', linewidth=2.5)
ax2.set_title("✅ Crisis Completion Rate (%)", color='white', fontsize=11, pad=8)
ax2.set_xlabel("Episode"); ax2.set_ylabel("% Crises Resolved")
ax2.grid(axis='y', alpha=0.5)

plt.tight_layout()
plt.savefig("/kaggle/working/training_curves.png", dpi=150, bbox_inches='tight',
            facecolor='#050D1A')
plt.show()
print("✅ Chart saved to /kaggle/working/training_curves.png")


# ════════════════════════════════════════════════════
# CELL 6 — Launch Gradio UI (with public share link)
# ════════════════════════════════════════════════════

# NOTE: Run this in a separate cell — it blocks until you stop it
# The share=True creates a temporary public URL

import sys
sys.path.insert(0, PROJECT_DIR)

# Patch OUTPUT_DIR for Kaggle
import crisis_os.demo_ui as ui_module  # noqa (this will error — use subprocess)

# Better: launch as subprocess
print("Launching CrisisOS UI...")
print("Access via the URL printed below (share link valid for 72h)")

subprocess.Popen([
    sys.executable, os.path.join(PROJECT_DIR, "demo_ui.py")
])

import time
time.sleep(5)
print("✅ UI should be starting — check the terminal output for the URL")


# ════════════════════════════════════════════════════
# CELL 7 — Create Submission Zip
# ════════════════════════════════════════════════════

import zipfile, os

zip_path = "/kaggle/working/crisis_os_submission.zip"
project_root = "/kaggle/working/crisis_os"

with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for dirpath, dirnames, filenames in os.walk(project_root):
        # Skip __pycache__
        dirnames[:] = [d for d in dirnames if d != '__pycache__']
        for filename in filenames:
            if filename.endswith('.pyc'):
                continue
            filepath = os.path.join(dirpath, filename)
            arcname = os.path.relpath(filepath, os.path.dirname(project_root))
            zf.write(filepath, arcname)

# Also include results and chart
for extra in ["results.json", "training_curves.png"]:
    src = os.path.join("/kaggle/working", extra)
    if os.path.exists(src):
        zf_path = zip_path
        with zipfile.ZipFile(zf_path, 'a', zipfile.ZIP_DEFLATED) as zf:
            zf.write(src, extra)

size_mb = os.path.getsize(zip_path) / 1024 / 1024
print(f"✅ Submission zip created: {zip_path} ({size_mb:.2f} MB)")
print()
print("Download from Kaggle:")
print("  Notebooks → Output → crisis_os_submission.zip → Download")
print()
print("Files in zip:")
with zipfile.ZipFile(zip_path) as zf:
    for name in sorted(zf.namelist()):
        print(f"  {name}")
