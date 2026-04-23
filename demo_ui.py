# CrisisOS - Premium Gradio Dashboard
# 2026-style: Glassmorphism . Dark Blue . Electric Accents
#
# Launch:
#     python demo_ui.py
#     # then open http://127.0.0.1:7860


import os
import sys
import json
import random
import time
import io

import gradio as gr

# -- Path setup ----------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

try:
    from environment import CrisisOSEnvironment
except ImportError:
    try:
        from server.environment import CrisisOSEnvironment
    except ImportError:
        from crisis_os.server.environment import CrisisOSEnvironment
from models import make_action, CHANNELS

# -- Output directory ----------------------------------------------------------
OUTPUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else os.path.join(ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUTPUT_DIR, "results.json")

# -- Shared environment instance -----------------------------------------------
env = CrisisOSEnvironment()
_obs = None   # current observation (updated by reset/step)


# ===============================================================================
# CSS - Premium Dark Glassmorphism Theme
# ===============================================================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #030816;
  --bg-card: rgba(13, 25, 48, 0.7);
  --accent: #00E5A0;
  --accent-glow: rgba(0, 229, 160, 0.3);
  --accent-sec: #00D4FF;
  --accent-alt: #FF3E8D;
  --text: #FFFFFF;
  --text-dim: #8BA8CC;
  --border: rgba(59, 164, 255, 0.15);
  --radius: 20px;
  --shadow-3d: 0 20px 40px rgba(0,0,0,0.5), 0 0 20px rgba(59,164,255,0.1);
  --font: 'Space Grotesk', sans-serif;
}

body, .gradio-container {
  background: radial-gradient(circle at 50% 50%, #0D2040 0%, #030816 100%) !important;
  font-family: var(--font) !important;
  color: var(--text) !important;
}

.panel-glass {
  background: var(--bg-card) !important;
  backdrop-filter: blur(20px);
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  box-shadow: var(--shadow-3d) !important;
  padding: 24px !important;
  transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
  transform-style: preserve-3d;
}
.panel-glass:hover {
  transform: translateY(-5px) rotateX(1deg);
  border-color: rgba(0, 229, 160, 0.3) !important;
}

.main-title {
  font-size: 38px;
  font-weight: 800;
  background: linear-gradient(135deg, #FFF 30%, var(--accent-sec) 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  filter: drop-shadow(0 0 10px rgba(0, 212, 255, 0.3));
}

.badge {
  padding: 6px 14px; border-radius: 100px; font-size: 11px; font-weight: 700;
  text-transform: uppercase; border: 1px solid rgba(255,255,255,0.1);
}
.badge-theme { background: rgba(59,164,255,0.15); color: var(--accent-sec); }
.badge-live { background: rgba(0,229,160,0.15); color: var(--accent); border-color: rgba(0,229,160,0.4); }

.crisis-card {
  background: rgba(255,255,255,0.03);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 16px; margin-bottom: 14px;
  transition: all 0.3s;
}
.crisis-card:hover {
  background: rgba(255,255,255,0.06);
  transform: translateX(5px);
  border-color: var(--accent-sec);
}

.btn-primary {
  background: linear-gradient(135deg, var(--accent) 0%, #00B480 100%) !important;
  color: #030816 !important;
  font-weight: 700 !important;
  border-radius: 10px !important;
  box-shadow: 0 10px 20px var(--accent-glow) !important;
  border: none !important;
}

.prog-track { height: 8px; background: rgba(255,255,255,0.05); border-radius: 4px; }
.prog-fill { background: linear-gradient(90deg, var(--accent-sec), var(--accent)); border-radius: 4px; }

.section-label {
  font-size: 11px; font-weight: 800; color: var(--accent-sec);
  text-transform: uppercase; letter-spacing: 2px;
  margin-bottom: 16px; display: flex; align-items: center; gap: 10px;
}
.section-label::after { content: ""; flex: 1; height: 1px; background: var(--border); }
\"\"\"
.no-data .icon { font-size: 40px; margin-bottom: 12px; }

/* --- Chatbot container ---------------------------------------------------- */
.gradio-container .chatbot { background: transparent !important; border: none !important; }
"""


# ===============================================================================
# HTML Generators
# ===============================================================================

def render_header():
    return """
<div class="header-wrap">
  <div class="logo-wrap">
    <div class="logo-icon">C</div>
    <div>
      <div class="main-title">CRISIS OS</div>
      <div class="logo-sub">META Hackathon 2026 . Premium RL System</div>
    </div>
  </div>
  <div class="header-badges">
    <span class="badge badge-theme">Multi-Agent RL</span>
    <span class="badge badge-live">LIVE SYSTEM</span>
  </div>
</div>
"""


STATUS_ICONS = {"pending": "?", "in_progress": "[...]", "resolved": "[OK]", "failed": "[X]"}
CATEGORY_COLORS = {
    "airline":    "#3BA4FF",
    "doctor":     "#00D4FF",
    "manager":    "#FF6B6B",
    "spouse":     "#FF9F43",
    "restaurant": "#A29BFE",
}
CATEGORY_ICONS = {
    "airline": "[A]", "doctor": "[D]", "manager": "[M]",
    "spouse": "[S]", "restaurant": "[R]",
}


def render_crisis_cards(obs):
    """Generate HTML for the left panel crisis dashboard."""
    if obs is None:
        return """
<div class="panel-glass">
  <div class="section-label">System State</div>
  <div class="no-data">
    <div class="icon">?</div>
    Press <strong>Start Simulation</strong> to begin
  </div>
</div>"""

    crises  = obs.get("crises", [])
    drifts  = obs.get("policy_drifts", [])
    prog    = obs.get("progress", {})
    resolved = prog.get("resolved", 0)
    total    = prog.get("total", 0)
    pct      = prog.get("pct", 0)

    cards_html = ""
    for c in crises:
        cat    = c.get("category", "unknown")
        color  = CATEGORY_COLORS.get(cat, "#3BA4FF")
        icon   = CATEGORY_ICONS.get(cat, "[?]")
        status = c.get("status", "pending")
        desc   = c.get("description", "")
        dl     = c.get("deadline_steps", "?")
        steps  = c.get("steps_taken", 0)

        cards_html += f"""
<div class="crisis-card" style="border-left: 3px solid {color}">
  <div class="crisis-top">
    <div class="crisis-cat" style="color:{color}">{icon} {cat.upper()}</div>
    <span class="badge" style="background:rgba(255,255,255,0.05); color:{color}; border-color:{color}44">{status}</span>
  </div>
  <div class="crisis-desc">{desc}</div>
  <div style="display:flex; justify-content:space-between; align-items:center; font-size:10px; opacity:0.6; font-family:monospace">
    <span>DEADLINE: STEP {dl}</span>
    <span>ACTS: {steps}</span>
  </div>
</div>"""

    drift_html = ""
    for d in drifts:
        drift_html += f'<div class="drift-alert" style="margin-bottom:8px; padding:8px; background:rgba(255,62,141,0.1); border:1px solid rgba(255,62,141,0.2); color:#FF3E8D; font-size:11px; border-radius:6px; font-family:monospace">DRIFT: {d}</div>'

    return f"""
<div class="panel-glass">
  <div class="section-label">Environment Overview</div>
  <div style="margin-bottom:24px">
    <div style="display:flex; justify-content:space-between; font-size:12px; margin-bottom:8px">
      <span style="color:var(--text-dim)">Global Resolution</span>
      <span style="color:var(--accent)">{pct:.1f}%</span>
    </div>
    <div class="prog-track"><div class="prog-fill" style="width:{pct}%"></div></div>
  </div>
  <div style="max-height:560px; overflow-y:auto; padding-right:6px">
    {cards_html}
    {('<div class="section-label" style="margin-top:20px; color:#FF3E8D">Active Drifts</div>' + drift_html) if drift_html else ''}
  </div>
</div>"""


def render_status_panel(obs):
    """Generate HTML for the right panel system status."""
    if obs is None:
        return """
<div class="panel-glass">
  <div class="section-label">System Intelligence</div>
  <div class="no-data">
    <div class="icon">[DATA]</div>
    Awaiting initialization...
  </div>
</div>"""

    prog         = obs.get("progress", {})
    steps_rem    = obs.get("steps_remaining", 0)
    max_steps    = obs.get("max_steps", 20)
    diff         = obs.get("difficulty", 1)
    steps_done   = obs.get("steps", 0)
    drifts       = obs.get("policy_drifts", [])
    resolved     = prog.get("resolved", 0)
    total        = prog.get("total", 1)
    pct          = prog.get("pct", 0)

    steps_pct = round((steps_done / max(max_steps, 1)) * 100)

    # Last step info from history
    history = obs.get("history", [])
    last_reward = history[-1]["reward"] if history else 0.0

    return f"""
<div class="panel-glass">
  <div class="section-label">System Intelligence</div>

  <div class="stat-grid">
    <div class="stat-card">
      <div class="stat-value" style="color:#00E5A0">{resolved}</div>
      <div class="stat-label">Resolved</div>
    </div>
    <div class="stat-card">
      <div class="stat-value">{total}</div>
      <div class="stat-label">Total Crises</div>
    </div>
    <div class="stat-card">
      <div class="stat-value" style="color:#3BA4FF">{steps_rem}</div>
      <div class="stat-label">Steps Left</div>
    </div>
    <div class="stat-card">
      <div class="stat-value" style="color:#FFB830">{diff}</div>
      <div class="stat-label">Difficulty</div>
    </div>
  </div>

  <div class="section-label">Step Progress</div>
  <div class="prog-container">
    <div class="prog-label"><span>Steps Used</span><span>{steps_done}/{max_steps}</span></div>
    <div class="prog-track">
      <div class="prog-fill" style="width:{steps_pct}%;background:linear-gradient(90deg,#FFB830,#FF6B6B)"></div>
    </div>
  </div>

  <div class="section-label">Last Reward Signal</div>
  <div style="background:rgba(0,229,160,0.08);border:1px solid rgba(0,229,160,0.2);border-radius:10px;padding:14px;margin-bottom:16px;text-align:center">
    <div style="font-size:32px;font-weight:700;color:#00E5A0;font-family:'JetBrains Mono',monospace">{last_reward:.4f}</div>
    <div style="font-size:11px;color:#4A6080;margin-top:4px">COMPOSITE REWARD</div>
  </div>

  <div class="section-label">Policy Drift Count</div>
  <div style="font-size:28px;font-weight:700;color:#FFB830;font-family:'JetBrains Mono',monospace;margin-bottom:16px">
    {len(drifts)} <span style="font-size:13px;color:#4A6080;font-weight:400">events logged</span>
  </div>

  <div class="section-label">Resolution Rate</div>
  <div class="prog-container">
    <div class="prog-label"><span>Crisis Completion</span><span style="color:#00E5A0;font-weight:600">{pct:.1f}%</span></div>
    <div class="prog-track">
      <div class="prog-fill" style="width:{pct}%"></div>
    </div>
  </div>
</div>"""


# ===============================================================================
# Environment Interaction
# ===============================================================================

def env_reset(difficulty):
    """Reset the environment and return fresh state."""
    global _obs
    _obs = env.reset(difficulty=int(difficulty))
    crises_html = render_crisis_cards(_obs)
    status_html = render_status_panel(_obs)

    # Opening chat message
    crisis_names = [c["category"] for c in _obs["crises"]]
    init_msg = (
        f"CRISIS ALERT - Difficulty Level {int(difficulty)}\n\n"
        f"Active crises detected: {', '.join(crisis_names)}\n\n"
        f"You have {_obs['steps_remaining']} steps to resolve all situations.\n"
        f"Select a channel, compose your message, and act strategically."
    )
    chat = [{"role": "assistant", "content": init_msg}]
    return crises_html, status_html, chat


def env_step(channel, message, urgency, chat_history_state):
    """Take one step in the environment."""
    global _obs
    if _obs is None:
        return (
            render_crisis_cards(None),
            render_status_panel(None),
            chat_history_state or [],
            "[!] Please start a simulation first."
        )

    if not message.strip():
        message = f"Handling situation via {channel}."

    action = make_action(channel, message, int(urgency))
    _obs, reward, done, info = env.step(action)

    # Build chat strings
    user_msg = f"[{channel.upper()} - urgency {int(urgency)}/10]\n{message}"
    actor_resp = info.get("actor_response", "Processing...")
    drift = info.get("drift_message", "")
    target = info.get("target_crisis", "unknown")

    bot_msg = f"Target Agent: {actor_resp}"
    if drift:
        bot_msg += f"\n\n{drift}"
    bot_msg += f"\n\nreward: {reward:.4f}"

    if done:
        prog = _obs.get("progress", {})
        bot_msg += (
            f"\n\n{'EPISODE COMPLETE - All crises resolved!' if info.get('all_resolved') else 'TIME LIMIT REACHED'}\n"
            f"Final: {prog.get('resolved')}/{prog.get('total')} resolved"
        )

    new_chat = (chat_history_state or []) + [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": bot_msg}
    ]
    crises_html = render_crisis_cards(_obs)
    status_html = render_status_panel(_obs)

    return crises_html, status_html, new_chat, ""


# ===============================================================================
# Analytics
# ===============================================================================

def load_analytics():
    """Load results.json and render charts + summary HTML."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np

    if not os.path.exists(RESULTS_PATH):
        placeholder = plt.figure(figsize=(10, 4), facecolor="#0B1E3A")
        ax = placeholder.add_subplot(111, facecolor="#0B1E3A")
        ax.text(0.5, 0.5, "No training data found.\nRun train_grpo.py first.",
                transform=ax.transAxes, ha='center', va='center',
                color="#8BA8CC", fontsize=14)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
        return placeholder, placeholder, "<div class='no-data'><div class='icon'>[DATA]</div>Run training first.</div>"

    with open(RESULTS_PATH) as f:
        data = json.load(f)

    rewards     = data.get("reward_curve", [])
    completions = data.get("completion_curve", [])
    episodes    = list(range(1, len(rewards) + 1))
    summary     = data.get("summary", {})
    config      = data.get("config", {})
    stages      = data.get("curriculum_stages", [])

    # -- Style helpers ---------------------------------------------------------
    BG  = "#050D1A"
    CARD= "#0B1E3A"
    ACC = "#3BA4FF"
    CYN = "#00D4FF"
    GRN = "#00E5A0"
    WRN = "#FFB830"
    TXT = "#8BA8CC"

    def style_ax(ax, title="", ylabel=""):
        ax.set_facecolor(CARD)
        ax.tick_params(colors=TXT, labelsize=9)
        ax.set_xlabel("Episode", color=TXT, fontsize=9)
        if ylabel: ax.set_ylabel(ylabel, color=TXT, fontsize=9)
        if title: ax.set_title(title, color="white", fontsize=11, fontweight='600', pad=10)
        for spine in ax.spines.values():
            spine.set_color("rgba(59,164,255,0.15)" if False else "#1A3558")
        ax.grid(axis='y', color='#1A3558', linewidth=0.5, alpha=0.7)
        ax.set_xlim(1, max(len(episodes), 2))

    # -- Figure 1: Reward Curve ---------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(11, 4), facecolor=BG)
    fig1.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.15)

    if rewards:
        # Smoothed line
        window = max(1, len(rewards) // 12)
        smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
        x_sm = np.linspace(1, len(episodes), len(smoothed))

        ax1.fill_between(episodes, rewards, alpha=0.12, color=ACC)
        ax1.plot(episodes, rewards, color=ACC, alpha=0.3, linewidth=1.2)
        ax1.plot(x_sm, smoothed, color=CYN, linewidth=2.5, zorder=5, label="Smoothed reward")

        # Stage boundaries
        stage_colors = [ACC, WRN, "#FF6B6B"]
        for i, stage in enumerate(stages):
            x_start = stage.get("start_ep", 0)
            x_end   = stage.get("end_ep", len(episodes))
            ax1.axvspan(x_start, x_end,
                        alpha=0.06, color=stage_colors[i % 3],
                        label=f"Stage: {stage['label']} (diff {stage['difficulty']})")
            ax1.axvline(x=x_start, color=stage_colors[i % 3], alpha=0.35, linewidth=1, linestyle='--')

        ax1.legend(fontsize=8, facecolor=CARD, edgecolor="#1A3558", labelcolor=TXT, loc='lower right')

    style_ax(ax1, title="Reward Curve - GRPO Training Progress", ylabel="Avg Step Reward")

    # -- Figure 2: Completion + multi-component -----------------------------
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(11, 4), facecolor=BG)
    fig2.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.15, wspace=0.3)

    # Completion %
    if completions:
        window2 = max(1, len(completions) // 12)
        sm_comp = np.convolve(completions, np.ones(window2)/window2, mode='valid')
        x_c     = np.linspace(1, len(episodes), len(sm_comp))
        ax2a.fill_between(episodes, completions, alpha=0.12, color=GRN)
        ax2a.plot(episodes, completions, color=GRN, alpha=0.3, linewidth=1)
        ax2a.plot(x_c, sm_comp, color=GRN, linewidth=2.5, zorder=5)
    style_ax(ax2a, title="[OK] Crisis Completion Rate", ylabel="% Resolved")

    # Per-stage bar chart
    if stages:
        stage_names   = [s["label"] for s in stages]
        stage_rewards_v = [s["avg_reward"] for s in stages]
        bars = ax2b.bar(stage_names, stage_rewards_v,
                        color=[ACC, WRN, "#FF6B6B"][:len(stages)],
                        alpha=0.8, width=0.5, zorder=3)
        for bar, val in zip(bars, stage_rewards_v):
            ax2b.text(bar.get_x() + bar.get_width()/2,
                      bar.get_height() + 0.01,
                      f"{val:.3f}", ha='center', va='bottom',
                      color="white", fontsize=10, fontweight='600')
    style_ax(ax2b, title="[EDU] Avg Reward by Curriculum Stage", ylabel="Avg Reward")

    # -- Summary HTML -------------------------------------------------------
    impr = summary.get("improvement", 0)
    impr_color = "#00E5A0" if impr > 0 else "#FF5C7A"
    # Build stages HTML separately to avoid nested f-string issues on Python < 3.12
    stages_html = ""
    for s in stages:
        avg_r_str = "{:.4f}".format(s["avg_reward"])
        stages_html += (
            '<div style="background:rgba(59,164,255,0.06);border:1px solid rgba(59,164,255,0.15);'
            'border-radius:12px;padding:14px 20px;min-width:160px">'
            f'<div style="font-size:13px;font-weight:600;color:#3BA4FF;margin-bottom:6px">{s["label"]}</div>'
            f'<div style="font-size:11px;color:#8BA8CC">Difficulty: {s["difficulty"]}</div>'
            f'<div style="font-size:11px;color:#8BA8CC">Episodes: {s["start_ep"]}-{s["end_ep"]}</div>'
            f'<div style="font-size:18px;font-weight:700;color:#00E5A0;margin-top:6px">{avg_r_str}</div>'
            '<div style="font-size:10px;color:#4A6080">avg reward</div>'
            '</div>'
        )

    summary_html = f"""
<div style="padding:20px">
  <div class="section-label">Training Summary</div>
  <div style="display:flex;flex-wrap:wrap;gap:12px;margin-bottom:20px">
    <div class="analytic-pill">Episodes <strong>{summary.get('total_episodes', len(rewards))}</strong></div>
    <div class="analytic-pill">Algorithm <strong>{config.get('algorithm', 'GRPO')}</strong></div>
    <div class="analytic-pill">Group Size G=<strong>{config.get('group_size', 4)}</strong></div>
    <div class="analytic-pill">Max Reward <strong>{summary.get('max_reward', 0):.4f}</strong></div>
    <div class="analytic-pill">Final Avg <strong>{summary.get('avg_reward_last_10', 0):.4f}</strong></div>
    <div class="analytic-pill" style="border-color:{impr_color};color:{impr_color}">
      Improvement <strong style="color:{impr_color}">{'+' if impr > 0 else ''}{impr:.4f}</strong>
    </div>
    <div class="analytic-pill">Final Completion <strong style="color:#00E5A0">{summary.get('final_completion_pct', 0)}%</strong></div>
  </div>
  <div class="section-label">Curriculum Stages</div>
  <div style="display:flex;gap:12px;flex-wrap:wrap">
    {stages_html}
  </div>
</div>
"""
    return fig1, fig2, summary_html


# ===============================================================================
# Gradio App
# ===============================================================================

def build_app():
    with gr.Blocks(
        css=CSS,
        title="CrisisOS - AI Crisis Resolution",
        theme=gr.themes.Base(
            primary_hue="blue",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Space Grotesk"),
        ),
    ) as app:

        # -- Shared state -----------------------------------------------------
        chat_state = gr.State([])

        # -- Header -----------------------------------------------------------
        gr.HTML(render_header())

        # -- Tabs -------------------------------------------------------------
        with gr.Tabs():

            # ============================================
            # Tab 1: Live Dashboard
            # ============================================
            with gr.Tab("[!] Live Dashboard"):

                # Controls row
                with gr.Row():
                    with gr.Column(scale=2):
                        difficulty_slider = gr.Slider(
                            minimum=1, maximum=5, value=1, step=1,
                            label="Difficulty Level",
                            info="1 = 2 crises (easy) ? 5 = 6 crises with max drift"
                        )
                    with gr.Column(scale=1):
                        start_btn = gr.Button(
                            "?  Start Simulation",
                            elem_classes=["btn-primary"],
                            size="lg"
                        )

                # 3-column main layout
                with gr.Row(equal_height=True):

                    # -- Left: Crisis Dashboard --------------------------------
                    with gr.Column(scale=3, min_width=260):
                        crisis_panel = gr.HTML(render_crisis_cards(None))

                    # -- Center: Interaction -----------------------------------
                    with gr.Column(scale=4, min_width=340):
                        with gr.Group(elem_classes=["panel-glass"]):
                            gr.HTML('<div class="section-label">Agent Interaction</div>')

                            chatbot = gr.Chatbot(label="Agent Interaction")


                            with gr.Row():
                                channel_dd = gr.Dropdown(
                                    choices=CHANNELS,
                                    value="phone",
                                    label="Channel",
                                    scale=1,
                                )
                                urgency_sl = gr.Slider(
                                    minimum=1, maximum=10, value=7, step=1,
                                    label="Urgency (1-10)",
                                    scale=2,
                                )

                            msg_input = gr.Textbox(
                                placeholder="Type your message to the actor...",
                                label="Message",
                                lines=2,
                                show_label=False,
                            )

                            with gr.Row():
                                send_btn = gr.Button(
                                    "Send ?",
                                    elem_classes=["btn-primary"],
                                    scale=3,
                                )
                                clear_btn = gr.Button(
                                    "Clear",
                                    elem_classes=["btn-secondary"],
                                    scale=1,
                                )

                    # -- Right: System Status ----------------------------------
                    with gr.Column(scale=3, min_width=240):
                        status_panel = gr.HTML(render_status_panel(None))

                # -- Event Handlers --------------------------------------------

                start_btn.click(
                    fn=env_reset,
                    inputs=[difficulty_slider],
                    outputs=[crisis_panel, status_panel, chatbot],
                )
                start_btn.click(
                    fn=lambda: [],
                    outputs=[chatbot],
                )
                start_btn.click(
                    fn=lambda: [],
                    outputs=[chat_state],
                )

                def send_wrapper(channel, message, urgency, chat_hist):
                    c_html, s_html, new_chat, cleared_msg = env_step(
                        channel, message, urgency, chat_hist
                    )
                    return c_html, s_html, new_chat, new_chat, cleared_msg

                send_btn.click(
                    fn=send_wrapper,
                    inputs=[channel_dd, msg_input, urgency_sl, chat_state],
                    outputs=[crisis_panel, status_panel, chatbot, chat_state, msg_input],
                )
                msg_input.submit(
                    fn=send_wrapper,
                    inputs=[channel_dd, msg_input, urgency_sl, chat_state],
                    outputs=[crisis_panel, status_panel, chatbot, chat_state, msg_input],
                )
                clear_btn.click(
                    fn=lambda: ([], []),
                    outputs=[chatbot, chat_state],
                )

            # ============================================
            # Tab 2: Training Analytics
            # ============================================
            with gr.Tab("[DATA] Training Analytics"):
                with gr.Row():
                    refresh_btn = gr.Button(
                        "[...]  Refresh Analytics",
                        elem_classes=["btn-secondary"],
                        scale=0
                    )

                summary_html = gr.HTML(
                    '<div class="no-data"><div class="icon">[DATA]</div>Click Refresh to load training results.</div>'
                )

                with gr.Row():
                    with gr.Column():
                        chart1 = gr.Plot(label="Reward Curve")
                    with gr.Column():
                        chart2 = gr.Plot(label="Completion & Stage Analysis")

                refresh_btn.click(
                    fn=load_analytics,
                    outputs=[chart1, chart2, summary_html],
                )

            # ============================================
            # Tab 3: About / Architecture
            # ============================================
            with gr.Tab("[i] Architecture"):
                gr.HTML("""
<div style="padding:24px;max-width:860px;margin:0 auto">
  <div class="section-label">System Architecture</div>
  <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;margin-bottom:28px">
    <div class="crisis-card" style="border-left:3px solid #3BA4FF">
      <div style="color:#3BA4FF;font-weight:700;margin-bottom:8px">? Multi-Agent Environment</div>
      <div style="color:#8BA8CC;font-size:13px">Simulates 5 real-world stakeholders (airline, doctor, manager, spouse, restaurant) with independent policies and conflict resolution logic.</div>
    </div>
    <div class="crisis-card" style="border-left:3px solid #00D4FF">
      <div style="color:#00D4FF;font-weight:700;margin-bottom:8px">[...] GRPO Training Loop</div>
      <div style="color:#8BA8CC;font-size:13px">Group Relative Policy Optimization - sample G=4 rollouts, compute relative advantages, update policy weights. CPU-optimized, no GPU needed.</div>
    </div>
    <div class="crisis-card" style="border-left:3px solid #00E5A0">
      <div style="color:#00E5A0;font-weight:700;margin-bottom:8px">[TARGET] Multi-Component Reward</div>
      <div style="color:#8BA8CC;font-size:13px">4 independent reward functions: Completion (35%) + Satisfaction (25%) + Deadline Adherence (25%) + Efficiency (15%). Prevents reward hacking.</div>
    </div>
    <div class="crisis-card" style="border-left:3px solid #FFB830">
      <div style="color:#FFB830;font-weight:700;margin-bottom:8px">? Policy Drift</div>
      <div style="color:#8BA8CC;font-size:13px">Rules and policies change mid-episode. Agent must detect and adapt. Drift occurs at intervals with configurable probability, matching real-world schema changes.</div>
    </div>
    <div class="crisis-card" style="border-left:3px solid #A29BFE">
      <div style="color:#A29BFE;font-weight:700;margin-bottom:8px">? Curriculum Learning</div>
      <div style="color:#8BA8CC;font-size:13px">Start with difficulty=1 (2 crises, easy), scale to difficulty=5 (6 crises, max drift). Ensures non-zero reward early for stable RL convergence.</div>
    </div>
    <div class="crisis-card" style="border-left:3px solid #FF6B6B">
      <div style="color:#FF6B6B;font-weight:700;margin-bottom:8px">? Anti-Hacking Safeguards</div>
      <div style="color:#8BA8CC;font-size:13px">No global state mutation. Hard step limits. Independent reward checks. Deterministic episode termination. Reward floor prevents degenerate zero-reward collapse.</div>
    </div>
  </div>

  <div class="section-label">Judging Alignment</div>
  <div style="display:flex;flex-wrap:wrap;gap:10px">
    <div class="analytic-pill">? Theme #1: Multi-Agent Interactions</div>
    <div class="analytic-pill">? Theme #3.2: Personalized Tasks</div>
    <div class="analytic-pill">? Patronus: Schema/Policy Drift</div>
    <div class="analytic-pill">[OK] Environment Innovation (40%)</div>
    <div class="analytic-pill">[OK] Storytelling (30%)</div>
    <div class="analytic-pill">[OK] Reward Improvement (20%)</div>
    <div class="analytic-pill">[OK] Training Pipeline (10%)</div>
  </div>
</div>
""")

    return app


# ===============================================================================

if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7861,
        share=True,
        show_error=True,
        quiet=False,
    )
