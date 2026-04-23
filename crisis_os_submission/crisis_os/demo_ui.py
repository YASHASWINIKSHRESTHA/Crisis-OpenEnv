"""
CrisisOS — Premium Gradio Dashboard
2026-style: Glassmorphism · Dark Blue · Electric Accents

Launch:
    python demo_ui.py
    # then open http://127.0.0.1:7860
"""

import os
import sys
import json
import random
import time
import io

import gradio as gr

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from server.environment import CrisisOSEnvironment
from models import make_action, CHANNELS

# ── Output directory ──────────────────────────────────────────────────────────
# Priority: Kaggle working dir → local outputs/ subfolder
if os.path.exists("/kaggle/working"):
    OUTPUT_DIR = "/kaggle/working"
else:
    OUTPUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Check both possible locations for results.json
_local_results  = os.path.join(ROOT, "outputs", "results.json")
_kaggle_results = os.path.join("/kaggle/working", "results.json")
RESULTS_PATH = (
    _local_results   if os.path.exists(_local_results) else
    _kaggle_results  if os.path.exists(_kaggle_results) else
    os.path.join(OUTPUT_DIR, "results.json")
)

# ── Shared environment instance ───────────────────────────────────────────────
env = CrisisOSEnvironment()
_obs = None   # current observation (updated by reset/step)


# ═══════════════════════════════════════════════════════════════════════════════
# CSS — Premium Dark Glassmorphism Theme
# ═══════════════════════════════════════════════════════════════════════════════

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ─── Root Variables ─────────────────────────────────────────────────────── */
:root {
  --bg-deep:        #050D1A;
  --bg-primary:     #0B1E3A;
  --bg-card:        rgba(11, 30, 58, 0.65);
  --bg-card-hover:  rgba(20, 45, 80, 0.80);
  --accent:         #3BA4FF;
  --accent-glow:    rgba(59, 164, 255, 0.35);
  --cyan:           #00D4FF;
  --cyan-glow:      rgba(0, 212, 255, 0.25);
  --success:        #00E5A0;
  --warning:        #FFB830;
  --danger:         #FF5C7A;
  --text-primary:   #F0F6FF;
  --text-secondary: #8BA8CC;
  --text-muted:     #4A6080;
  --border:         rgba(59, 164, 255, 0.18);
  --border-bright:  rgba(59, 164, 255, 0.45);
  --radius-sm:      8px;
  --radius-md:      14px;
  --radius-lg:      20px;
  --shadow-card:    0 8px 32px rgba(0, 0, 0, 0.45), 0 2px 8px rgba(59, 164, 255, 0.08);
  --shadow-glow:    0 0 24px rgba(59, 164, 255, 0.20);
  --font-main:      'Space Grotesk', -apple-system, sans-serif;
  --font-mono:      'JetBrains Mono', monospace;
}

/* ─── Base Resets ────────────────────────────────────────────────────────── */
* { box-sizing: border-box; }

body,
.gradio-container,
.gradio-container > .main,
.gradio-container .wrap {
  background: radial-gradient(ellipse at 20% 20%, #0D2040 0%, #050D1A 60%) !important;
  font-family: var(--font-main) !important;
  color: var(--text-primary) !important;
  min-height: 100vh;
}

/* ─── Hide Gradio branding ───────────────────────────────────────────────── */
.svelte-1gfkn6j, footer, .footer { display: none !important; }

/* ─── Scrollbar ──────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--accent); border-radius: 2px; }

/* ─── Panel Wrapper ──────────────────────────────────────────────────────── */
.panel-glass {
  background: var(--bg-card);
  backdrop-filter: blur(16px) saturate(180%);
  -webkit-backdrop-filter: blur(16px) saturate(180%);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-card);
  padding: 20px;
  transition: border-color 0.25s ease, box-shadow 0.25s ease;
  height: 100%;
}
.panel-glass:hover {
  border-color: var(--border-bright);
  box-shadow: var(--shadow-card), var(--shadow-glow);
}

/* ─── Header ─────────────────────────────────────────────────────────────── */
.crisis-header {
  background: linear-gradient(135deg,
    rgba(11,30,58,0.9) 0%,
    rgba(7,20,40,0.95) 100%);
  border-bottom: 1px solid var(--border);
  padding: 28px 36px;
  margin-bottom: 20px;
  border-radius: 0 0 24px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  backdrop-filter: blur(20px);
}

.logo-wrap {
  display: flex;
  align-items: center;
  gap: 16px;
}

.logo-icon {
  width: 52px; height: 52px;
  background: linear-gradient(135deg, var(--accent), var(--cyan));
  border-radius: 14px;
  display: flex; align-items: center; justify-content: center;
  font-size: 26px;
  box-shadow: 0 0 20px var(--accent-glow), 0 4px 12px rgba(0,0,0,0.4);
  animation: pulse-glow 3s ease-in-out infinite;
}

@keyframes pulse-glow {
  0%, 100% { box-shadow: 0 0 20px var(--accent-glow), 0 4px 12px rgba(0,0,0,0.4); }
  50%       { box-shadow: 0 0 35px var(--accent-glow), 0 4px 16px rgba(0,0,0,0.5); }
}

.logo-title {
  font-size: 30px;
  font-weight: 700;
  letter-spacing: -0.5px;
  background: linear-gradient(90deg, var(--accent) 0%, var(--cyan) 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  line-height: 1;
}

.logo-sub {
  font-size: 12px;
  color: var(--text-secondary);
  letter-spacing: 2px;
  text-transform: uppercase;
  margin-top: 4px;
  font-weight: 500;
}

.header-badges {
  display: flex;
  gap: 10px;
  align-items: center;
}

.badge {
  padding: 6px 14px;
  border-radius: 20px;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.8px;
  text-transform: uppercase;
}
.badge-theme { background: rgba(59,164,255,0.15); color: var(--accent); border: 1px solid rgba(59,164,255,0.3); }
.badge-live  { background: rgba(0,229,160,0.15); color: var(--success); border: 1px solid rgba(0,229,160,0.3);
                animation: blink 2s ease-in-out infinite; }
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.5} }

/* ─── Section Labels ─────────────────────────────────────────────────────── */
.section-label {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 2.5px;
  text-transform: uppercase;
  color: var(--accent);
  margin-bottom: 14px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.section-label::before {
  content: '';
  display: inline-block;
  width: 3px; height: 14px;
  background: linear-gradient(var(--accent), var(--cyan));
  border-radius: 2px;
}

/* ─── Crisis Cards ───────────────────────────────────────────────────────── */
.crisis-card {
  background: rgba(255,255,255,0.03);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 14px 16px;
  margin-bottom: 10px;
  transition: all 0.2s ease;
  position: relative;
  overflow: hidden;
}
.crisis-card::before {
  content: '';
  position: absolute;
  left: 0; top: 0; bottom: 0;
  width: 3px;
  border-radius: 2px 0 0 2px;
}
.crisis-card:hover { background: rgba(255,255,255,0.06); border-color: var(--border-bright); }

.crisis-card.airline::before  { background: #3BA4FF; }
.crisis-card.doctor::before   { background: #00D4FF; }
.crisis-card.manager::before  { background: #FF6B6B; }
.crisis-card.spouse::before   { background: #FF9F43; }
.crisis-card.restaurant::before{ background: #A29BFE; }

.crisis-top { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 8px; }
.crisis-cat { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; }
.crisis-icon { font-size: 18px; }
.crisis-desc { font-size: 13px; color: var(--text-secondary); line-height: 1.45; margin-bottom: 10px; }
.crisis-footer { display: flex; justify-content: space-between; align-items: center; }
.crisis-deadline { font-size: 11px; color: var(--text-muted); font-family: var(--font-mono); }

.status-badge {
  padding: 3px 10px;
  border-radius: 12px;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.6px;
  text-transform: uppercase;
}
.status-pending    { background: rgba(255,184,48,0.15); color: var(--warning); border: 1px solid rgba(255,184,48,0.25); }
.status-in_progress{ background: rgba(59,164,255,0.15); color: var(--accent);  border: 1px solid rgba(59,164,255,0.25); }
.status-resolved   { background: rgba(0,229,160,0.15); color: var(--success);  border: 1px solid rgba(0,229,160,0.25); }
.status-failed     { background: rgba(255,92,122,0.15); color: var(--danger);  border: 1px solid rgba(255,92,122,0.25); }

/* ─── Progress Bar ───────────────────────────────────────────────────────── */
.prog-container { margin-bottom: 18px; }
.prog-label { display: flex; justify-content: space-between; font-size: 12px; color: var(--text-secondary); margin-bottom: 6px; }
.prog-track {
  height: 6px;
  background: rgba(255,255,255,0.07);
  border-radius: 3px;
  overflow: hidden;
}
.prog-fill {
  height: 100%;
  background: linear-gradient(90deg, var(--accent), var(--cyan));
  border-radius: 3px;
  transition: width 0.6s cubic-bezier(.4,0,.2,1);
  box-shadow: 0 0 8px var(--accent-glow);
}

/* ─── Stat Cards ─────────────────────────────────────────────────────────── */
.stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 18px; }
.stat-card {
  background: rgba(255,255,255,0.03);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 14px;
  text-align: center;
}
.stat-value { font-size: 26px; font-weight: 700; color: var(--accent); line-height: 1; margin-bottom: 4px; }
.stat-label { font-size: 11px; color: var(--text-muted); letter-spacing: 1px; text-transform: uppercase; }

/* ─── Drift Alerts ───────────────────────────────────────────────────────── */
.drift-alert {
  background: rgba(255,184,48,0.08);
  border: 1px solid rgba(255,184,48,0.25);
  border-radius: var(--radius-sm);
  padding: 10px 14px;
  font-size: 12px;
  color: var(--warning);
  margin-bottom: 8px;
  font-family: var(--font-mono);
}

/* ─── Chat Bubbles (override Gradio chatbot) ─────────────────────────────── */
.chatbot-wrap .message {
  font-family: var(--font-main) !important;
  font-size: 13px !important;
}
.chatbot-wrap .message.user {
  background: linear-gradient(135deg, rgba(59,164,255,0.25), rgba(0,212,255,0.15)) !important;
  border: 1px solid rgba(59,164,255,0.25) !important;
  border-radius: 16px 16px 4px 16px !important;
  color: var(--text-primary) !important;
}
.chatbot-wrap .message.bot {
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid var(--border) !important;
  border-radius: 16px 16px 16px 4px !important;
  color: var(--text-secondary) !important;
}

/* ─── Inputs & Buttons ───────────────────────────────────────────────────── */
.gradio-container input,
.gradio-container textarea,
.gradio-container select {
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-sm) !important;
  color: var(--text-primary) !important;
  font-family: var(--font-main) !important;
}
.gradio-container input:focus,
.gradio-container textarea:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(59,164,255,0.12) !important;
  outline: none !important;
}

.btn-primary {
  background: linear-gradient(135deg, var(--accent) 0%, #2580DD 100%) !important;
  color: #fff !important;
  border: none !important;
  border-radius: var(--radius-sm) !important;
  font-weight: 600 !important;
  font-family: var(--font-main) !important;
  letter-spacing: 0.3px !important;
  transition: opacity 0.2s, transform 0.15s !important;
  box-shadow: 0 4px 14px rgba(59,164,255,0.3) !important;
}
.btn-primary:hover { opacity: 0.88 !important; transform: translateY(-1px) !important; }
.btn-primary:active { transform: translateY(0) !important; }

.btn-secondary {
  background: rgba(255,255,255,0.05) !important;
  color: var(--text-primary) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-sm) !important;
  font-weight: 500 !important;
  font-family: var(--font-main) !important;
  transition: all 0.2s !important;
}
.btn-secondary:hover { background: rgba(255,255,255,0.09) !important; border-color: var(--border-bright) !important; }

/* ─── Tabs ───────────────────────────────────────────────────────────────── */
.gradio-container .tab-nav button {
  background: transparent !important;
  color: var(--text-secondary) !important;
  border-bottom: 2px solid transparent !important;
  font-family: var(--font-main) !important;
  font-weight: 500 !important;
  transition: all 0.2s !important;
  border-radius: 0 !important;
}
.gradio-container .tab-nav button.selected {
  color: var(--accent) !important;
  border-bottom-color: var(--accent) !important;
  background: transparent !important;
}

/* ─── Sliders ────────────────────────────────────────────────────────────── */
.gradio-container input[type='range'] { accent-color: var(--accent) !important; }

/* ─── Chart container ────────────────────────────────────────────────────── */
.chart-wrap {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 20px;
  box-shadow: var(--shadow-card);
}

/* ─── Analytics grid ─────────────────────────────────────────────────────── */
.analytic-pill {
  background: rgba(59,164,255,0.08);
  border: 1px solid rgba(59,164,255,0.18);
  border-radius: 20px;
  padding: 8px 16px;
  font-size: 12px;
  color: var(--text-secondary);
  display: inline-flex; align-items: center; gap: 8px;
}
.analytic-pill strong { color: var(--accent); font-size: 14px; }

/* ─── No-results placeholder ─────────────────────────────────────────────── */
.no-data {
  text-align: center;
  color: var(--text-muted);
  padding: 60px 20px;
  font-size: 14px;
}
.no-data .icon { font-size: 40px; margin-bottom: 12px; }

/* ─── Chatbot container ──────────────────────────────────────────────────── */
.gradio-container .chatbot { background: transparent !important; border: none !important; }
"""


# ═══════════════════════════════════════════════════════════════════════════════
# HTML Generators
# ═══════════════════════════════════════════════════════════════════════════════

def render_header():
    return """
<div class="crisis-header">
  <div class="logo-wrap">
    <div class="logo-icon">🤖</div>
    <div>
      <div class="logo-title">CrisisOS</div>
      <div class="logo-sub">AI Multi-Agent Crisis Resolution System</div>
    </div>
  </div>
  <div class="header-badges">
    <span class="badge badge-theme">Theme #1 · Multi-Agent</span>
    <span class="badge badge-theme">Theme #3.2 · Personalized</span>
    <span class="badge badge-live">● Live Demo</span>
  </div>
</div>
"""


STATUS_ICONS = {"pending": "⏳", "in_progress": "🔄", "resolved": "✅", "failed": "❌"}
CATEGORY_COLORS = {
    "airline":    "#3BA4FF",
    "doctor":     "#00D4FF",
    "manager":    "#FF6B6B",
    "spouse":     "#FF9F43",
    "restaurant": "#A29BFE",
}
CATEGORY_ICONS = {
    "airline": "✈️", "doctor": "🏥", "manager": "💼",
    "spouse": "❤️", "restaurant": "🍽️",
}


def render_crisis_cards(obs):
    """Generate HTML for the left panel crisis dashboard."""
    if obs is None:
        return """
<div class="panel-glass">
  <div class="section-label">Crisis Dashboard</div>
  <div class="no-data">
    <div class="icon">🚨</div>
    Press <strong>Start Simulation</strong> to initialize the environment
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
        icon   = CATEGORY_ICONS.get(cat, "❓")
        status = c.get("status", "pending")
        desc   = c.get("description", "")
        dl     = c.get("deadline_steps", "?")
        steps  = c.get("steps_taken", 0)
        sat    = c.get("satisfaction", 0.0)

        cards_html += f"""
<div class="crisis-card {cat}">
  <div class="crisis-top">
    <div>
      <div class="crisis-cat" style="color:{color}">{icon} {cat.upper()}</div>
    </div>
    <span class="status-badge status-{status}">{STATUS_ICONS.get(status,'')} {status.replace('_',' ')}</span>
  </div>
  <div class="crisis-desc">{desc}</div>
  <div class="crisis-footer">
    <span class="crisis-deadline">⏱ deadline: step {dl} · actions: {steps}</span>
    {'<span style="color:#00E5A0;font-size:11px;font-family:monospace">sat: ' + f"{sat:.2f}" + '</span>' if status == "resolved" else ''}
  </div>
</div>"""

    drift_html = ""
    for d in drifts:
        drift_html += f'<div class="drift-alert">⚠️ {d}</div>'

    return f"""
<div class="panel-glass">
  <div class="section-label">Active Crises</div>
  <div class="prog-container">
    <div class="prog-label">
      <span>Resolution Progress</span>
      <span style="color:#3BA4FF;font-weight:600">{resolved}/{total} resolved</span>
    </div>
    <div class="prog-track">
      <div class="prog-fill" style="width:{pct}%"></div>
    </div>
  </div>
  {cards_html if cards_html else '<div class="no-data"><div class="icon">✅</div>No active crises</div>'}
  {('<div class="section-label" style="margin-top:14px">Policy Drift Events</div>' + drift_html) if drift_html else ''}
</div>"""


def render_status_panel(obs):
    """Generate HTML for the right panel system status."""
    if obs is None:
        return """
<div class="panel-glass">
  <div class="section-label">System Intelligence</div>
  <div class="no-data">
    <div class="icon">📊</div>
    Awaiting initialization…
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


# ═══════════════════════════════════════════════════════════════════════════════
# Environment Interaction
# ═══════════════════════════════════════════════════════════════════════════════

def env_reset(difficulty):
    """Reset the environment and return fresh state."""
    global _obs
    _obs = env.reset(difficulty=int(difficulty))
    crises_html = render_crisis_cards(_obs)
    status_html = render_status_panel(_obs)

    # Opening chat message (Gradio v6 messages format)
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
            "⚠️ Please start a simulation first."
        )

    if not message.strip():
        message = f"Handling situation via {channel}."

    action = make_action(channel, message, int(urgency))
    _obs, reward, done, info = env.step(action)

    # Build chat messages (Gradio v6 messages format)
    user_msg = f"[{channel.upper()} urgency {int(urgency)}/10] {message}"
    actor_resp = info.get("actor_response", "Processing...")
    drift = info.get("drift_message", "")
    target = info.get("target_crisis", "unknown")

    rwd_str = "{:.4f}".format(reward)
    bot_msg = f"{target.upper()} Agent: {actor_resp}"
    if drift:
        bot_msg += f"\n\n{drift}"
    bot_msg += f"\n\nreward: {rwd_str}"

    if done:
        prog = _obs.get("progress", {})
        status_str = "EPISODE COMPLETE - All crises resolved!" if info.get("all_resolved") else "TIME LIMIT REACHED"
        bot_msg += f"\n\n{status_str}\nFinal: {prog.get('resolved')}/{prog.get('total')} resolved"

    current_chat = list(chat_history_state or [])
    current_chat.append({"role": "user",      "content": user_msg})
    current_chat.append({"role": "assistant", "content": bot_msg})

    crises_html = render_crisis_cards(_obs)
    status_html = render_status_panel(_obs)

    return crises_html, status_html, current_chat, ""


# ═══════════════════════════════════════════════════════════════════════════════
# Analytics
# ═══════════════════════════════════════════════════════════════════════════════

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
        return placeholder, placeholder, "<div class='no-data'><div class='icon'>📊</div>Run training first.</div>"

    with open(RESULTS_PATH) as f:
        data = json.load(f)

    rewards     = data.get("reward_curve", [])
    completions = data.get("completion_curve", [])
    episodes    = list(range(1, len(rewards) + 1))
    summary     = data.get("summary", {})
    config      = data.get("config", {})
    stages      = data.get("curriculum_stages", [])

    # Style helpers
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

    # Figure 1: Reward Curve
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

    style_ax(ax1, title="📈 Reward Curve — GRPO Training Progress", ylabel="Avg Step Reward")

    # ── Figure 2: Completion + multi-component ─────────────────────────────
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
    style_ax(ax2a, title="✅ Crisis Completion Rate", ylabel="% Resolved")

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
    style_ax(ax2b, title="🎓 Avg Reward by Curriculum Stage", ylabel="Avg Reward")

    # ── Summary HTML ───────────────────────────────────────────────────────
    impr = summary.get("improvement", 0)
    impr_color = "#00E5A0" if impr > 0 else "#FF5C7A"
    impr_sign  = "+" if impr > 0 else ""

    # Build stages HTML separately to avoid nested f-string :.4f issue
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

    max_r    = "{:.4f}".format(summary.get("max_reward", 0))
    last_avg = "{:.4f}".format(summary.get("avg_reward_last_10", 0))
    impr_str = "{}{:.4f}".format(impr_sign, impr)

    summary_html = f"""
<div style="padding:20px">
  <div class="section-label">Training Summary</div>
  <div style="display:flex;flex-wrap:wrap;gap:12px;margin-bottom:20px">
    <div class="analytic-pill">Episodes <strong>{summary.get('total_episodes', len(rewards))}</strong></div>
    <div class="analytic-pill">Algorithm <strong>{config.get('algorithm', 'GRPO')}</strong></div>
    <div class="analytic-pill">Group Size G=<strong>{config.get('group_size', 4)}</strong></div>
    <div class="analytic-pill">Max Reward <strong>{max_r}</strong></div>
    <div class="analytic-pill">Final Avg <strong>{last_avg}</strong></div>
    <div class="analytic-pill" style="border-color:{impr_color};color:{impr_color}">
      Improvement <strong style="color:{impr_color}">{impr_str}</strong>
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



# ═══════════════════════════════════════════════════════════════════════════════
# Gradio App
# ═══════════════════════════════════════════════════════════════════════════════

def build_app():
    _theme = gr.themes.Base(
        primary_hue="blue",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Space Grotesk"),
    )
    with gr.Blocks(
        title="CrisisOS - AI Crisis Resolution",
    ) as app:

        # ── Shared state ─────────────────────────────────────────────────────
        chat_state = gr.State([])

        # ── Header ───────────────────────────────────────────────────────────
        gr.HTML(render_header())

        # ── Tabs ─────────────────────────────────────────────────────────────
        with gr.Tabs():

            # ════════════════════════════════════════════
            # Tab 1: Live Dashboard
            # ════════════════════════════════════════════
            with gr.Tab("🚨 Live Dashboard"):

                # Controls row
                with gr.Row():
                    with gr.Column(scale=2):
                        difficulty_slider = gr.Slider(
                            minimum=1, maximum=5, value=1, step=1,
                            label="Difficulty Level",
                            info="1 = 2 crises (easy) → 5 = 6 crises with max drift"
                        )
                    with gr.Column(scale=1):
                        start_btn = gr.Button(
                            "▶  Start Simulation",
                            elem_classes=["btn-primary"],
                            size="lg"
                        )

                # 3-column main layout
                with gr.Row(equal_height=True):

                    # ── Left: Crisis Dashboard ────────────────────────────────
                    with gr.Column(scale=3, min_width=260):
                        crisis_panel = gr.HTML(render_crisis_cards(None))

                    # ── Center: Interaction ───────────────────────────────────
                    with gr.Column(scale=4, min_width=340):
                        with gr.Group(elem_classes=["panel-glass"]):
                            gr.HTML('<div class="section-label">Agent Interaction</div>')

                            chatbot = gr.Chatbot(
                                label="",
                                height=420,
                                show_label=False,
                                elem_classes=["chatbot-wrap"],
                            )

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
                                placeholder="Type your message to the actor…",
                                label="Message",
                                lines=2,
                                show_label=False,
                            )

                            with gr.Row():
                                send_btn = gr.Button(
                                    "Send →",
                                    elem_classes=["btn-primary"],
                                    scale=3,
                                )
                                clear_btn = gr.Button(
                                    "Clear",
                                    elem_classes=["btn-secondary"],
                                    scale=1,
                                )

                    # ── Right: System Status ──────────────────────────────────
                    with gr.Column(scale=3, min_width=240):
                        status_panel = gr.HTML(render_status_panel(None))

                # ── Event Handlers ────────────────────────────────────────────

                start_btn.click(
                    fn=env_reset,
                    inputs=[difficulty_slider],
                    outputs=[crisis_panel, status_panel, chatbot],
                ).then(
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

            # ════════════════════════════════════════════
            # Tab 2: Training Analytics
            # ════════════════════════════════════════════
            with gr.Tab("📊 Training Analytics"):
                with gr.Row():
                    refresh_btn = gr.Button(
                        "🔄  Refresh Analytics",
                        elem_classes=["btn-secondary"],
                        scale=0
                    )

                summary_html = gr.HTML(
                    '<div class="no-data"><div class="icon">📊</div>Click Refresh to load training results.</div>'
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

            # ════════════════════════════════════════════
            # Tab 3: About / Architecture
            # ════════════════════════════════════════════
            with gr.Tab("ℹ️ Architecture"):
                gr.HTML("""
<div style="padding:24px;max-width:860px;margin:0 auto">
  <div class="section-label">System Architecture</div>
  <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;margin-bottom:28px">
    <div class="crisis-card" style="border-left:3px solid #3BA4FF">
      <div style="color:#3BA4FF;font-weight:700;margin-bottom:8px">🌐 Multi-Agent Environment</div>
      <div style="color:#8BA8CC;font-size:13px">Simulates 5 real-world stakeholders (airline, doctor, manager, spouse, restaurant) with independent policies and conflict resolution logic.</div>
    </div>
    <div class="crisis-card" style="border-left:3px solid #00D4FF">
      <div style="color:#00D4FF;font-weight:700;margin-bottom:8px">🔄 GRPO Training Loop</div>
      <div style="color:#8BA8CC;font-size:13px">Group Relative Policy Optimization — sample G=4 rollouts, compute relative advantages, update policy weights. CPU-optimized, no GPU needed.</div>
    </div>
    <div class="crisis-card" style="border-left:3px solid #00E5A0">
      <div style="color:#00E5A0;font-weight:700;margin-bottom:8px">🎯 Multi-Component Reward</div>
      <div style="color:#8BA8CC;font-size:13px">4 independent reward functions: Completion (35%) + Satisfaction (25%) + Deadline Adherence (25%) + Efficiency (15%). Prevents reward hacking.</div>
    </div>
    <div class="crisis-card" style="border-left:3px solid #FFB830">
      <div style="color:#FFB830;font-weight:700;margin-bottom:8px">⚡ Policy Drift</div>
      <div style="color:#8BA8CC;font-size:13px">Rules and policies change mid-episode. Agent must detect and adapt. Drift occurs at intervals with configurable probability, matching real-world schema changes.</div>
    </div>
    <div class="crisis-card" style="border-left:3px solid #A29BFE">
      <div style="color:#A29BFE;font-weight:700;margin-bottom:8px">📚 Curriculum Learning</div>
      <div style="color:#8BA8CC;font-size:13px">Start with difficulty=1 (2 crises, easy), scale to difficulty=5 (6 crises, max drift). Ensures non-zero reward early for stable RL convergence.</div>
    </div>
    <div class="crisis-card" style="border-left:3px solid #FF6B6B">
      <div style="color:#FF6B6B;font-weight:700;margin-bottom:8px">🛡 Anti-Hacking Safeguards</div>
      <div style="color:#8BA8CC;font-size:13px">No global state mutation. Hard step limits. Independent reward checks. Deterministic episode termination. Reward floor prevents degenerate zero-reward collapse.</div>
    </div>
  </div>

  <div class="section-label">Judging Alignment</div>
  <div style="display:flex;flex-wrap:wrap;gap:10px">
    <div class="analytic-pill">🏆 Theme #1: Multi-Agent Interactions</div>
    <div class="analytic-pill">🏆 Theme #3.2: Personalized Tasks</div>
    <div class="analytic-pill">🏆 Patronus: Schema/Policy Drift</div>
    <div class="analytic-pill">✅ Environment Innovation (40%)</div>
    <div class="analytic-pill">✅ Storytelling (30%)</div>
    <div class="analytic-pill">✅ Reward Improvement (20%)</div>
    <div class="analytic-pill">✅ Training Pipeline (10%)</div>
  </div>
</div>
""")

    return app


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        quiet=False,
        css=CSS,
        theme=gr.themes.Base(
            primary_hue="blue",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Space Grotesk"),
        ),
    )
