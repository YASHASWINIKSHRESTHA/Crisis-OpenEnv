# 🏁 CrisisOS — Master Submission Checklist

Complete this checklist **in order** before submission day.

---

## 🔴 PHASE 1 — Environment & Core Scripts (COMPULSORY)

### ✅ Environment Compliance
- [ ] `environment.py` — `reset()` works without errors
- [ ] `environment.py` — `step(action)` returns `(obs, reward, done, info)`
- [ ] Observation dict contains: `crises`, `steps`, `progress`, `policy_drifts`
- [ ] Reward is in range `[0.0, 1.0]`
- [ ] Termination condition fires (all resolved OR max steps)
- [ ] Import path fixed: `from environment import CrisisOSEnvironment` ✅ (done)

**Test this now:**
```bash
cd "c:\Users\YASHASWINI\Downloads\files (10)"
python -c "
from environment import CrisisOSEnvironment
env = CrisisOSEnvironment()
obs = env.reset(difficulty=1)
print('reset() OK:', obs['progress'])
action = {'channel': 'phone', 'message': 'Hello', 'urgency': 7}
obs, reward, done, info = env.step(action)
print('step() OK: reward =', reward)
print('ALL ENVIRONMENT CHECKS PASSED')
"
```

### ✅ GRPO Training Script (train_grpo.py)
- [ ] Import bug fixed (`from environment import ...`) ✅ (done)
- [ ] Runs for 120 episodes (not 30)
- [ ] `results.json` shows `"num_episodes": 120`
- [ ] `results.json` shows `"elapsed_seconds": > 0` (not 0.0)
- [ ] `results.json` shows positive `per_stage_improvement` for at least one stage
- [ ] `results.json` shows positive `difficulty_normalized_improvement`
- [ ] Reward is printed every 12 episodes

**Run this now:**
```bash
cd "c:\Users\YASHASWINI\Downloads\files (10)"
python train_grpo.py
```
Expected: ~2-5 minutes. Check `outputs/results.json` when done.

### ✅ TRL Training Script (train_trl_grpo.py)
- [ ] `requirements_trl.txt` installed
- [ ] HuggingFace token set in environment
- [ ] Script imports without errors
- [ ] GRPOTrainer initializes with Qwen2.5-0.5B-Instruct
- [ ] At least 1 training step completes with non-zero reward
- [ ] `outputs/trl_results.json` is created

**Install dependencies first:**
```powershell
pip install -r requirements_trl.txt
```

**Set your HF token (free at https://huggingface.co/settings/tokens):**
```powershell
$env:HF_TOKEN = "hf_your_token_here"
```

**Run TRL training:**
```bash
python train_trl_grpo.py
```
⏳ Expected: 20-40 minutes on CPU.

---

## 🟡 PHASE 2 — Gradio Demo UI

### ✅ demo_ui.py
- [ ] `python demo_ui.py` starts without errors
- [ ] Opens at `http://localhost:7860`
- [ ] Shows crisis cards with status (pending/in_progress/resolved)
- [ ] Action submission works (channel + message + urgency)
- [ ] Reward is displayed after each step
- [ ] Policy drift events appear in the UI
- [ ] All 3 difficulty levels are selectable

**Run:**
```bash
python demo_ui.py
```

---

## 🟢 PHASE 3 — Blog / HuggingFace README (COMPULSORY)

### ✅ README.md Blog Post
- [ ] `README.md` exists in project root ✅ (done)
- [ ] Contains: Problem statement
- [ ] Contains: Architecture diagram
- [ ] Contains: Reward component breakdown table
- [ ] Contains: Training results table
- [ ] Contains: How-to-run instructions
- [ ] Contains: Reproducibility section (Kaggle)

**Upload to HuggingFace:**
1. Go to: https://huggingface.co/new-space
2. Name: `CrisisOS`
3. SDK: Gradio | Hardware: CPU Basic (free)
4. Upload ALL these files:
   - `environment.py`
   - `models.py`
   - `demo_ui.py`
   - `train_grpo.py`
   - `train_trl_grpo.py`
   - `requirements.txt`
   - `requirements_trl.txt`
   - `README.md`
   - `results.json` (the 120-episode one)
5. Verify the Space loads and the demo works
6. The README.md BECOMES your HuggingFace blog automatically ✅

---

## 🔵 PHASE 4 — YouTube Video (HARD REQUIREMENT)

### What to record:
A 3-5 minute screen recording showing:

1. **[0:00-0:30]** Open `README.md` or HuggingFace Space — briefly explain the problem
2. **[0:30-1:30]** Run `python train_grpo.py` in terminal — show it printing episodes and rewards going up
3. **[1:30-2:30]** Open `demo_ui.py` in browser — demo resolving crises (show policy drift happening)
4. **[2:30-3:30]** Open `results.json` — show `per_stage_improvement` values are positive
5. **[3:30-4:00]** Show the HuggingFace Space URL working

### How to record on Windows:
- **Built-in**: Press `Win + G` → Xbox Game Bar → Start Recording
- **Free tool**: [OBS Studio](https://obsproject.com) (download free)
- **Browser**: Use Loom (loom.com) for instant YouTube upload

### YouTube upload steps:
1. Go to youtube.com → Click `+` → Upload Video
2. Title: `CrisisOS — Multi-Agent Crisis Resolution RL (META Hackathon)`
3. Description: Paste the content from README.md Section 1 (Problem Statement)
4. Visibility: **Public** (required for judging)
5. Copy the YouTube URL → add it to your submission form

---

## 🔴 PHASE 5 — Submission Zip

### ✅ Final Submission Package
- [ ] All Python files included
- [ ] `requirements.txt` and `requirements_trl.txt` included
- [ ] `README.md` included
- [ ] `results.json` (120-episode run) included
- [ ] No `__pycache__`, `.git`, or large model files included

**Generate zip:**
```powershell
# Windows PowerShell — run from parent directory
$source = "c:\Users\YASHASWINI\Downloads\files (10)"
$dest   = "c:\Users\YASHASWINI\Downloads\crisis_os_final.zip"
Compress-Archive -Path "$source\*" -DestinationPath $dest -Force
Write-Host "Zip created: $dest"
```

---

## 🚦 FINAL GO/NO-GO CHECKLIST

Before submitting, ALL of these must be TRUE:

| Check | Status |
|---|---|
| `python train_grpo.py` completes 120 episodes | ⬜ |
| `results.json → "num_episodes": 120` | ⬜ |
| `results.json → "elapsed_seconds" > 0` | ⬜ |
| `results.json → per_stage_improvement` shows ≥1 positive value | ⬜ |
| `python train_trl_grpo.py` imports TRL without crash | ⬜ |
| `python demo_ui.py` opens Gradio at localhost:7860 | ⬜ |
| HuggingFace Space URL is live and working | ⬜ |
| YouTube video is public and link is in submission | ⬜ |
| Submission zip is under size limit | ⬜ |

---

## 🆘 Common Errors & Fixes

| Error | Fix |
|---|---|
| `ModuleNotFoundError: environment` | Run from the project root directory |
| `ModuleNotFoundError: trl` | `pip install -r requirements_trl.txt` |
| `401 Unauthorized` (HuggingFace) | Set `$env:HF_TOKEN = "hf_..."` in PowerShell |
| `OutOfMemoryError` on CPU | Reduce `NUM_STEPS=5` in `train_trl_grpo.py` |
| Gradio won't open | Check port 7860 not in use; try `demo_ui.py --server-port 7861` |
| `results.json` not updating | Check `outputs/` folder, not root directory |

---

*CrisisOS — META Hackathon 2025 | May this checklist carry you to the finals! 🏆*
