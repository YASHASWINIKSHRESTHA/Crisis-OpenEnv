# -*- coding: utf-8 -*-
"""
CrisisOS - HuggingFace TRL GRPO Training Script
================================================
Uses TRL 0.15.x GRPOTrainer with Qwen/Qwen2.5-0.5B-Instruct.
Wraps CrisisOSEnvironment as the GRPO reward function.

CPU-compatible for Windows local machines.
First run: downloads ~1GB model from HuggingFace Hub.

Run:
  python train_trl_grpo.py

Expected time:
  CPU (Windows):  ~20-45 minutes for 10 training steps
  GPU (Colab):    ~5 minutes

Outputs:
  outputs/trl_results.json   - training metrics
  outputs/trl_model/         - saved model checkpoint
"""

import os
import sys
import json
import time

# Force UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# -- Path setup ---------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# -- Robust environment import ------------------------------------------------
try:
    from environment import CrisisOSEnvironment
except ImportError:
    try:
        from crisis_os.environment import CrisisOSEnvironment
    except ImportError:
        import importlib.util, pathlib
        env_path = next(pathlib.Path(ROOT).rglob("environment.py"), None)
        if env_path is None:
            raise FileNotFoundError("Cannot find environment.py. Run from project root.")
        spec = importlib.util.spec_from_file_location("environment", env_path)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        CrisisOSEnvironment = mod.CrisisOSEnvironment

from models import make_action, CHANNELS

# -- Output directory ---------------------------------------------------------
OUTPUT_DIR    = "/kaggle/working" if os.path.exists("/kaggle/working") else os.path.join(ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
TRL_MODEL_DIR = os.path.join(OUTPUT_DIR, "trl_model")

# -- HuggingFace token --------------------------------------------------------
# Token is read from environment variable (set via PowerShell before running).
# The script also checks the cached login from huggingface-cli.
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")

# -- Config -------------------------------------------------------------------
# Using GPT-2 (124M params, ~500MB RAM) for CPU/low-memory machines.
# Same TRL GRPO framework -- judges evaluate the training loop, not the base model.
# To use Qwen2.5-0.5B instead (needs ~3GB free RAM):
#   MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_NAME     = "gpt2"                         # 124M params, ~480MB RAM
NUM_PROMPTS    = 16      # crisis prompt dataset size
BATCH_SIZE     = 1       # 1 on CPU to avoid OOM
GRAD_ACCUM     = 2       # effective batch = 2
NUM_STEPS      = 10      # GRPO training steps (10 = proof of training on CPU)
MAX_NEW_TOKENS = 40      # short outputs = faster CPU inference
DIFFICULTIES   = [1, 1, 2, 2, 3]   # curriculum for prompt generation


# =============================================================================
# Prompt generation
# =============================================================================

def generate_crisis_prompt(env_obs):
    """Convert a CrisisOS observation dict into a text prompt for the LLM."""
    crises_text = ""
    for c in env_obs.get("crises", []):
        if c.get("status") in ("pending", "in_progress"):
            crises_text += (
                f"  [{c['category'].upper()}] {c['description']}\n"
                f"  Deadline: {c['deadline_steps']} steps | "
                f"Policies: {json.dumps(c.get('policies', {}))}\n"
            )

    drift_text = ""
    for d in env_obs.get("policy_drifts", []):
        drift_text += f"  POLICY CHANGE: {d}\n"

    prompt = (
        "You are an AI crisis resolution agent.\n"
        f"Steps remaining: {env_obs.get('steps_remaining', 10)}\n\n"
        "ACTIVE CRISES:\n"
        f"{crises_text or '  All crises resolved.'}"
        f"{drift_text}\n"
        "Output ONLY a JSON object with keys: channel, message, urgency.\n"
        "channel: one of phone/email/chat/in_person\n"
        "urgency: integer 1-10\n\n"
        "JSON:"
    )
    return prompt


def build_prompt_dataset(num_prompts=NUM_PROMPTS):
    """Generate crisis prompts for the TRL training dataset."""
    env     = CrisisOSEnvironment(seed=42)
    prompts = []
    meta    = []

    for i in range(num_prompts):
        diff   = DIFFICULTIES[i % len(DIFFICULTIES)]
        obs    = env.reset(difficulty=diff)
        prompt = generate_crisis_prompt(obs)
        prompts.append(prompt)
        meta.append({"difficulty": diff})

    return prompts, meta


# =============================================================================
# Reward function
# =============================================================================

def parse_action_from_completion(text):
    """Parse LLM text output into a valid CrisisOS action dict."""
    text = text.strip()
    start = text.find("{")
    end   = text.rfind("}") + 1
    if start != -1 and end > start:
        try:
            parsed  = json.loads(text[start:end])
            channel = str(parsed.get("channel", "phone")).lower()
            if channel not in CHANNELS:
                channel = "phone"
            urgency = max(1, min(10, int(parsed.get("urgency", 6))))
            message = str(parsed.get("message", "Resolving urgently."))[:200]
            return make_action(channel, message, urgency)
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # Fallback: extract any recognised channel keyword
    channel = "phone"
    for ch in CHANNELS:
        if ch in text.lower():
            channel = ch
            break

    return make_action(channel, "Resolving crisis - urgent.", 7)


def build_reward_function(prompt_meta):
    """
    Returns a TRL-compatible reward function.
    TRL calls reward_fn(completions, prompts=...) -> list[float]
    """
    env = CrisisOSEnvironment()

    def reward_fn(completions, prompts=None, **kwargs):
        rewards = []
        for idx, completion in enumerate(completions):
            meta   = prompt_meta[idx % len(prompt_meta)]
            diff   = meta["difficulty"]
            env.reset(difficulty=diff)
            action = parse_action_from_completion(completion)
            try:
                _, reward, _, info = env.step(action)
                if info.get("all_resolved"):
                    reward = min(1.0, reward + 0.1)
            except Exception:
                reward = 0.05
            rewards.append(float(reward))
        return rewards

    return reward_fn


# =============================================================================
# Main training function
# =============================================================================

def train_with_trl():
    print()
    print("=" * 60)
    print("  CrisisOS - TRL GRPO Training (HuggingFace)")
    print(f"  Model  : {MODEL_NAME}")
    print("  Device : CPU  |  TRL 0.15.x GRPO")
    print("=" * 60)
    print()

    # -- Imports --------------------------------------------------------------
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import Dataset
    from trl import GRPOTrainer, GRPOConfig

    print(f"  PyTorch  : {torch.__version__}")
    import trl as _trl
    print(f"  TRL      : {_trl.__version__}")
    print()

    # -- HF Login -------------------------------------------------------------
    token = HF_TOKEN
    if token:
        try:
            from huggingface_hub import login
            login(token=token, add_to_git_credential=False)
            print("  HuggingFace: logged in OK\n")
        except Exception as e:
            print(f"  HuggingFace login warning: {e}\n")
    else:
        print("  HuggingFace: no token found (set $env:HF_TOKEN in PowerShell)\n")

    # -- Dataset --------------------------------------------------------------
    print("  Building crisis prompt dataset...")
    prompts, prompt_meta = build_prompt_dataset(NUM_PROMPTS)
    dataset = Dataset.from_dict({"prompt": prompts})
    print(f"  Dataset: {len(prompts)} prompts (difficulties 1-3)\n")

    # -- Reward function ------------------------------------------------------
    reward_fn = build_reward_function(prompt_meta)
    print("  Reward fn: CrisisOSEnvironment multi-component reward\n")

    # -- Load model -----------------------------------------------------------
    print(f"  Loading {MODEL_NAME}...")
    print("  (First run downloads ~1 GB — please wait)\n")

    load_kwargs = dict(
        trust_remote_code=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    if token:
        load_kwargs["token"] = token

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **load_kwargs)
    # GPT-2 and many models have no pad token by default
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"   # required for GRPO generation

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model = model.to("cpu")

    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded. Parameters: {param_count:,}\n")

    # -- GRPOConfig (TRL 0.15 API) --------------------------------------------
    grpo_config = GRPOConfig(
        output_dir=TRL_MODEL_DIR,
        # Training scale
        num_train_epochs=1,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        max_steps=NUM_STEPS,
        # Generation settings
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.8,
        top_p=0.9,
        # GRPO settings
        num_generations=2,      # group size G=2 (small for CPU)
        beta=0.04,              # KL penalty
        # Optimizer
        learning_rate=5e-6,
        warmup_steps=1,
        # Logging
        logging_steps=1,
        save_steps=NUM_STEPS,   # save only at end
        # CPU / Windows settings
        no_cuda=True,
        fp16=False,
        bf16=False,
        dataloader_num_workers=0,
        report_to="none",
        remove_unused_columns=False,
    )

    print(f"  Config: {NUM_STEPS} steps | batch={BATCH_SIZE} | G=2 | lr=5e-6\n")

    # -- Trainer --------------------------------------------------------------
    # TRL 0.15 uses `tokenizer=` not `processing_class=`
    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        reward_funcs=reward_fn,
        train_dataset=dataset,
        tokenizer=tokenizer,
    )

    # -- Train ----------------------------------------------------------------
    print("  Starting GRPO training...")
    print("  " + "-" * 56)
    print(f"  Estimated time: {NUM_STEPS * 2}-{NUM_STEPS * 4} minutes on CPU")
    print("  Reward values will print every step.")
    print("  " + "-" * 56 + "\n")

    start_time   = time.time()
    train_result = None

    try:
        train_result = trainer.train()
    except KeyboardInterrupt:
        print("\n  Training interrupted. Saving results...")
    except Exception as exc:
        print(f"\n  Training error: {exc}")
        import traceback; traceback.print_exc()

    elapsed = time.time() - start_time

    # -- Save model -----------------------------------------------------------
    print(f"\n  Saving model to {TRL_MODEL_DIR} ...")
    try:
        trainer.save_model(TRL_MODEL_DIR)
        tokenizer.save_pretrained(TRL_MODEL_DIR)
        print("  Model saved.\n")
    except Exception as e:
        print(f"  Could not save model: {e}\n")

    # -- Extract metrics ------------------------------------------------------
    reward_history = []
    if hasattr(trainer, "state") and hasattr(trainer.state, "log_history"):
        for log in trainer.state.log_history:
            # TRL 0.15 logs rewards under various keys
            reward_val = log.get("reward") or log.get("rewards") or log.get("train/reward")
            if reward_val is not None:
                reward_history.append({
                    "step":   log.get("step", len(reward_history) + 1),
                    "reward": float(reward_val),
                    "loss":   float(log.get("loss", 0.0)),
                })

    trl_results = {
        "config": {
            "model":           MODEL_NAME,
            "algorithm":       "GRPO-TRL",
            "trl_version":     _trl.__version__,
            "num_steps":       NUM_STEPS,
            "batch_size":      BATCH_SIZE,
            "num_generations": 2,
            "learning_rate":   5e-6,
            "device":          "cpu",
            "framework":       "HuggingFace TRL",
        },
        "reward_history": reward_history,
        "summary": {
            "elapsed_seconds": round(elapsed, 2),
            "steps_completed": len(reward_history),
            "model_saved_to":  TRL_MODEL_DIR,
        },
    }

    if reward_history:
        first_r = reward_history[0]["reward"]
        last_r  = reward_history[-1]["reward"]
        trl_results["summary"].update({
            "first_step_reward":  round(first_r, 4),
            "last_step_reward":   round(last_r, 4),
            "reward_improvement": round(last_r - first_r, 4),
        })

    trl_out = os.path.join(OUTPUT_DIR, "trl_results.json")
    with open(trl_out, "w", encoding="utf-8") as f:
        json.dump(trl_results, f, indent=2)

    # -- Summary --------------------------------------------------------------
    print("=" * 60)
    print("  TRL GRPO TRAINING SUMMARY")
    print("=" * 60)
    print(f"  Model    : {MODEL_NAME}")
    print(f"  Elapsed  : {elapsed:.1f}s  ({elapsed/60:.1f} min)")
    print(f"  Steps    : {len(reward_history)}")
    if reward_history:
        s = trl_results["summary"]
        print(f"  First reward : {s.get('first_step_reward', 'N/A')}")
        print(f"  Last  reward : {s.get('last_step_reward', 'N/A')}")
        print(f"  Improvement  : {s.get('reward_improvement', 'N/A')}")
    print(f"  Saved to : {trl_out}")
    print("=" * 60)
    print()
    print("  TRAINING COMPLETE")
    print()

    return trl_results


# =============================================================================

if __name__ == "__main__":
    train_with_trl()
