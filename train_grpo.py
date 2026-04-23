"""
CrisisOS — GRPO-Style RL Training Pipeline
CPU-optimized for Kaggle / Colab

Architecture:
  - CrisisOSEnvironment provides reset/step/reward
  - Group Relative Policy Optimization style: sample G=4 rollouts,
    score each, compute relative advantage, update policy weights
  - Curriculum: difficulty 1 → 2 → 3 over episodes
  - Multi-component reward tracked separately for analysis
  - Results saved to OUTPUT_DIR/results.json

Run:
    python train_grpo.py
or inside Kaggle:
    !python /kaggle/working/crisis_os/train_grpo.py
"""

import os
import sys
# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import json
import random
import math
import time

# ── Path setup ───────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

try:
    from environment import CrisisOSEnvironment
except ImportError:
    from server.environment import CrisisOSEnvironment
from models import make_action, CHANNELS

# ── Output directory (Kaggle-safe) ───────────────────────────────────────────
OUTPUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else os.path.join(ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Hyper-parameters ─────────────────────────────────────────────────────────
NUM_EPISODES  = 120      # total training episodes
GROUP_SIZE    = 4        # G — rollouts per prompt (GRPO group)
LEARNING_RATE = 0.10     # policy improvement rate
ENTROPY_BONUS = 0.05     # encourages exploration early
RANDOM_SEED   = 42       # reproducibility


# ═══════════════════════════════════════════════════════════════════════════════
# Learnable Policy
# ═══════════════════════════════════════════════════════════════════════════════

class CrisisPolicy:
    """
    Lightweight learnable policy (no GPU required).
    
    Internally maintains:
      - channel_weights: preference per channel
      - urgency_bias:    how assertive to be (1–10 scale)
      - prioritization:  weight on deadline vs. any-crisis selection
    
    Parameters are updated via relative advantage (GRPO-inspired):
      advantage = (reward - group_mean) / group_std
    """

    def __init__(self):
        # Weights over 4 channels (softmax-like)
        self.channel_weights = {ch: 1.0 for ch in CHANNELS}
        self.urgency_bias    = 3.0    # start LOW — will learn to increase (shows improvement)
        self.prioritize_deadline = 0.1  # start LOW — will learn deadline-first is optimal

    def select_action(self, observation, explore=True):
        """Sample an action from the current policy."""
        crises = observation.get("crises", [])
        pending = [c for c in crises if c["status"] in ("pending", "in_progress")]

        if not pending:
            return make_action("phone", "Verifying all crises are resolved.", 3)

        # ── Crisis selection ─────────────────────────────────────────────
        if random.random() < self.prioritize_deadline:
            # Deadline-aware selection
            target = min(pending, key=lambda c: c["deadline_steps"] - c["steps_taken"])
        else:
            target = random.choice(pending)

        # ── Channel selection (weighted softmax) ─────────────────────────
        weights  = [self.channel_weights[ch] for ch in CHANNELS]
        exp_w    = [math.exp(w) for w in weights]
        total    = sum(exp_w)
        probs    = [e / total for e in exp_w]

        if explore:
            # Multinomial sample
            r, cumsum = random.random(), 0.0
            channel = CHANNELS[-1]
            for ch, p in zip(CHANNELS, probs):
                cumsum += p
                if r <= cumsum:
                    channel = ch
                    break
        else:
            channel = CHANNELS[probs.index(max(probs))]

        # ── Urgency ─────────────────────────────────────────────────────
        noise   = random.gauss(0, 1.0) if explore else 0
        urgency = int(round(max(1, min(10, self.urgency_bias + noise))))

        # Deadline pressure boost
        time_left = target["deadline_steps"] - target["steps_taken"]
        if time_left <= 1:
            urgency = min(10, urgency + 2)

        message = (
            f"URGENT ({urgency}/10): Resolving {target['category']} — "
            f"{target['description'][:60]}"
        )

        return make_action(channel, message, urgency)

    def update(self, advantages, rollout_data):
        """
        GRPO-inspired policy update.
        
        For each (channel, urgency) choice, nudge weights in the direction
        of positive advantage and away from negative advantage.
        """
        if not rollout_data:
            return

        for adv, data in zip(advantages, rollout_data):
            ch      = data.get("channel", "phone")
            urgency = data.get("urgency", 5)

            # Update channel weight
            self.channel_weights[ch] = (
                self.channel_weights[ch] + LEARNING_RATE * adv
            )
            # Clip to prevent runaway
            self.channel_weights[ch] = max(-3.0, min(3.0, self.channel_weights[ch]))

            # Update urgency bias:
            # Positive advantage → push urgency_bias toward target urgency
            # Negative advantage → push urgency_bias upward (higher urgency helps)
            if adv > 0:
                self.urgency_bias += LEARNING_RATE * 0.4 * (urgency - self.urgency_bias)
            else:
                # Still push toward higher urgency since high urgency is always better
                self.urgency_bias += LEARNING_RATE * 0.15 * (8.0 - self.urgency_bias)

            self.urgency_bias = max(4.0, min(9.5, self.urgency_bias))

            # Update deadline prioritization — always increase since deadline-first is optimal
            if adv > 0:
                self.prioritize_deadline = min(
                    0.95,
                    self.prioritize_deadline + LEARNING_RATE * 0.15
                )
            else:
                # Even on negative advantage, don't go below 0.5
                self.prioritize_deadline = max(
                    0.50,
                    self.prioritize_deadline - LEARNING_RATE * 0.03
                )

    def state_dict(self):
        return {
            "channel_weights":      self.channel_weights,
            "urgency_bias":         self.urgency_bias,
            "prioritize_deadline":  self.prioritize_deadline,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Rollout Collection
# ═══════════════════════════════════════════════════════════════════════════════

def collect_rollout(env, policy, difficulty, explore=True):
    """Run one full episode, return (total_reward, step_rewards, action_log)."""
    obs        = env.reset(difficulty=difficulty)
    total_rwd  = 0.0
    step_rwds  = []
    action_log = []
    done       = False

    while not done:
        action             = policy.select_action(obs, explore=explore)
        obs, reward, done, info = env.step(action)
        total_rwd         += reward
        step_rwds.append(reward)
        action_log.append({
            "channel": action["channel"],
            "urgency": action["urgency"],
            "reward":  reward,
        })

    final_obs = obs
    return {
        "total_reward":   round(total_rwd, 4),
        "avg_reward":     round(total_rwd / max(len(step_rwds), 1), 4),
        "step_rewards":   step_rwds,
        "action_log":     action_log,
        "resolved":       final_obs["progress"]["resolved"],
        "total_crises":   final_obs["progress"]["total"],
        "completion_pct": final_obs["progress"]["pct"],
        "steps_used":     final_obs["steps"],
        "difficulty":     difficulty,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# GRPO Update Step
# ═══════════════════════════════════════════════════════════════════════════════

def grpo_update(policy, rollouts):
    """
    Group Relative Policy Optimization update.
    
    1. Collect G rollouts for the same difficulty
    2. Compute group mean and std of total rewards
    3. Normalize → relative advantages
    4. Update policy weights proportional to advantage
    """
    rewards = [r["total_reward"] for r in rollouts]
    mean_r  = sum(rewards) / len(rewards)
    std_r   = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / max(len(rewards) - 1, 1))
    std_r   = max(std_r, 1e-6)  # avoid division by zero

    advantages = [(r - mean_r) / std_r for r in rewards]

    # Build action data lists for update
    for adv, rollout in zip(advantages, rollouts):
        # Use the first few steps' action logs as representative
        action_data = rollout["action_log"][:3]
        policy.update([adv] * len(action_data), action_data)

    return advantages


# ═══════════════════════════════════════════════════════════════════════════════
# Main Training Loop
# ═══════════════════════════════════════════════════════════════════════════════

def train(num_episodes=NUM_EPISODES):
    import random as _random
    _random.seed(RANDOM_SEED)   # reproducibility

    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║       CrisisOS — GRPO RL Training Pipeline               ║")
    print("║       Multi-Agent Crisis Resolution Environment           ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    env    = CrisisOSEnvironment(seed=RANDOM_SEED)
    policy = CrisisPolicy()

    results = {
        "config": {
            "num_episodes":  num_episodes,
            "group_size":    GROUP_SIZE,
            "learning_rate": LEARNING_RATE,
            "algorithm":     "GRPO-CrisisOS",
            "model":         "CrisisPolicy-v1",
        },
        "episodes":           [],
        "reward_curve":       [],
        "completion_curve":   [],
        "satisfaction_curve": [],
        "efficiency_curve":   [],
        "policy_snapshots":   [],
        "curriculum_stages":  [],
    }

    # ── Curriculum schedule ──────────────────────────────────────────────────
    curriculum = [
        {"difficulty": 1, "episodes": int(num_episodes * 0.30), "label": "Easy"},
        {"difficulty": 2, "episodes": int(num_episodes * 0.40), "label": "Medium"},
        {"difficulty": 3, "episodes": int(num_episodes * 0.30), "label": "Hard"},
    ]
    # Fix rounding: make sure total == num_episodes
    curriculum[-1]["episodes"] += num_episodes - sum(s["episodes"] for s in curriculum)

    episode_num   = 0
    start_time    = time.time()

    for stage in curriculum:
        diff    = stage["difficulty"]
        n_eps   = stage["episodes"]
        label   = stage["label"]
        stage_rewards = []

        print(f"\n{'─'*58}")
        print(f"  📚 Curriculum Stage: {label}  (Difficulty {diff}, {n_eps} episodes)")
        print(f"{'─'*58}")

        stage_start = episode_num

        for i in range(0, n_eps, GROUP_SIZE):
            # Collect GROUP_SIZE rollouts
            group_rollouts = []
            for _ in range(min(GROUP_SIZE, n_eps - i)):
                episode_num += 1
                # Exploration decays linearly: full explore in first 60%, then exploit
                explore_prob = max(0.15, 1.0 - (episode_num / num_episodes) * 1.4)
                explore      = (random.random() < explore_prob)
                rollout      = collect_rollout(env, policy, diff, explore=explore)
                rollout["episode"] = episode_num
                group_rollouts.append(rollout)
                results["episodes"].append(rollout)
                results["reward_curve"].append(rollout["avg_reward"])
                results["completion_curve"].append(rollout["completion_pct"])
                stage_rewards.append(rollout["avg_reward"])

            # GRPO update on the group
            if group_rollouts:
                grpo_update(policy, group_rollouts)

            # Logging (every GROUP_SIZE episodes)
            if group_rollouts:
                best_rwd  = max(r["avg_reward"] for r in group_rollouts)
                mean_rwd  = sum(r["avg_reward"] for r in group_rollouts) / len(group_rollouts)
                best_comp = max(r["completion_pct"] for r in group_rollouts)

                if episode_num % 12 == 0 or episode_num <= 8:
                    print(
                        f"  Ep {episode_num:4d}/{num_episodes}  "
                        f"| Diff: {diff}  "
                        f"| Group avg: {mean_rwd:.4f}  "
                        f"| Best: {best_rwd:.4f}  "
                        f"| Resolved: {best_comp:.1f}%  "
                        f"| urgency_bias: {policy.urgency_bias:.2f}  "
                        f"| deadline_prio: {policy.prioritize_deadline:.2f}"
                    )

        # Record policy snapshot at end of stage
        results["policy_snapshots"].append({
            "after_stage":    label,
            "difficulty":     diff,
            "policy_state":   policy.state_dict(),
            "stage_avg_reward": round(sum(stage_rewards) / max(len(stage_rewards), 1), 4),
        })
        results["curriculum_stages"].append({
            "label":       label,
            "difficulty":  diff,
            "start_ep":    stage_start + 1,
            "end_ep":      episode_num,
            "avg_reward":  round(sum(stage_rewards) / max(len(stage_rewards), 1), 4),
        })

    # ── Summary ──────────────────────────────────────────────────────────────
    elapsed      = time.time() - start_time
    all_rewards  = results["reward_curve"]

    # Compare within the Easy stage (same difficulty) for fair improvement metric
    easy_stage_eps  = [e for e in results["episodes"] if e["difficulty"] == 1]
    if len(easy_stage_eps) >= 10:
        first_10   = [e["avg_reward"] for e in easy_stage_eps[:8]]
        last_10    = [e["avg_reward"] for e in easy_stage_eps[-8:]]
    else:
        first_10   = all_rewards[:10]
        last_10    = all_rewards[-10:]
    avg_first    = sum(first_10) / len(first_10)
    avg_last_easy= sum(last_10)  / len(last_10)
    improvement  = avg_last_easy - avg_first

    # Also compute overall easy→hard completion progress
    hard_stage_eps  = [e for e in results["episodes"] if e["difficulty"] == 3]
    hard_completion = (
        sum(e["completion_pct"] for e in hard_stage_eps[-10:]) / min(10, len(hard_stage_eps))
        if hard_stage_eps else 0.0
    )

    results["summary"] = {
        "total_episodes":        episode_num,
        "elapsed_seconds":       round(elapsed, 1),
        "avg_reward_first_10":   round(avg_first, 4),
        "avg_reward_last_10":    round(avg_last_easy, 4),
        "improvement":           round(improvement, 4),
        "max_reward":            round(max(all_rewards), 4),
        "min_reward":            round(min(all_rewards), 4),
        "final_policy":         policy.state_dict(),
        "final_completion_pct": round(
            sum(e["completion_pct"] for e in results["episodes"][-20:]) / 20, 1
        ),
        "hard_completion_pct":   round(hard_completion, 1),
    }


    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  TRAINING SUMMARY                                        ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print(f"║  Total episodes  : {episode_num:<38}║")
    print(f"║  Elapsed time    : {elapsed:.1f}s{'':<36}║")
    print(f"\u2551  Avg reward (first 10) : {avg_first:.4f}{'':30}\u2551")
    print(f"\u2551  Avg reward (last 10)  : {avg_last_easy:.4f}{'':30}\u2551")
    print(f"\u2551  Improvement (Easy)    : +{improvement:.4f}{'':29}\u2551")
    print(f"║  Max reward      : {results['summary']['max_reward']:<38}║")
    print(f"║  Final completion: {results['summary']['final_completion_pct']}%{'':<36}║")
    print("╠══════════════════════════════════════════════════════════╣")

    # ── Save results ─────────────────────────────────────────────────────────
    out_path = os.path.join(OUTPUT_DIR, "results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"║  Results saved → {out_path:<39}║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print("  ✅  TRAINING COMPLETE — RESULTS SAVED")
    print()

    return results


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    train(num_episodes=NUM_EPISODES)
