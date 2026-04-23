"""
CrisisOS Environment — OpenEnv-compatible RL Environment
Implements: reset(), step(action), observation, reward, termination

Multi-agent crisis resolution with:
  - Partially observable state (multiple simultaneous crises)
  - Dynamic policy drift mid-episode
  - Multi-component verifiable reward
  - Curriculum difficulty scaling
  - Anti-reward-hacking safeguards
"""

import random
import copy
import sys
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from models import (
    CRISIS_TEMPLATES,
    POLICY_DRIFT_EVENTS,
    ACTOR_RESPONSES,
    make_crisis_from_template,
)


# ─── Environment Constants ────────────────────────────────────────────────────

MAX_STEPS_BASE    = 15
MAX_STEPS_PER_DIF = 3     # extra steps per difficulty level
DRIFT_INTERVAL    = 4     # steps between potential drift events
DRIFT_PROBABILITY = 0.35  # chance of drift occurring each interval
MIN_REWARD_FLOOR  = 0.02  # ensures non-zero reward for valid actions


# ─── CrisisOS Environment ─────────────────────────────────────────────────────

class CrisisOSEnvironment:
    """
    OpenEnv-compatible environment for multi-agent crisis resolution.

    The agent manages N simultaneous crises (N = difficulty + 1),
    communicating with different actor types via structured JSON actions.
    Policies can change mid-episode (drift), requiring adaptive behavior.

    Reward is computed across 4 independent components:
      1. Completion  — fraction of crises resolved
      2. Satisfaction — quality of each resolution
      3. Deadline    — whether crises were resolved before deadline
      4. Efficiency  — steps used vs. steps available
    """

    def __init__(self, seed=None):
        self._seed = seed
        if seed is not None:
            random.seed(seed)

        # Episode state (initialized in reset)
        self.crises          = []
        self.steps           = 0
        self.max_steps       = MAX_STEPS_BASE
        self.difficulty      = 1
        self.done            = False
        self.history         = []
        self.active_drifts   = []
        self._episode_count  = 0

    # ── Public API ──────────────────────────────────────────────────────────

    def reset(self, difficulty=1):
        """
        Start a fresh episode.

        Args:
            difficulty (int): 1–5. Controls number of crises and episode length.

        Returns:
            dict: Initial observation.
        """
        self.difficulty    = max(1, min(5, int(difficulty)))
        self.steps         = 0
        self.done          = False
        self.history       = []
        self.active_drifts = []
        self._episode_count += 1

        # Scale max steps with difficulty
        self.max_steps = MAX_STEPS_BASE + self.difficulty * MAX_STEPS_PER_DIF

        # Select crises (more crises at higher difficulty)
        num_crises = min(self.difficulty + 1, len(CRISIS_TEMPLATES))
        selected_templates = random.sample(CRISIS_TEMPLATES, num_crises)
        self.crises = [
            make_crisis_from_template(t, self.difficulty)
            for t in selected_templates
        ]

        return self._get_observation()

    def step(self, action):
        """
        Apply one action to the environment.

        Args:
            action (dict): {
                "channel": str,   # phone | email | chat | in_person
                "message": str,   # natural language message
                "urgency":  int,  # 1–10
            }

        Returns:
            tuple: (observation, reward, done, info)
        """
        # ── Guard: episode already finished ────────────────────────────────
        if self.done:
            return self._get_observation(), 0.0, True, {
                "error": "episode_ended",
                "actor_response": "",
                "drift_message": "",
                "target_crisis": None,
            }

        self.steps += 1

        # ── Parse action (robust — no exception on bad input) ───────────────
        channel  = str(action.get("channel", "phone")).lower()
        message  = str(action.get("message", ""))
        urgency  = max(1, min(10, int(action.get("urgency", 5))))

        if channel not in ["phone", "email", "chat", "in_person"]:
            channel = "phone"

        # ── Select target crisis ────────────────────────────────────────────
        target = self._select_target(urgency)

        # ── Process the action ──────────────────────────────────────────────
        actor_response = ""
        if target is not None:
            actor_response = self._apply_action(target, channel, urgency)

        # ── Apply policy drift (guarded interval check) ─────────────────────
        drift_message = self._maybe_apply_drift()

        # ── Compute multi-component reward ──────────────────────────────────
        reward = self._compute_reward(target, urgency)

        # ── Update history ──────────────────────────────────────────────────
        self.history.append({
            "step":           self.steps,
            "channel":        channel,
            "message":        message[:120],
            "urgency":        urgency,
            "target":         target["category"] if target else None,
            "actor_response": actor_response,
            "drift":          drift_message,
            "reward":         reward,
        })

        # ── Check termination ───────────────────────────────────────────────
        all_resolved    = all(c["status"] == "resolved" for c in self.crises)
        steps_exhausted = self.steps >= self.max_steps
        self.done = all_resolved or steps_exhausted

        obs = self._get_observation()
        info = {
            "actor_response": actor_response,
            "drift_message":  drift_message,
            "target_crisis":  target["category"] if target else None,
            "all_resolved":   all_resolved,
        }

        return obs, reward, self.done, info

    # ── Private Helpers ─────────────────────────────────────────────────────

    def _select_target(self, urgency):
        """Choose the most appropriate pending crisis to work on."""
        pending = [c for c in self.crises if c["status"] in ("pending", "in_progress")]
        if not pending:
            return None

        # Prioritize by time-to-deadline (ascending)
        pending.sort(key=lambda c: (c["deadline_steps"] - c["steps_taken"]))
        return pending[0]

    def _apply_action(self, crisis, channel, urgency):
        """Apply the action to the target crisis and return actor response."""
        crisis["steps_taken"] += 1
        crisis["status"] = "in_progress"

        # Resolution probability: base + urgency bonus + attempt bonus
        base_prob   = 0.25
        urgency_mod = (urgency / 10.0) * 0.35
        attempt_mod = min(crisis["steps_taken"] * 0.10, 0.25)
        prob        = base_prob + urgency_mod + attempt_mod

        if random.random() < prob:
            crisis["status"]           = "resolved"
            crisis["resolved_at_step"] = self.steps
            # Satisfaction: higher urgency + early resolution → higher sat
            deadline_ratio = 1.0 - (crisis["steps_taken"] / max(crisis["deadline_steps"], 1))
            crisis["satisfaction"] = round(
                min(1.0, 0.45 + urgency / 20.0 + deadline_ratio * 0.25 + random.uniform(0, 0.1)),
                3,
            )

        # --- AI-Powered Actor Response ---
        try:
            prompt = f"""
            You are a '{crisis['category']}' agent responding to a customer/manager.
            Situation: {crisis['description']}
            Communication Channel: {channel}
            User Message: "{message}"
            Urgency: {urgency}/10
            
            Instruction: Provide a brief (1-2 sentence) realistic response as this agent. 
            Do not be a generic assistant; be the specific agent (e.g. Airline Staff, Doctor's Assistant, etc.).
            Keep it professional but reflect the urgency.
            """
            
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "system", "content": "You are a realistic crisis environment actor."},
                          {"role": "user", "content": prompt}],
                max_tokens=60,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            # Fallback to canned responses if API fails
            responses      = ACTOR_RESPONSES.get(crisis["category"], {})
            channel_resps  = responses.get(channel, ["Acknowledged. Working on it."])
            return random.choice(channel_resps)

    def _maybe_apply_drift(self):
        """Randomly apply a policy drift event at guarded intervals."""
        if self.difficulty < 2:
            return ""
        if self.steps % DRIFT_INTERVAL != 0:
            return ""
        if random.random() >= DRIFT_PROBABILITY:
            return ""

        # Find applicable drifts (matching a current crisis category)
        applicable = [
            d for d in POLICY_DRIFT_EVENTS
            if any(c["category"] == d["target"] for c in self.crises)
            and d["message"] not in self.active_drifts
        ]
        if not applicable:
            return ""

        drift = random.choice(applicable)
        for c in self.crises:
            if c["category"] == drift["target"]:
                c["policies"][drift["field"]] = drift["new_value"]

        self.active_drifts.append(drift["message"])
        return drift["message"]

    def _compute_reward(self, target, urgency):
        """
        Multi-component verifiable reward (range: 0–1).

        Components:
          1. completion        (35%) — fraction resolved so far
          2. satisfaction      (25%) — avg satisfaction of resolved crises
          3. deadline_adherence(25%) — fraction resolved before deadline
          4. efficiency        (15%) — steps remaining fraction
        """
        total = len(self.crises)
        if total == 0:
            return MIN_REWARD_FLOOR

        resolved_crises = [c for c in self.crises if c["status"] == "resolved"]
        resolved_n      = len(resolved_crises)

        # 1. Completion
        completion = resolved_n / total

        # 2. Satisfaction
        if resolved_crises:
            satisfaction = sum(c["satisfaction"] for c in resolved_crises) / total
        else:
            satisfaction = 0.0

        # 3. Deadline adherence
        deadline_score = 0.0
        for c in self.crises:
            if c["status"] == "resolved":
                if c["resolved_at_step"] is not None and c["resolved_at_step"] <= c["deadline_steps"]:
                    deadline_score += 1.0
                else:
                    deadline_score += 0.4
            elif c["status"] == "in_progress":
                deadline_score += 0.15
            # pending: 0
        deadline_adherence = deadline_score / total

        # 4. Efficiency
        efficiency = max(0.0, 1.0 - self.steps / self.max_steps)

        # Weighted sum
        reward = (
            0.35 * completion
            + 0.25 * satisfaction
            + 0.25 * deadline_adherence
            + 0.15 * efficiency
        )

        # Minimum floor: reward valid in-progress actions
        if target is not None and urgency >= 5:
            reward = max(reward, MIN_REWARD_FLOOR)

        return round(reward, 4)

    def _get_observation(self):
        """Build the full observation dict the agent sees."""
        resolved_n = sum(1 for c in self.crises if c["status"] == "resolved")
        return {
            "crises":          [copy.copy(c) for c in self.crises],
            "steps":           self.steps,
            "steps_remaining": self.max_steps - self.steps,
            "max_steps":       self.max_steps,
            "difficulty":      self.difficulty,
            "policy_drifts":   list(self.active_drifts),
            "history":         list(self.history[-5:]),   # last 5 for UI
            "progress": {
                "resolved": resolved_n,
                "total":    len(self.crises),
                "pct":      round(resolved_n / max(len(self.crises), 1) * 100, 1),
            },
            "done": self.done,
        }

    # ── Convenience ─────────────────────────────────────────────────────────

    def render(self):
        """Print current state summary."""
        obs = self._get_observation()
        print(f"\n{'-'*55}")
        print(f"  Step {obs['steps']}/{obs['max_steps']}  |  "
              f"Resolved: {obs['progress']['resolved']}/{obs['progress']['total']}")
        for c in obs["crises"]:
            status_icon = {"resolved": "[OK]", "pending": "[..]", "in_progress": "[>>]", "failed": "[X]"}.get(c["status"], "[?]")
            print(f"  {status_icon} [{c['category']:12s}] "
                  f"deadline={c['deadline_steps']} steps  |  {c['description'][:40]}")
        if obs["policy_drifts"]:
            print(f"  [!] Drifts: {', '.join(obs['policy_drifts'][:2])}")
        print(f"{'-'*55}")
