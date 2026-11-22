"""PPO trajectories from the unchanged mixed-task ROOT execution loop."""

from __future__ import annotations

import numpy as np

REWARD_MODE = "best_progress_delta"


def phase_reward(best_before: int, after: int, target: int) -> float:
    """Pay 0.8 for new best progress and 0.2 for the first completion."""
    progress = max(0, min(after, target) - min(best_before, target)) / target
    return 0.8 * progress + 0.2 * (best_before < target <= after)


class PhaseTrajectories:
    def __init__(self, reward_mode: str = REWARD_MODE) -> None:
        self.phases: dict[str, dict] = {}
        self.reward_mode = reward_mode

    def append(self, phase: str, transition: dict, condition: dict,
               reset: bool, before: int, after: int) -> None:
        group = self.phases.setdefault(phase, {
            "rows": [], "condition": condition, "segments": [], "resets": [],
            "best_count": before,
        })
        # Keep reward credit across recurrent resets/retries, independently per phase.
        best_before = max(group["best_count"], before)
        target = int(condition["target_count"])
        reward = (float(best_before < target <= after) if self.reward_mode == "completion"
                  else phase_reward(best_before, after, target))
        group["best_count"] = max(best_before, after)
        index = len(group["rows"])
        if reset:
            group["resets"].append(index)
        row = dict(transition)
        sampled = row.pop("policy_condition", None)
        if sampled is not None:
            group["segments"].append({"start": index, "policy_condition": sampled})
        row["reward"] = np.asarray(reward, dtype=np.float32)
        group["rows"].append(row)

    def results(self, episode_index: int, task: str) -> list[dict]:
        results = []
        for phase, group in self.phases.items():
            rows = group["rows"]
            trajectory = {
                key: np.stack([row[key] for row in rows])
                for key in rows[0] if key not in {"task_index", "head_index"}
            }
            trajectory.update(
                task_index=0,
                head_index=int(rows[0]["head_index"]),
                policy_condition=group["condition"],
                policy_condition_segments=group["segments"],
                recurrent_reset_steps=group["resets"],
                action_profile="jarvis_low_level",
            )
            results.append({
                "phase": phase, "task_id": task, "episode_index": episode_index,
                "episode_score": float(trajectory["reward"].sum()),
                "start_vpt_state_path": "", "trajectory": trajectory,
            })
        return results
