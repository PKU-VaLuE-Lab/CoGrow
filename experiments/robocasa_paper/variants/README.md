# RoboCasa training protocols

The [shared launcher](../../../run.py) selects the training stages and the evaluation checkpoint from the task and method. Follow the [RoboCasa installation guide](../README.md#installation) and run commands from the repository root.

```sh
python run.py --env robocasa --task OpenDrawer --output runs/drawer
```

This run produces `initial`, `intermediate` and `final` checkpoints under `runs/drawer/train/`, then writes `runs/drawer/evaluate/evaluation.json`. To preview other protocols without starting a simulator, add `--dry-run`.

```sh
python run.py --env robocasa --task OpenMicrowave --dry-run
python run.py --env robocasa --task TurnOffStove --method ppo-prior --dry-run
```

| Task and method | Training sequence |
| --- | --- |
| OpenMicrowave · CoGrow | Start from scratch with the [microwave protocol](microwave/protocol.json). At step 196,608, restart the four native environments and reseed the sampler while preserving the actor and Adam state. |
| TurnOffStove · CoGrow | Start from scratch with the [stove protocol](stove/protocol.json). The planner receives contact and knob-turn evidence. |
| TurnOffStove · PPO prior | The [fixed-prior protocol](stove_prior/protocol.json) retains the initial reward and the same reachable knob-off interval. |
| OpenDrawer and TurnOnStove · CoGrow | Continue from checkpoints at steps 196,608 and 393,216. The second continuation restores the intermediate policy, optimizer, reward settings, focus and planner memory. |
| Remaining task–method pairs | Continue once from the initial checkpoint at step 196,608. |

The [nine-task table](../README.md#tasks-and-training-protocols) reports training success at 800,000 or 1,000,000 interactions. The final extensions reach 1,000,448 steps, the first complete rollout at or above one million. The three task-specific protocols round their reporting budget up to a complete 1,024-step PPO rollout.

The initial trainer records completed training episodes in `native_episodes.csv`. Extensions and task-specific runs write `episodes_*.csv` per worker. See [scoring a new run](../README.md#published-results) for the episode log format and reporting budgets.

<details>
<summary>Recovering the original OpenMicrowave interruption</summary>

A sampler worker interrupted the recorded OpenMicrowave run at step 631,656. Training resumed from the saved actor, Adam state and planner history. Four workers were reseeded and collected 152 native interactions before the next complete PPO rollout. Fresh runs sample continuously at that point.

Recovery requires the original archive. The recovery directory supplies `interrupted_model.zip`, `interrupted_settings.json` and `parent_manifest.json`. The history directory supplies the two preceding episode segments, `training_0/progress.csv` and the latest planner evidence. These inputs remain in the original run archive.

For this single-stage training protocol, pass the two archive paths after `--` and choose a new output directory.

```sh
python run.py train --env robocasa --task OpenMicrowave --output runs/recovered/train \
  -- --recovery-dir archive/recovery --history archive/history
```

</details>
