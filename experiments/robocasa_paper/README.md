# RoboCasa kitchen tasks

CoGrow, PPO with a fixed planner prior, PQN-AC and PPO learn nine native tasks in the same simulated kitchen. Run all commands from the repository root with the [shared launcher](../../run.py).

## Training

After [installation](#installation), one command trains CoGrow, handles any checkpoint continuations and evaluates the final policy on fresh episodes.

```sh
python run.py --env robocasa --task CloseMicrowave --output runs/microwave
```

Training logs and checkpoints go to `runs/microwave/train/`. The independent evaluation writes `runs/microwave/evaluate/evaluation.json`. The paper reports **training success** at a fixed interaction budget, so this separate evaluation measures a different quantity.

Change `--task` and optionally `--method` to select another comparison. The default method is `cogrow`. The baselines are `ppo-prior`, `pqn-ac` and `ppo`. The paper recipes use learner seed 0. Preview the selected stages without installing a simulator or starting training with `--dry-run`.

```sh
python run.py list --env robocasa
python run.py --env robocasa --task OpenDrawer --method ppo-prior --dry-run
```

<details>
<summary>Train or evaluate separately</summary>

In single-stage mode, `--output` selects the exact directory for that stage. Pass the training directory to `--checkpoint` for evaluation. Choose new output directories for each run.

```sh
python run.py train --env robocasa --task OpenDrawer --output runs/drawer/train
python run.py evaluate --env robocasa --task OpenDrawer \
  --checkpoint runs/drawer/train --output runs/drawer/evaluate
```

</details>

## Published results

Display the archived CoGrow results without installing RoboCasa.

```sh
python run.py results --env robocasa
```

| CoGrow | PPO prior | PQN-AC | PPO |
| ---: | ---: | ---: | ---: |
| 72.36% | 59.62% | 4.76% | 9.70% |

<details>
<summary>Per-task results and scoring a new run</summary>

The [full-precision results](training_success.csv) retain all 36 endpoints. The first command prints the archived results and the unweighted nine-task average for each method. The second scores the CloseMicrowave training logs from the example above.

```sh
python experiments/robocasa_paper/report.py
python experiments/robocasa_paper/report.py --budget 800000 \
  --episodes runs/microwave/train/initial runs/microwave/train/final
```

Include all training stages in chronological order. For **Extend twice**, include `intermediate` between `initial` and `final`. For **Fresh**, supply only `final`. Select `800000` or `1000000` according to the task budget below.

Each value measures native success among completed training episodes. We group episodes by completion step in 8,192-interaction windows and compute an exponential moving average with a half-life of 32,768 interactions. The table reports the final available window at or below each budget.

</details>

## Installation

Use Linux, Python 3.11 and a separate virtual environment. From the repository root, fetch the pinned simulator revisions and install their dependencies. The RoboCasa downloader prompts before it fetches the kitchen textures, fixtures and Objaverse objects.

```sh
python -m venv .venvs/robocasa
. .venvs/robocasa/bin/activate
python scripts/fetch_dependencies.py robocasa
python -m pip install -r robocasa/requirements.txt \
  -e robocasa/third_party/robosuite_robocasa -e robocasa/third_party/robocasa
(
  cd robocasa/third_party/robocasa
  python -m robocasa.scripts.setup_macros
  python -m robocasa.scripts.download_kitchen_assets --type tex fixtures_lw objs_objaverse
)
export MUJOCO_GL=egl
```

Online CoGrow runs also use an authenticated Codex CLI, the sibling `codex-code-mode-host` executable and Linux `bwrap`. The three baseline methods train locally with the released settings. For PPO prior the initial planner-generated reward weights are stored in [priors](priors/).

## Tasks and training protocols

The launcher selects the [training protocol](variants/README.md) for each task and method. **Extend** continues training after 196,608 interactions. **Extend twice** adds a second boundary at 393,216. **Fresh** starts from a random initialization with a task-specific protocol.

| Task | Budget | CoGrow | PPO prior | PQN-AC | PPO |
| --- | ---: | --- | --- | --- | --- |
| CloseMicrowave | 800k | Extend | Extend | Extend | Extend |
| OpenMicrowave | 800k | Fresh microwave | Extend | Extend | Extend |
| TurnOnMicrowave | 800k | Extend | Extend | Extend | Extend |
| TurnOffMicrowave | 800k | Extend | Extend | Extend | Extend |
| CloseDrawer | 800k | Extend | Extend | Extend | Extend |
| OpenDrawer | 1M | Extend twice | Extend | Extend | Extend |
| TurnOnStove | 1M | Extend twice | Extend | Extend | Extend |
| TurnOffStove | 1M | Fresh stove | Fresh stove prior | Extend | Extend |
| StartCoffeeMachine | 1M | Extend | Extend | Extend | Extend |

Each policy receives privileged simulator state and controls the PandaOmron robot through its native 12-dimensional action space in kitchen layout and style (1, 1). PPO and PQN-AC receive sparse native rewards. PPO prior keeps the initial reward fixed. CoGrow can revise the skill tree and training rewards in response to execution feedback.

<details>
<summary>Original run identifiers</summary>

The common runs began with `cogrow12_20261124` and its November 24 continuations. The fresh protocols for OpenMicrowave CoGrow, TurnOffStove CoGrow and TurnOffStove PPO prior correspond to `cogrow_open_paired_sampler_20261128_v12`, `cogrow_stove_action_credit_20261128_v8` and `cogrow_stove_limits_pair_20261127_v2`, respectively. Online planner decisions may differ on a new run.

</details>

The [PQN-AC implementation](study_pqn.py) adapts the continuous-control PQN learner to PyTorch. Its upstream revision and license are recorded in [third-party notices](../../THIRD_PARTY.md).
