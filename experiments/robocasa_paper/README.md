# RoboCasa kitchen tasks

CoGrow, PPO with a fixed planner prior, PQN-AC and PPO learn nine native RoboCasa tasks in the same kitchen layout and style (1, 1). Each policy receives privileged simulator state and controls the PandaOmron robot through its native 12-dimensional action space. PPO and PQN-AC receive sparse native rewards. PPO prior keeps its initial reward fixed, while CoGrow can revise the skill tree and training rewards from execution feedback.

## Published results

From the repository root, print the per-task training success rates and their unweighted average using Python alone.

```sh
python experiments/robocasa_paper/report.py
```

| CoGrow | PPO prior | PQN-AC | PPO |
| ---: | ---: | ---: | ---: |
| 72.36% | 59.62% | 4.76% | 9.70% |

The [full-precision results](training_success.csv) retain all 36 endpoints. Each value measures native success among completed training episodes. We group episodes by completion step in 8,192-interaction windows, then compute an exponential moving average with a half-life of 32,768 interactions. We evaluate the first five tasks in the table below at 800,000 interactions and the remaining four at one million. The table uses the final available window at or below each budget.

## Installation

Use Linux, Python 3.11 and a separate virtual environment. From the repository root, fetch the pinned simulator revisions and install their dependencies. The RoboCasa downloader prompts before it fetches the kitchen textures, fixtures and Objaverse objects.

```sh
python -m venv .venv-robocasa
. .venv-robocasa/bin/activate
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

## Training

Use the task identifiers below with the [initial trainer](train.py). Its method names are `cogrow`, `ppo-prior`, `pqn-ac` and `ppo`. Run each stage in a fresh directory. The historical initial stage used learner seed 0, four workers and 196,608 interactions. This example runs both stages for CloseMicrowave PPO from the repository root.

```sh
paper=experiments/robocasa_paper
python "$paper/train.py" --task CloseMicrowave --method ppo --output runs/microwave-ppo-initial
python "$paper/variants/extend.py" --task CloseMicrowave --method ppo \
  --parent runs/microwave-ppo-initial --output runs/microwave-ppo-final
python "$paper/report.py" --budget 800000 --episodes runs/microwave-ppo-initial runs/microwave-ppo-final
```

The table gives the launch sequence for all published runs. **Extend** starts with `train.py`, then calls `variants/extend.py` once. **Extend twice** adds an intermediate checkpoint at step 393,216. A **fresh** entry starts at zero with `variants/run.py` and its named protocol. The [continuation and variant guide](variants/README.md) gives the commands and the controller or environment changes at each boundary.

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

The common runs began with `cogrow12_20261124` and its November 24 continuations. Three runs use the protocols from `cogrow_open_paired_sampler_20261128_v12`, `cogrow_stove_action_credit_20261128_v8` and `cogrow_stove_limits_pair_20261127_v2`, respectively. CoGrow's planner can return a different decision on a new run. The offline report always reads the paper's recorded endpoints.

The [PQN-AC implementation](study_pqn.py) adapts the continuous-control PQN learner to PyTorch. Its upstream revision and license are recorded in [third-party notices](../../THIRD_PARTY.md).
