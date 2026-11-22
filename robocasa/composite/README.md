# CoGrow: RoboCasa extension

Measured results and failure analysis are in [RESULTS.md](RESULTS.md). The original
strong prior is retained; `weak_prior` is a separately labeled ablation.

To rerun the frozen adapted CoGrow four-stage chain (32 independent episodes):

```bash
export PYTHONPATH=..
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
python microwave_chain.py --models afteroff_models.json --method cogrow \
  --noise-scale 0.5 --afteroff-training-noise --stages 4 --episodes 32 \
  --seed 96000000 --output results/repeated_chain4.json
```

This uses the original ON/OFF policies and a dedicated adapted ON-after-OFF
controller from `results/afteroff_v2/cogrow/adapted.zip`. The new controller keeps
its training noise; the original skills use the development-selected half noise.
For the retained strong prior use `--method strong_prior --deterministic` and
omit `--noise-scale 0.5`. These are **custom continuous-scene skill chains**,
not official native composite scores or a fresh online CoGrow training run.

Three native tasks: **PrepareCoffee**, **PrepareToast**, **ArrangeTea**. They keep
RoboCasa 1.0.1's task logic, native 12-D controls and registry episode horizons.
The experiment uses privileged state and scene `(1, 1)`, matching the scope of
the original small-state experiments. It is not the visual RoboCasa leaderboard.

Install the paper's RoboCasa environment and make its `beat` package importable:

```bash
export PYTHONPATH=..
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
python train_composite.py --task PrepareCoffee --method cogrow --output runs/coffee_cogrow
python train_composite.py --task PrepareCoffee --method strong_prior --output runs/coffee_prior
```

CoGrow begins with one whole-task head. After two 16,384-step training blocks,
fresh-root development evidence can trigger an LLM SeqAnd refinement using
`planner_prompt.txt`. Candidate and incumbent each receive another 16,384 steps;
the candidate is accepted when its paired development success count is no worse.
Both branches count toward the 65,536-step training budget. A keep decision
continues the incumbent for the remaining budget. The fixed strong prior uses
three explicit task stages from the start and receives all 65,536 training steps.
Both use the same three-head capacity, PPO settings and observations. The original
strong prior is retained. `--method weak_prior` is an explicitly separate ablation:
it freezes the initial whole-task leaf and disables planner review, using the same
capacity and training budget. No weak-prior result is claimed unless it was run.

`--variant v2` supplies native grasp, finger contact, lift, transport, and cabinet
handle/closure features to every method. Its separate prompt can select these
measured objectives after a bottleneck. V1 and V2 have different input dimensions
and are separate runs; V1 checkpoints cannot initialize V2.

`--variant v3 --base-std 0.05 --seed 1` runs the diagnosed repair: mesh-handle
lookup, closure rewards gated on completed object placements, and lower initial
base exploration. Actions remain native 12-D. The actor can learn base motion;
this does not freeze the base. Training records also retain unfinished trajectory
fragments and base displacement. Different observation sizes require separate
weights for V2 and V3.

The planner uses the paper's isolated Codex-call helper. Configure its authenticated
CLI and use `--proxy` if necessary. A failed call is written to
`planner_error.json`; the run then continues without claiming an LLM revision.

These are development pilots: 8 episodes per development check and 32 final
episodes, with disjoint development/test seeds. They do not replace the paper's
256/1,024 episode protocol. Every block saves its weights and skill specification;
`test.json` stores each episode's native success and partial progress. Evaluation
interactions are reported separately from training.

## Reuse trained primitives in a continuous scene

`microwave_chain.py` composes native ON/OFF skills into an explicitly **custom**
4-, 8- or 12-stage task. There is one reset per episode, no state injection, and
one shared elapsed horizon. Each stage uses the original ON/OFF predicate,
including gripper retreat. This evaluates skill transfer; it does not itself train
CoGrow or establish a new official RoboCasa result.

```bash
python microwave_chain.py --models models.json --method cogrow --stages 8 \
  --episodes 32 --seed 94000000 --output results/chain8.json
```

`models.json` maps `cogrow` and `strong_prior` to `TurnOnMicrowave` and
`TurnOffMicrowave`; each task has `checkpoint` and matching `settings` paths.
Use `--deterministic`, `--noise-scale 0.5`, or `--off-deterministic` only as
explicitly labeled exploration variants, with the same options available to
both controller families. Freeze the choice on development episodes before
using new test seeds.

`adapt_chain_entry.py` adapts an ON-after-OFF controller on physically reached
entry states. The frozen ON and OFF controllers first execute in the same
simulator, then PPO trains the next ON transition. Prerequisite execution is
included in the reported interaction count. The budget ends at a PPO rollout
boundary, so use the reported actual cost, not merely the requested minimum.
Failed prerequisites consume interactions but produce no learner transition.
The original ON controller remains responsible for stage zero. Select candidates
on complete development chains; local stage success alone is not a complete-task
result. Evaluate the new controller with `--afteroff-training-noise` so its action
distribution matches local training.

```bash
python adapt_chain_entry.py --models models.json --method cogrow \
  --entry-noise-scale 0.5 --budget 16384 --output runs/on_entry_adaptation
```

RoboCasa already supplies native long tasks: its [composite task catalog](https://robocasa.ai/docs/build/html/tasks/composite_tasks.html)
lists 300 tasks with 2–16 subtasks. Its [dataset description](https://robocasa.ai/docs/build/html/datasets/datasets_overview.html)
also documents long composite tasks and subtask labels. No custom task is needed
merely to obtain a longer horizon.
