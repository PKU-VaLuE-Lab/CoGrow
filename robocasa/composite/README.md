# CoGrow: RoboCasa extension

Run the commands below from `robocasa/composite/` with the RoboCasa environment
active. The frozen microwave chain uses the four-task policies. From the
repository root, run `python robocasa/scripts/import_atomic_weights.py /path/to/extracted/robocasa/weights`
to install them. For the adapted controllers, copy the checkpoint ZIP files from
the extension archive's `robocasa/composite/results/` into this directory's
`results/`, preserving their subdirectories.

See [RESULTS.md](RESULTS.md) for measurements, protocols and failure analysis.

## Rerun the frozen four-stage result

```bash
export PYTHONPATH=..
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
python microwave_chain.py --models afteroff_models.json --method cogrow \
  --noise-scale 0.5 --afteroff-training-noise --stages 4 --episodes 32 \
  --seed 96000000 --output results/repeated_chain4.json
```

This is the **12/32 custom ON→OFF→ON→OFF chain**, using the original skills plus
`results/afteroff_v2/cogrow/adapted.zip`. Only the entry-specialized controller
retains its learned training standard deviations; the original skills use half
noise. “Training noise” means a multiplier of 1, not standard deviation 1.
For the retained strong prior replace `--method cogrow --noise-scale 0.5` with
`--method strong_prior --deterministic` (9/32 on the same seeds).

For the frozen eight-stage experiment use `--stages 8 --seed 97000000` and a new
output filename. `models.json` uses only the original atomic controllers;
`afteroff_models.json` also supplies the adapted ON-after-OFF controller.
These are continuous-scene skill-transfer experiments with one reset per episode,
not official native composite scores or new end-to-end CoGrow training results.

The separate negative downstream-OFF follow-up uses `later_off_models.json`,
`--stages 8 --seed 99000000` and the same noise flags; compare `afteroff_models.json`
on those same seeds for its ON-after-OFF-only control. The four-stage manifest is
unchanged by this unsuccessful follow-up.

## Native composite training

```bash
python train_composite.py --task ArrangeTea --method cogrow --variant v3 \
  --base-std 0.05 --seed 1 --output runs/tea_cogrow
python train_composite.py --task ArrangeTea --method strong_prior --variant v3 \
  --base-std 0.05 --seed 1 --output runs/tea_prior
```

Defaults: 65,536 training interactions including both candidate branches,
8 development episodes and 32 independent final episodes. The planner requires
an authenticated Codex CLI; `--proxy` is optional. A failed planner call is recorded
and does not count as a revision. `--method weak_prior` explicitly freezes the
initial single leaf without planner review; strong prior remains unchanged.

V1 supports PrepareCoffee, PrepareToast and ArrangeTea. V2 adds shared grasp/lift
metrics. V3 fixes mesh-handle lookup and closure prerequisites, logs unfinished
training fragments and permits lower initial base exploration. All retain native
12-D controls and native success. Observation sizes differ across versions.
Actual historical prompts and decisions are saved with the results.

To continue V3 to 131,072 total algorithm interactions, restoring PPO weights,
Adam state and update counters:

```bash
python train_composite.py --task ArrangeTea --method cogrow --variant v3 --seed 2 \
  --initial-checkpoint results/native_v3/ArrangeTea_cogrow/selected.zip \
  --initial-spec results/native_v3/ArrangeTea_cogrow/selected_spec.json \
  --previous-steps 65536 --steps 65536 --output runs/tea_cogrow_131k
```

Replace `cogrow` with `strong_prior` in the method and paths for the control.
`initialization.json` records restored counters. Algorithm cost includes discarded
branches and can exceed the selected policy's own timestep counter.

## Local entry adaptation

```bash
python adapt_chain_entry.py --models models.json --method cogrow \
  --entry-noise-scale 0.5 --budget 16384 --output runs/on_entry_adaptation
```

This preserves the first ON controller and trains a separate ON-after-OFF skill.
`adapt_later_off.py` similarly trains a later OFF skill after a real ON→OFF→ON
prefix. Failed prerequisites consume budget but produce no learner transition;
the reported actual cost includes prerequisites and whole-rollout overshoot.
Select on independent full-chain development episodes before freezing new tests.

`diagnose_native.py` and `diagnose_chain.py` reproduce the recorded physical
diagnostics; they are not benchmark evaluations. The
[official composite catalog](https://robocasa.ai/docs/build/html/tasks/composite_tasks.html)
already includes native long tasks. This extension's native results use privileged
state and scene `(1, 1)`, rather than the visual multi-scene benchmark.
