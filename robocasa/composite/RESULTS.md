# RoboCasa extension results

The clearest improvement is a **custom continuous-scene microwave chain**.
It is not an official native composite result. Native composite pilots remain
unsolved at the completed budgets; their failures motivated the controlled
diagnostics below. Strong-prior PPO was retained throughout. Weak-prior PPO is a
separate, explicitly named ablation.

## Frozen four-stage chain

The task is ON → OFF → ON → OFF, with one native reset, no physics/state
injection at handoffs, and 1,800 total control steps. Each stage must satisfy its
native predicate, including gripper retreat. All four variants below use the same
32 independent seeds, **96000000–96000031**. Selection used eight different
development seeds, 85000000–85000007, before these tests.

| Controller execution | Complete chain | Completed third ON, out of 22 valid ON→OFF entries |
|---|---:|---:|
| Original CoGrow primitives, selected half noise | 5/32 (15.6%) | 11/22 |
| Original CoGrow ON-after-OFF, full training noise only at that entry | 7/32 (21.9%) | 13/22 |
| Adapted CoGrow ON-after-OFF, full training noise at that entry | **12/32 (37.5%)** | **21/22** |
| Retained strong-prior primitives, selected deterministic execution | 9/32 (28.1%) | 10/22 |

The matched full-noise control separates weight adaptation from changing the
action distribution. “Full” means retaining the checkpoint's learned standard
deviations, without the inherited 0.5 multiplier. Adaptation increased complete-chain success from 7/32 to
12/32 under that matched execution. The improvement over the original selected
CoGrow chain is 21.9 percentage points. These are small, single-training-seed
transfer experiments; the 12/32 versus 9/32 difference does not establish general
superiority over strong-prior PPO.

The original ON policy is preserved for stage zero. A separate ON-after-OFF skill
is trained only at physically reached successful ON→OFF entries. Failed
prerequisites consume interaction budget but produce no learner transitions.
This expands the controller library; both families received the same expansion
and development-selection opportunity.
The two families received the same nominal 16,384-interaction adaptation budget;
whole PPO rollouts produced actual costs of 16,506 for CoGrow (4,608 learner steps)
and 18,667 for strong prior (5,632 learner steps), including every prerequisite.
Strong prior's candidate did not improve development success and was rejected.

The new bottleneck is the following OFF skill: after the adapted third ON, only
12 of 21 fourth OFF attempts succeeded. This is an observed distribution shift
for a downstream skill, not evidence that the longer chain has been solved.

The exact frozen command and weights are in [README.md](README.md) and
`afteroff_models.json`. Every episode is retained in `results/afteroff_noise/`.

## Eight-stage transfer

Without further tuning, the same frozen choices were evaluated on seeds
97000000–97000031 with eight alternating stages and 3,600 total control steps.

| Controller | Complete eight-stage chain | Mean completed stages |
|---|---:|---:|
| Original CoGrow | 0/32 | 2.53 |
| Adapted ON-after-OFF CoGrow | 0/32 | 3.34 |
| Retained strong prior | 2/32 | 2.16 |

The new ON skill increased partial progress but did **not** improve complete
eight-stage success. Its stage completion counts were
`[32, 26, 21, 14, 12, 2, 0, 0]`: the sixth-stage OFF succeeded only twice after
12 successful fifth-stage ON transitions. A separate, bounded downstream-OFF
adaptation study uses new development seeds; these frozen eight-stage test
episodes are not reused for candidate selection.

That bounded follow-up is also complete. Both families received an additional
32,768-interaction target, including real three-stage prefixes; actual whole-rollout
costs were 35,363 (CoGrow) and 39,221 (strong prior). On eight new development
episodes, CoGrow's complete success remained 0/8 while mean completed stages rose
from 2.5 to 3.0. The predefined tie-break selected its candidate. Strong prior's
candidate tied both measures and was rejected.

| Fresh eight-stage test, seeds 99000000–99000031 | Complete chain | Mean completed stages |
|---|---:|---:|
| ON-after-OFF only (paired control) | 1/32 | 3.84 |
| Additional downstream OFF adaptation | 0/32 | 3.63 |
| Retained strong prior | 2/32 | 3.34 |

Additional OFF adaptation did not transfer its development improvement to the
independent test. This negative result is retained in `results/later_off/`; the
follow-up stops here. Its frozen negative-result controller is separately named
in `later_off_models.json`, leaving the earlier four-stage manifest unchanged.

## Native composite tasks

These use RoboCasa 1.0.1, privileged state, scene `(1, 1)`, native 12-D actions,
native resets and original native success predicates. Native horizons are 1,800
for PrepareCoffee, 2,250 for ArrangeTea, and 3,750 for PrepareToast. Development
checks use eight episodes and final evaluation uses 32 independent episodes.

| Experiment | CoGrow arm | Strong prior | Weak prior |
|---|---:|---:|---:|
| V1 PrepareCoffee, 65,536 training steps | 0/32* | 0/32 | not run |
| V1 PrepareToast, 65,536 training steps | 0/32* | 0/32 | not run |
| V1 ArrangeTea, 65,536 training steps | 0/32* | 0/32 | not run |
| V2 ArrangeTea, shared contact/grasp/lift metrics, 65,536 steps | 0/32 | 0/32 | 0/32 |
| V3 ArrangeTea, interface repairs and lower initial base exploration, 65,536 steps | 0/32 | 0/32 | not run |
| V3 continuation, cumulative 131,072 interactions | 0/32 | 0/32 | not run |

*The V1 planner calls failed, so those intended CoGrow runs continued without
online revision; they are not evidence of a working CoGrow review cycle. V2
successfully used the isolated gpt-6-luna planner, proposed a three-stage
refinement, adapted candidate/incumbent controllers, and accepted the candidate
on a complete-success tie. Its actual prompt and decision are included.

Full success is distinct from partial progress. V3 CoGrow had two test episodes
with native two-finger grasp of the first object while its placement predicate
remained false. The larger recorded lift was about 4.9 cm. This motivated one
bounded continuation to a cumulative 131,072 interactions for both families,
with independent development/test seeds. Other `grasp`/`lift` shaping markers
retain value after placement; they must not automatically be interpreted as raw
grasp events. Later training also showed partial progress in strong prior.

V3 fixes mesh-handle lookup and gates cabinet-closure shaping on completed object
placements, retains unfinished training fragments in planner feedback, and uses
lower initial base exploration for both arms. The native continuation was
bounded to a cumulative 131,072 interactions and is now complete. PPO parameters,
Adam state and update counters were restored. The additional CoGrow review
changed the first handoff from lifting to grasp acquisition; candidate and
incumbent were both adapted within the stated budget. Their complete-development
success counts tied, and the candidate was accepted under the declared rule.
The fresh 32-episode test used seeds 92020000–92020031: both families remained
0/32. No CoGrow grasp or placement was observed in this new test set; strong
prior showed isolated second-object progress without completing the task.
The earlier sparse grasp signal therefore did not become reliable task progress
under this continuation. No further training is running.

The default prior preserves the executed protocol. A future grounding improvement
would explicitly map ArrangeTea `obj` to the cabinet mug and `obj2` to the counter
kettle, using the native object configuration source. The archived
actual prompts and decisions are unchanged. Their generated rationales sometimes
misnamed object 1 as the kettle; execution still used the measured object IDs and
the unchanged native final predicate.

## What the diagnostics established

| Issue or hypothesis | Evidence and disposition |
|---|---|
| Native base drift | Confirmed. One CoGrow rollout moved the base 1.03 m net and 8.38 m cumulatively; the end effector moved from 0.38 m to 1.51 m from the first object. Zeroing only the three base commands reduced final distance to 0.51 m but did not produce contact. |
| Mode switching alone | Insufficient explanation. Original mode-sign flips occurred on 47% of adjacent steps; forcing achieved-goal mode removed flips but still produced 1.06 m net base displacement and no grasp. |
| Cabinet handle features | Confirmed lookup error for mesh HingeCabinet handles: requested `handle_handle` did not exist, while `handle_g0…g3/reg_main` did. V3 uses the actual native geometry. |
| Feedback omissions | Confirmed. Earlier blocks recorded completed episodes but omitted four unfinished fragments of about 1,846 steps each. The repaired runner records them separately with `success=null`, never as completed successes. |
| Closing cabinets too early | Closure shaping was available before object placement and duplicated across two metrics. V3 gates closure on both native placement predicates. |
| Microwave doors prevent reactivation | Ruled out for the inspected failed chains: doors remained closed. This was a plausible native-mechanism hypothesis, not an observed cause. |
| Invalid adaptation entries | Fixed. Failed prerequisites previously yielded padding transitions with timeout bootstrapping; repaired training excludes these transitions while counting their cost. |
| Global skill overwrite | Fixed. Adapting ON previously replaced stage-zero ON as well. The new skill is used only after an OFF handoff. |
| New-head train/evaluation noise mismatch | Confirmed in a paired physical trace and supported by development results. The new head trained stochastically at its learned variance but was originally evaluated with inherited half noise or deterministic execution. |

For the paired seed 85000000, the same adapted ON-after-OFF weights under half
noise made no native button contact in 1,736 steps. Its closest end-effector
position was 5.16 cm from the button with 5.06 cm tangential offset. Under its
training noise, native contact and the ON latch occurred at step 82, native
retreat succeeded at step 92, and the entire chain completed in 187 steps. Full
per-step contact, button-surface geometry, fingerpad distances and pose records
are in `results/press_diagnostic/`. This is one diagnostic seed, not a substitute
for the independent 32-episode comparison.

![Control-interface diagnosis](control_diagnosis.png)

![Eight-stage completion counts](stage_completion.png)

The original development sweeps, rejected candidates' numerical results,
independent old 4/8/12-stage tests, native episode records, selected weights,
and actual planner evidence remain available under `results/`. Models are kept
only where needed for the selected experiments or the recorded control diagnosis.
Evaluation and diagnosis interactions are separate from stated training budgets.
