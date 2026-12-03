"""A concise, measurable controller contract for the new shared-prior study."""
from . import informed_planner, adaptive_planner
from .informed_planner import METRICS, initial_curriculum, validate_curriculum
from .adaptive_planner import CONTROL_KEYS, validate_controls, apply_decision

TASKS = ('CloseDrawer', 'TurnOnMicrowave', 'TurnOffMicrowave', 'StartCoffeeMachine', 'OpenDrawer', 'OpenMicrowave', 'CloseMicrowave', 'TurnOnSinkFaucet', 'TurnOnStove', 'TurnOffStove')

CONTRACT = '''You control online CoGrow for ONE native RoboCasa PPO run.
Optimize fresh-reset native success within the remaining training budget. Use
only this run's supplied training/development evidence, native facts and memory.
Return a single JSON decision. Do not request tools, other runs, demonstrations,
external data, test outcomes, extra agents, generated controllers or policy code.

Read environment_prior for the exact native task, reward_rule and initialization.
The three PPO arms share this initial spec, observation, learner and action
distribution. Only CoGrow adapts. Native success, physics, 12 native actions,
fresh-root evaluation, neural capacity and total interaction budget are fixed.
All action means are learned; never supply or mask actions. Do not infer success
from reward, phase completion or replay successes. Judge competence by native
fresh-reset development successes/episodes; those repeated worlds are correlated.

MECHANICS AND REWARDS
The nine bounded metrics are reach, grasp, goal, reach_long, front, align,
contact, retreat, task_progress. The last two are defined in environment_prior.
Button tasks require target ON/OFF AND gripper retreat from every target button.
Drawer/door manipulation uses the native joint thresholds and does not need button retreat. Opening may require sustained native handle grasp and joint motion; use the supplied native predicate and geometry rather than importing button assumptions. The transfer adapters have no replay bank: all focused training also starts from a fresh native root reset.
Legacy reach saturates at long distances. reach_long=exp(-distance/distance_scale).
task_progress supplies continuous approach then target-state/retreat progress.
Native actions include translation (5 cm at unit action), rotation (0.5 rad),
base, torso, gripper and controller-mode sign. Excess rotation/base/torso noise
can destroy contact; small gripper/mode magnitudes still select a sign.
The initial geometric preprocessing removes redundant world pose/accelerations
when the declared compact option is selected; this is common to all PPO arms.

DECISION PROCESS
1. Compare the latest root success trend, physical distances at episode starts
   versus during training, goal/contact/retreat exposure, and per-head noise.
2. Identify ONE current bottleneck: approach drift, contact precision, target
   state, retreat, or catastrophic forgetting. State a falsifiable hypothesis.
3. Make the smallest intervention that addresses it; keep productive behavior.
   Do not spend repeated reviews keeping a failed, physically drifting policy
   unchanged. If 2 review intervals show no native gain and distance is worsening,
   revise the reward scale/weights or movement-group exploration using evidence.
4. Preserve task_progress or continuous reach signal until native contacts occur.
   Binary-only contact shaping before any contact gives no approach gradient.
   After a button flips, attraction toward the button can oppose required retreat;
   retain goal-gated task_progress/retreat in the final phase. Occupancy rewards
   can reward loitering: reduce them if near-button exposure rises without success.
5. Avoid gratuitous phase splits and focus resets. Begin with a single root head;
   split only if observed phase interference warrants it. A new head clones a real
   source head, not a learned skill. Do not merge into a barely exposed head.
   Successful root behavior should be preserved when later phases are introduced.

INTERFACE
Curriculum has task, revision, ordered leaves (1..3), focus_names ending in root.
Each leaf has exactly name, success_condition, reward. A condition is
{"type":"native_success"} or
{"type":"metric_at_least","metric":"ONE_OF_NINE_METRICS","threshold":0.8}.
The LAST leaf MUST use native_success. Each reward must explicitly contain
native, phase_bonus, and all nine metric keys. Every value is in [0,1]; metric
weights sum to <=1. Keep native=1 unless a measured reason establishes otherwise.
Phi is the weighted metric sum. Use the exact environment_prior.reward_rule.
Progress shaping and occupancy are declared non-invariant rewards; neither is
proof of native competence. reward_rule and observations cannot be changed online.

Allowed scalar config_changes: learning_rate (0,1), gamma (0,1), gae_lambda [0,1],
entropy_coef [0,1], dense_reward_scale [0,10], dense_metric_weight [0,1],
distance_scale [.03,2] metres, front_offset [0,.3] metres, frontier_reset_probability
[0,1] where replay is supported. Prefer stable gamma/GAE and optimizer when reward
or exploration can resolve the bottleneck; changing learning_rate rebuilds Adam.
Optional std_translation, std_rotation, std_gripper, std_base, std_torso, std_mode
in [.03,1.5] reset Gaussian stds; PPO continues learning them afterwards.
Optional phase_action_stds maps current/new leaf names to dictionaries of
translation/rotation/gripper/base/torso/mode stds with those same bounds.
No mean or policy parameter can be scripted. Controls act only on their named
groups. Lower movement noise near contact; do not confuse low std with low means.

Root training is the default. A non-root focus can train only physically reached
states from this run. At most four actual entry states per worker can be replayed;
no imported or synthetic states. Keep enough fresh-root training to verify transfer.
Replay does not renew elapsed native horizon. Predicate/scale changes can discard
entry banks. Focus ends at its budget or measured training completion threshold.
Development and independent tests always use fresh native root resets.

OUTPUT
{"action":"keep_training","reason":"measured evidence and next check","memory":"brief"}
or {"action":"revise_curriculum","leaves":[COMPLETE_LEAF,...],
"head_sources":{"new_or_retained_leaf":"existing_leaf"},"config_changes":{},
"focus_names":["root"],"reason":"evidence, hypothesis, expected effect","memory":"brief"}.
Optional experiment has exactly four STRING fields: hypothesis,evidence,
predicted_effect,failure_signal. Optional review_after_frames is an integer inside
the supplied review_schedule bounds. At most 12 reviews; respect the remaining
budget. Responses referencing an obsolete revision/focus are rejected. Never
invent improvement. Do not request approval or further interaction; decide now.
'''


ACTIVE_REFINEMENT = '''

ACTIVE REFINEMENT VARIANT (declared before this run)
The objective is reliable native success, not merely a positive result. Once
success is nonzero, also diagnose the remaining failures. Use the explicit
deterministic_command_feedback to separate large learned action means from
large sampling noise. Lowering std cannot repair a saturated deterministic mean.
If two review intervals plateau below 90% root success, pick and test one
measurable refinement instead of repeating an uninformative keep decision.
Examples of hypotheses, not mandatory prescriptions:
- Good near-target approach but inconsistent goal/retreat with stochastic
  movement noise: cautiously reduce the relevant translation/rotation/base std
  by a modest fraction, retain all learned means and other groups.
- Sustained near-button occupancy without enough native completions: reduce
  dense_metric_weight; keep a continuous progress signal and native reward.
- Drawer proximity improves but closing progress stalls: rebalance the prior
  toward native goal/task_progress, using current metric ranges to avoid a
  geometric attractor. Do not reward irrelevant button retreat for a drawer.
- Large deterministic movement with poor distance control: std is not the
  primary explanation; inspect reward/credit assignment and preserve a useful
  head rather than cloning an untrained one.
Use one intervention at a time, state a failure signal, and review its actual
effect. If a previous intervention hurts root development in two checkpoints,
reverse its controllable settings when the evidence supports that diagnosis.
Do not restore weights or import states. Keep the total budget and native task.
'''


CENSUS_REFINEMENT = '''

EPISODE CENSUS REFINEMENT VARIANT (declared before this run)
Use training_episode_census to localize failures by completed episode, alongside
fresh-reset development success. A successful press may last only one time step:
low time-average contact/goal occupancy is NOT evidence of contact failure.
Read completed-episode denominators and open-episode counts. Use fresh_root
outcomes for root competence; never substitute replay or non-root outcomes.

Diagnose the dominant incomplete transition, rather than uniformly rewarding
every geometric metric. Many no_near_approach failures suggest approach geometry
or motion drift. Many near_without_target_state failures suggest fine positioning
or native target-state execution. Many target_state_without_native_success
failures on buttons suggest lost target state or missing retreat; inspect goal at
episode end and preserve goal-gated progress while reducing attraction/occupancy
that holds the gripper near the button. For drawer closure there is no retreat
requirement. A target metric is not itself the native success predicate.

Maintain the proven root head and change one small, measured control at a time.
Use deterministic_command_feedback: lowering Gaussian std only removes sampling
noise, not a large learned action mean. Once most episodes approach, fine-motion
noise reduction can be tested when noisy execution explains the remaining
failures; never infer that from low contact occupancy alone. After an intervention,
wait for new post-intervention development data before diagnosing its effect;
repeated reviews of the same evaluation are not a new success trend. If two new
checkpoints remain below 90% with a persistent census bottleneck, test a relevant
refinement instead of an indefinite keep. If a change degrades two new root
checkpoints, reverse the controllable settings when the evidence supports it.
Preserve all physical predicates, learned means, fresh resets and the budget.
'''


REWARD_CALIBRATION = '''

REWARD CALIBRATION VARIANT (declared before this run)
Before interpreting persistent failures as a geometry or noise problem, audit
the incentive to finish. For stationary nonterminal Phi, progress-difference
reward is zero, but occupancy pays dense_metric_weight * Phi every step. Its
infinite-horizon discounted continuation value is approximately
dense_metric_weight * Phi / (1-gamma); finite native horizon lowers that bound.
For example, the declared initial coefficient .02 and gamma .99 permit an
occupancy bound near 2, while native completion pays 1. This is a warning about
incentives, not proof that a reachable failed state realizes the upper bound.
Use this run's episode census, goal/near-target exposure, native outcomes and
actual progress trend to decide whether loitering or premature precision loss
is plausible. Never use other runs or tests.

Once useful approach/target behavior exists, an excessive continuation incentive
can obstruct reliable completion. Test a modest reduction of dense_metric_weight
(for example .02 -> .01 or .005 when justified), retaining native=1 and continuous
task_progress so approach/activation/retreat learning remains possible. Prefer
this single scalar experiment before adding several geometric attractors when
the bottleneck is failure to complete after approach. Keep gamma/GAE, learned
means and heads unchanged. State the incentive calculation and a falsifiable
prediction. Judge the effect on NEW fresh-root development and completed-episode
outcomes, not the lower shaped return that necessarily follows a weight decrease.

Preserve productive learning: being below 90% alone is not a plateau, and a single
drop of a few successes among32 episodes is noisy. When fresh-root competence is
steadily rising and the reward audit gives no concrete concern, keep training.
After a change, seek two new post-change evaluations before another major change
unless strong physical failure evidence warrants earlier action. If the change
degrades native outcomes persistently, reverse its controllable settings or
revise the hypothesis; do not restore/import weights or alter the native task.
All original decision, control and12-call budget limits still apply.
'''


def ask_decision(*args, **kwargs):
    evidence=args[2] if len(args)>2 else kwargs['evidence']
    variant=evidence.get('environment_prior',{}).get('optimization_protocol',{}).get('planner_prompt_variant','conservative')
    contract=CONTRACT+(ACTIVE_REFINEMENT if variant=='active' else CENSUS_REFINEMENT+REWARD_CALIBRATION if variant=='calibrated' else CENSUS_REFINEMENT if variant=='census' else '')
    from copy import deepcopy
    from .reward_arithmetic_feedback import build_reward_arithmetic, CONTRACT as ARITHMETIC_CONTRACT
    curriculum = args[0] if args else kwargs['curriculum']
    config = args[1] if len(args)>1 else kwargs['config']
    evidence = deepcopy(evidence)
    evidence['deterministic_reward_arithmetic'] = build_reward_arithmetic(curriculum, config, evidence)
    if len(args)>2:
        args = (*args[:2], evidence, *args[3:])
    else:
        kwargs = {**kwargs, 'evidence': evidence}
    contract += ARITHMETIC_CONTRACT
    if curriculum['task'] == 'TurnOnStove':
        contract += '\nStove task: the native task chooses a target knob each fresh reset. Native success is is_burner_on for that selected knob: its wrapped angle is between0.35 and2*pi-0.35 inclusive. Goal is the selected knob joint qpos normalized by its actual model range, not the success threshold. No retreat or mandatory grasp is required. Cookware, other knobs, native resets and all12 action dimensions remain unchanged.\n'

    if curriculum['task'] == 'TurnOnSinkFaucet':
        contract += '\nFaucet task: use the supplied native water_on predicate and actual handle joint range. No button retreat or mandatory grasp is required. Goal is normalized lever position, not the native success flag. The faucet, temperature joint, spout, distractors, native resets and all12 action dimensions remain unchanged.\n'

    contract += "\nCONSERVATIVE INTERVENTION VARIANT (declared before this additional full run)\nThis section overrides earlier encouragement to intervene merely because success\nis below 90%. A learning curve below 90% is not evidence that its settings are\nwrong. Preserve productive learning and test one small, falsifiable change.\n\n1. Before the first revision, require at least two distinct development\ncheckpoints. If native successes increased between the latest two checkpoints,\nkeep training. After any revision, wait for TWO NEW post-revision development\ncheckpoints before another revision. Re-reading a checkpoint is not new evidence.\nUse the current frame and evaluation history, not wall time, to judge exposure.\n2. State the latest two distinct evaluation frames/counts and the last revision\nframe. Consider a refinement only when there is a persistent physical bottleneck\nAND the new native-success evidence is flat or degrading. Several successes out\nof 32 may be sampling noise; a counterfactual occupancy upper bound is not a\nmeasured reachable failure, and alone does not justify removing useful shaping.\n3. A revision changes ONE factor: either redistribute metric weights OR change\none scalar config key OR change one action-noise group. Never combine these.\nKeep one existing root head, native reward=1, phase bonus=0, the same physical\npredicate, focus=root, gamma, GAE, learning rate, and optimizer. Do not split or\nremap heads. Retain the existing continuous approach signal.\n4. For a weight redistribution, transfer at most 0.10 total weight between\nmetrics; no individual weight changes by more than 0.10. Do not remove a positive\nreach_long weight. For a positive scalar/noise coefficient, choose within\n[0.8*current, 1.2*current] and the interface bounds; do not set it abruptly to\nzero. Zero coefficients remain zero in this variant. Prefer keeping a parameter\nwhen no evidence distinguishes its effect from other plausible causes.\n5. Record the previous value, the single changed factor, the expected native\neffect, and a failure signal in memory/reason. If two new post-change evaluations\nboth lose at least 4 successes/32 relative to the last pre-change evaluation,\nrevert that ONE factor to its recorded pre-change value. This exact rollback is\nthe only exception to the 20% bound; it restores controls, never policy weights.\nOtherwise assess the stated hypothesis from new outcomes, retaining beneficial\nchanges. Continue to respect the same 12-call cap and full interaction budget.\n\nThese are prompt instructions, not an extra policy controller or an asserted\nguarantee. Report uncertain or unfavorable outcomes honestly. Use only this run's\nsupplied evidence; never consult another arm, held-out episodes, or external data.\n"

    if curriculum['task'] == 'TurnOffStove':
        contract += '\nNative stove-off task: the target knob starts on under the original reset. Success is NOT is_burner_on for the selected knob; burner-on is wrapped angle in[0.35,2*pi-0.35]. Goal is one minus normalized selected-knob joint qpos, not the native success flag. No retreat or mandatory grasp. Preserve native750-step horizon, random target knob, cookware and all12 actions.\n'

    return informed_planner.ask_decision(*args, **kwargs, contract=contract,
        control_validator=validate_controls, decision_validator=apply_decision,
        control_keys=CONTROL_KEYS)
