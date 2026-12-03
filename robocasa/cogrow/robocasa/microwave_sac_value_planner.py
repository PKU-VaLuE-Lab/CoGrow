"""Optional current-run value feedback/control; the microwave prior is unchanged."""
from copy import deepcopy

from . import informed_planner, microwave_sac_planner as base

TASKS = base.TASKS
METRICS = base.METRICS
initial_curriculum = base.initial_curriculum
validate_curriculum = base.validate_curriculum
CONTROL_KEYS = base.CONTROL_KEYS | {'reset_critic_heads'}

CONTRACT = base.CONTRACT + '''

Optional SAC value-feedback control v1 leaves the environment prior, initial
curriculum, actor inputs, parameter count and initial learner settings unchanged.
learner_evidence.critic_feedback summarizes the most recent at most 1024 actual
policy-driven training transitions in the current objective/revision context.
Values are measured on the observation and normalized action actually executed,
before the transition's gradient update. No extra action or environment sample
is drawn. Unobserved phases have zero counts and null statistics, not zero Q.

The same window separates learned deterministic commands from exploration:
deterministic_action_* reports per-coordinate statistics of tanh(Gaussian mean),
including mean absolute magnitude, variation across observed states and fraction
with absolute magnitude >=.95. This deterministic output is not the expectation
of the squashed stochastic policy. executed_minus_deterministic_rms measures the
actual normalized action's deviation from that output; recent_latent_std_mean
still describes pre-tanh Gaussian scales. Opposite large commands can cancel in
a signed mean, so inspect absolute magnitudes as well. Lowering a scale does not
zero a learned action mean. These diagnostics do not establish physical drift
or its cause; use actual native progress and outcomes. Action means remain learned,
with no new mean-setting, masking, scripted-motion or automatic-reset control.

The stationary_soft_return_reference fixes the CURRENT temperature and objective.
It uses the declared bounded metrics, native termination, finite phase order,
potential-shaping boundary terms, optional dense reward, and the maximum entropy
of the normalized bounded action space. Learned critics have seen earlier
temperatures/targets, so exceeding this reference is a calibration diagnostic,
not an invariant violation or proof of the cause of task failure. Recent state
coverage can be narrow; inspect counts, rewards, native outcomes and development
transfer before deciding. There is no prescribed reset schedule or threshold.

A revise_curriculum decision may additionally include
"config_changes":{"reset_critic_heads":["new_or_retained_active_leaf_name",...]}
with one to three distinct names from its resulting leaves. This is a one-time
command, applied AFTER the requested head remap. It zeros those twin-critic and
target-critic output weights/biases and clears only their Adam states, including
their optimizer steps. Actor parameters, shared critic trunks, unselected
outputs, entropy parameter/optimizer and all other Adam states are retained.
The actor is unchanged immediately by this command; later SAC updates may change
it. Resetting sacrifices learned critic outputs and can harm productive learning.
The command is not stored as a persistent environment/reward configuration and
does not repeat at a focus change. The command sets no action means and injects
no physical states. The usual native fresh reset on any revise decision still
applies, including a learner-only revision.

Focus lifecycle is also unchanged: EVERY revise decision starts its supplied
focus_names at index zero and resets the focus start frame and completion counts,
even when only learning rate, action noise or critic outputs change. Repeating
the same queue preserves its order, not elapsed focus time or the current index.
A non-root focus then receives a new B/8 limit within the unchanged total budget.
Read training_focus.start_frame/index and the current frame before revising;
repeated revisions can postpone later focuses. To continue the currently active
focus after a revision, put that focus first and retain the desired remaining
queue ending in root. This still restarts its timer and makes a fresh native
reset. There is no parameter-only action that preserves the current episode or
elapsed focus time. keep_training preserves the focus state and performs no reset.

An unchanged objective retains valid SAC replay even when critic outputs reset;
an objective change still clears replay and uses the existing 1024-transition
warmup. Actual focus is part of this check: repeating a full queue after training
has advanced past its first focus returns to that first focus and invalidates
replay. Retaining leaf rewards alone is insufficient. To isolate a learner
operation, retain the leaves/head sources and the active focus as described above.
The unchanged planner call cap and total native-interaction budget apply. Judge
any benefit by fresh-root native development success; neither a small critic loss
nor a recalibrated Q value establishes task improvement.
'''


def validate_controls(changes, *, replay_supported=True):
    if not isinstance(changes, dict) or set(changes) - CONTROL_KEYS:
        raise ValueError('Unsupported SAC value-feedback control')
    base.validate_controls({k: v for k, v in changes.items() if k != 'reset_critic_heads'},
                           replay_supported=replay_supported)
    if 'reset_critic_heads' in changes:
        names = changes['reset_critic_heads']
        if (not isinstance(names, list) or not 1 <= len(names) <= 3
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('reset_critic_heads requires one to three unique active leaf names')


def apply_decision(curriculum, decision, *, replay_supported=True):
    if not isinstance(decision, dict):
        raise ValueError('Planner decision must be an object')
    changes = decision.get('config_changes', {})
    validate_controls(changes, replay_supported=replay_supported)
    projected = deepcopy(decision)
    if 'config_changes' in projected:
        projected['config_changes'].pop('reset_critic_heads', None)
    updated, sources, checked = base.apply_decision(curriculum, projected,
                                                   replay_supported=replay_supported)
    if 'reset_critic_heads' in changes:
        if decision['action'] != 'revise_curriculum':
            raise ValueError('Critic reset requires an explicit revise decision')
        names = changes['reset_critic_heads']
        if set(names) - {leaf['name'] for leaf in updated['leaves']}:
            raise ValueError('Critic reset must name resulting active leaves')
        checked['reset_critic_heads'] = deepcopy(names)
    return updated, sources, checked


def ask_decision(*args, **kwargs):
    return informed_planner.ask_decision(*args, **kwargs, contract=CONTRACT,
        control_validator=validate_controls, decision_validator=apply_decision,
        control_keys=CONTROL_KEYS)
