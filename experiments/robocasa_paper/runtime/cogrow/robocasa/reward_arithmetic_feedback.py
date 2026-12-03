"""Deterministic reward arithmetic for planner evidence; no learner intervention."""
import math


METRICS = ('reach', 'grasp', 'goal', 'reach_long', 'front', 'align',
           'contact', 'retreat', 'task_progress')

CONTRACT = '''

DETERMINISTIC REWARD ARITHMETIC FEEDBACK (declared continuation variant)
Read deterministic_reward_arithmetic before diagnosing geometry or exploration.
Its numbers are computed from this run's CURRENT reward coefficients, discount
and horizon. For example, .005/(1-.99) is .5, not .05. Use supplied numbers instead
of mental arithmetic. The stationary Phi scenarios are counterfactuals, NOT
measured returns or proof that any failed state is reachable or stable.

Compare quantities at the same time origin: native completion several steps
later is discounted, so an occupancy bound below the undiscounted native reward
does not by itself rule out a perverse incentive. The table isolates occupancy
and terminal native reward; it omits changing-Phi progress rewards and phase
bonuses. Training mean Phi is only a diagnostic, not a stationary-state estimate.
Use completed-episode evidence and NEW native development outcomes to decide
whether to change a control. No automatic reward change, forced reduction or
assumed improvement follows from this audit. All existing action, observation,
physics, native-success, validation and review-budget restrictions still apply.
'''


def discount_sum(gamma, steps):
    """Sum gamma**t for t=0..steps-1, without cancellation near gamma=1."""
    if steps <= 0:
        return 0.0
    return -math.expm1(steps * math.log(gamma)) / (1.0 - gamma)


def build_reward_arithmetic(curriculum, config, evidence):
    gamma = float(config['gamma'])
    coefficient = float(config.get('dense_metric_weight', 0.0))
    horizon = int(evidence['environment_prior']['horizon'])
    if not (0.0 < gamma < 1.0 and 0.0 <= coefficient <= 1.0 and horizon > 0):
        raise ValueError('Reward arithmetic requires the already validated native controls')
    phases = {row['name']: row for row in evidence.get('training_phase_statistics', [])}
    delays = sorted({1, min(25, horizon), min(100, horizon), min(250, horizon), min(500, horizon), horizon})
    leaves = []
    for leaf in curriculum['leaves']:
        reward = leaf['reward']
        weights = {name: float(reward.get(name, 0.0)) for name in METRICS}
        upper = math.fsum(weights.values())
        if any(weight < 0 for weight in weights.values()) or upper > 1.0000001:
            raise ValueError('Metric weights violate the existing curriculum contract')
        native = float(reward['native'])
        phase = phases.get(leaf['name'], {})
        mean_metrics = phase.get('mean_metrics', {})
        mean_phi = None
        if phase.get('transitions', 0) > 0 and all(name in mean_metrics for name in METRICS):
            mean_phi = math.fsum(weights[name] * float(mean_metrics[name]) for name in METRICS)
        scenarios = []
        for fraction in (.25, .5, 1.0):
            phi = fraction * upper
            scenarios.append(dict(phi=phi, fraction_of_metric_upper_bound=fraction,
                per_step_occupancy=coefficient * phi,
                infinite_discounted_occupancy=coefficient * phi / (1.0 - gamma),
                finite_native_horizon_occupancy=coefficient * phi * discount_sum(gamma, horizon)))
        leaves.append(dict(name=leaf['name'], native_reward_coefficient=native,
            metric_weights=weights, phi_upper_bound=upper,
            training_phase_transitions=phase.get('transitions', 0),
            training_mean_phi=mean_phi,
            stationary_phi_scenarios=scenarios,
            completion_delay_table=[dict(steps_until_completion=delay,
                discounted_terminal_native_reward=native * gamma ** (delay - 1),
                occupancy_upper_bound_before_completion=coefficient * upper * discount_sum(gamma, delay - 1))
                for delay in delays]))
    return dict(version='deterministic_reward_arithmetic_v1',
        curriculum_revision=curriculum['revision'], evidence_frame=evidence.get('frames'),
        gamma=gamma, native_horizon=horizon, dense_metric_weight=coefficient,
        dense_reward_scale=float(config.get('dense_reward_scale', 0.0)),
        shaping_rule=config.get('shaping_rule'),
        formulas=dict(occupancy='c*Phi*sum(gamma**t,t=0..H-1)',
                      delayed_native='native_weight*gamma**(steps_until_completion-1)'),
        scope='Current-run arithmetic only. Counterfactual stationary occupancy and delayed native terms, not measured returns; progress changes and phase bonuses excluded. No control is changed by this computation.',
        leaves=leaves)
