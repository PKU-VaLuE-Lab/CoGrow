"""Configure RoboCasa simulators, policies and training protocols for a single run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv

from cogrow.robotics.environment import RoboticsEnv
from cogrow.robotics import planner as robotics_planner
from cogrow_core.algorithms.ppo.sb3_policy import HeadActorCriticPolicy
from cogrow_core.training.robocasa_control import OnlineControl, PaperOnlineControl, write


def run(argv=None, *, paper_protocol=False, experiment=None, vec_env_class=SubprocVecEnv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", choices=["robosuite", "robocasa"], default="robosuite")
    p.add_argument("--task", required=True)
    methods = ["cogrow", "fixed", "ppo", "sac"]
    if not paper_protocol:
        methods.insert(2, "ai_prior")
        p.add_argument("--prior-scene", help="Initial native scene PNG for VLM reward generation")
        p.add_argument("--initial-ai-reward", help="Reuse a saved initial_ai_reward.json with ai_prior or cogrow")
    p.add_argument("--method", choices=methods, required=True)
    p.add_argument('--cogrow-learner', choices=['ppo','sac'], default='ppo',
                   help='Explicit CoGrow learner variant; SAC currently supports only the microwave own-entry interface')
    p.add_argument('--sac-value-feedback', action='store_true',
                   help='Explicit optional CoGrow-SAC variant: executed-action value feedback and one-shot critic-output controls')
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=524288)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--horizon", type=int)
    p.add_argument("--eval-interval", type=int, default=32768)
    p.add_argument("--dev-episodes", type=int, default=32)
    p.add_argument("--final-episodes", type=int, default=256)
    p.add_argument("--dev-seed-base", type=int, default=70_000_000)
    p.add_argument("--final-seed-base", type=int, default=120_000_000)
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--proxy", default="http://127.0.0.1:7891")
    p.add_argument("--robocasa-interface", choices=['legacy', 'informed', 'mechanics', 'frontier', 'adaptive'], default='legacy')
    p.add_argument('--native-action-likelihood', action='store_true',
                   help='RoboCasa PPO: marginal sign probabilities for native gripper/mode controls')
    p.add_argument('--native-clipped-action-likelihood', action='store_true',
                   help='Experimental: additionally marginalize continuous-action clipping; requires --native-action-likelihood')
    p.add_argument('--native-success-credit', action='store_true',
                   help='RoboCasa informed curriculum: retain full native task reward in every phase')
    p.add_argument('--planner-review-trigger', choices=['development', 'rollout'], default='development',
                   help='Rollout mode honors review delays between fixed development evaluations')
    p.add_argument('--planner-focus-handoff', choices=['immediate', 'review'], default='immediate',
                   help='Review mode waits for a pending reply before early focus graduation, within the original focus budget')
    p.add_argument("--planner-max-calls", type=int, choices=range(1,13), default=12)
    p.add_argument("--skip-final-test", action='store_true', help='Development pilot only; no final success result')
    p.add_argument('--experiment-config', default=None,
                   help='Explicit versioned common PPO prior/observation/learner candidate JSON')
    p.add_argument('--eval-workers',type=int,default=1)
    args = p.parse_args(argv)
    if (args.method == 'ai_prior' or getattr(args, 'initial_ai_reward', None)) and (
            args.benchmark != 'robocasa' or args.method not in ('ai_prior','cogrow') or args.cogrow_learner != 'ppo'):
        p.error('The AI reward prior is for RoboCasa PPO (ai_prior or cogrow)')
    args.experiment = json.loads(Path(args.experiment_config).read_text()) if args.experiment_config else experiment
    if args.sac_value_feedback and args.cogrow_learner != 'sac':
        p.error('SAC value feedback requires the explicit CoGrow-SAC learner')
    if args.cogrow_learner == 'sac' and (args.method != 'cogrow' or args.benchmark != 'robocasa'
            or args.task != 'TurnOnMicrowave' or args.robocasa_interface != 'adaptive'
            or args.num_envs != 2):
        p.error('CoGrow-SAC requires TurnOnMicrowave, the adaptive interface and two training environments')
    if args.task == 'TurnOnMicrowave' and (args.benchmark != 'robocasa'
            or args.robocasa_interface not in ('informed', 'adaptive') or args.native_action_likelihood
            or args.native_success_credit or args.native_clipped_action_likelihood):
        p.error('TurnOnMicrowave requires its informed or own-entry adapter without native-action or credit overrides')
    if args.native_action_likelihood and (args.benchmark != 'robocasa'
            or args.robocasa_interface == 'legacy' or args.method == 'sac'):
        p.error('Native action likelihood requires an informed/mechanics/frontier RoboCasa PPO method')
    if args.native_clipped_action_likelihood and not args.native_action_likelihood:
        p.error('Clipped action likelihood requires --native-action-likelihood')
    if args.native_success_credit and (args.benchmark != 'robocasa' or args.robocasa_interface == 'legacy'):
        p.error('Native success credit requires a non-legacy RoboCasa interface')
    from cogrow.robotics.selection import CANCELLED_EXIT_CODE, cancel_unselected
    if cancel_unselected(args):
        raise SystemExit(CANCELLED_EXIT_CODE)
    env_class, planner = RoboticsEnv, robotics_planner
    if args.benchmark == "robocasa":
        from cogrow.robocasa.environment import RobocasaEnv
        from cogrow.robocasa import planner as robocasa_planner
        env_class, planner = RobocasaEnv, robocasa_planner
        if args.robocasa_interface == 'informed':
            from cogrow.robocasa.informed_environment import InformedRobocasaEnv
            from cogrow.robocasa import informed_planner
            env_class, planner = InformedRobocasaEnv, informed_planner
            if args.task == 'TurnOnMicrowave':
                from cogrow.robocasa.microwave_environment import MicrowaveRobocasaEnv
                from cogrow.robocasa import microwave_planner
                env_class, planner = MicrowaveRobocasaEnv, microwave_planner
        elif args.robocasa_interface == 'mechanics':
            from cogrow.robocasa.mechanics_environment import MechanicsRobocasaEnv
            from cogrow.robocasa import mechanics_planner
            env_class, planner = MechanicsRobocasaEnv, mechanics_planner
        elif args.robocasa_interface == 'frontier':
            from cogrow.robocasa.frontier_environment import FrontierRobocasaEnv
            from cogrow.robocasa import frontier_planner
            env_class, planner = FrontierRobocasaEnv, frontier_planner
        elif args.robocasa_interface == 'adaptive':
            from cogrow.robocasa.adaptive_environment import AdaptiveRobocasaEnv
            from cogrow.robocasa import adaptive_planner
            env_class, planner = AdaptiveRobocasaEnv, adaptive_planner
            if args.task == 'TurnOnMicrowave':
                from cogrow.robocasa.microwave_frontier_environment import MicrowaveFrontierRobocasaEnv
                from cogrow.robocasa import microwave_frontier_planner
                env_class, planner = MicrowaveFrontierRobocasaEnv, microwave_frontier_planner
                if args.cogrow_learner == 'sac':
                    from cogrow.robocasa.microwave_sac_environment import MicrowaveSACRobocasaEnv
                    from cogrow.robocasa import microwave_sac_planner
                    env_class, planner = MicrowaveSACRobocasaEnv, microwave_sac_planner
                    if args.sac_value_feedback:
                        from cogrow.robocasa import microwave_sac_value_planner
                        planner = microwave_sac_value_planner
        if args.task in ('TurnOffMicrowave', 'StartCoffeeMachine'):
            if args.robocasa_interface not in ('informed', 'adaptive'):
                p.error('Button tasks require informed or adaptive interface')
            if args.native_action_likelihood or args.native_success_credit or args.native_clipped_action_likelihood:
                p.error('Button tasks retain the original Gaussian policy and native reward credit')
            from cogrow.robocasa.button_environment import ButtonRobocasaEnv, ButtonFrontierRobocasaEnv
            from cogrow.robocasa import button_planner
            env_class = ButtonFrontierRobocasaEnv if args.robocasa_interface == 'adaptive' else ButtonRobocasaEnv
            planner = button_planner
        if paper_protocol and args.experiment:
            if args.task in ('OpenDrawer', 'OpenMicrowave', 'CloseMicrowave'):
                from cogrow.robocasa.door_environment import FreshDrawerEnv, MicrowaveDoorEnv
                env_class = FreshDrawerEnv if args.task == 'OpenDrawer' else MicrowaveDoorEnv
            elif args.task == 'TurnOnStove':
                from cogrow.robocasa.stove_on_environment import StoveKnobEnv
                env_class = StoveKnobEnv
            elif args.task == 'TurnOffStove':
                from cogrow.robocasa.stove_off_environment import StoveOffEnv
                env_class = StoveOffEnv
    elif args.robocasa_interface != 'legacy':
        p.error('The informed interface is specific to RoboCasa')
    if args.experiment:
        if args.benchmark != 'robocasa' or args.method == 'sac' or args.cogrow_learner != 'ppo':
            p.error('The November 11 candidates are matched RoboCasa PPO arms')
        from cogrow.robocasa import optimization_planner
        planner = optimization_planner
    if args.task not in planner.TASKS:
        p.error(f"{args.task} is not a supported {args.benchmark} task")
    if args.horizon is None:
        if args.benchmark == "robocasa":
            from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS
            args.horizon = ATOMIC_TASK_DATASETS[args.task]["horizon"]
        else:
            args.horizon = 300
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    curriculum = planner.initial_curriculum(args.task)
    config = dict(learning_rate=2e-4, gamma=.99, gae_lambda=.8, entropy_coef=.01,
                  dense_reward_scale=.01, frontier_reset_probability=.9,
                  frontier_replay_supported=env_class.frontier_replay_supported)
    if args.benchmark == "robocasa":
        config.update(dense_reward_scale=1.0, frontier_reset_probability=0.0)
        if args.robocasa_interface in ('informed', 'mechanics', 'frontier', 'adaptive'):
            config.update(distance_scale=.5, front_offset=.12, dense_metric_weight=0.)
        if args.native_action_likelihood:
            config['native_action_likelihood'] = True
        if args.native_clipped_action_likelihood:
            config['native_clipped_action_likelihood'] = True
        if args.native_success_credit:
            config['native_success_credit'] = True
    if args.cogrow_learner == 'sac':
        config.pop('gae_lambda')
        config.pop('entropy_coef')
        config.update(learning_rate=3e-4,sac_target_entropy=-12.)
    if args.experiment:
        config.update(args.experiment['config'])
        reward = curriculum['leaves'][0]['reward']
        reward.update({k:0. for k in planner.METRICS})
        reward.update(args.experiment['initial_weights'])
        reward['native'] = 1.
        planner.validate_curriculum(curriculum)
        planner.validate_controls({k:v for k,v in config.items() if k in planner.CONTROL_KEYS},
                                  replay_supported=env_class.frontier_replay_supported)
    def save_initial_settings():
        write(args.output / "settings.json", {**vars(args), "output": str(args.output),
             "initial_curriculum": curriculum, "initial_config": config})

    if paper_protocol:
        save_initial_settings()
    reward_mode = "sparse" if args.method == "ppo" else "dense" if args.method == "sac" else "curriculum"
    if args.benchmark == "robocasa" and args.method == "sac":
        reward_mode = "curriculum"  # Same fixed generic prior as the PPO control arm.
    def make():
        return env_class(args.task, curriculum, config, reward_mode=reward_mode,
                           horizon=args.horizon, training=True)
    env = vec_env_class([make for _ in range(args.num_envs)], start_method="spawn")
    eval_env = callback = None
    try:
        eval_env = env_class(args.task, curriculum, config, reward_mode=reward_mode,
                               horizon=args.horizon, training=False)
        prior = eval_env.get_prior()
        if args.experiment:
            from cogrow.robocasa.optimization import enrich_prior
            prior = enrich_prior(prior, args.experiment)
        if args.method == 'ai_prior' or getattr(args, 'initial_ai_reward', None):
            from cogrow.robocasa.initial_reward import initial_weights
            reward = curriculum['leaves'][0]['reward']
            facts = {k:v for k,v in prior.items() if k not in ('optimization_protocol','native_source_file')}
            rule = {k:config[k] for k in ('shaping_rule','gamma','dense_reward_scale',
                    'dense_metric_weight','distance_scale','front_offset') if k in config}
            rule.setdefault('shaping_rule', 'potential')
            rule['formula'] = ('native + scale*(Phi_next-Phi) + dense_metric_weight*Phi_next'
                               if rule['shaping_rule']=='progress' else
                               'native + scale*(gamma*Phi_next-Phi) + dense_metric_weight*Phi_next; '
                               'discounted potential uses zero next potential on termination')
            weights = initial_weights(args.task, facts, set(reward)-{'phase_bonus','native'}, rule,
                                      args.output, args.model, args.proxy, args.initial_ai_reward, args.prior_scene)
            reward.update(weights, native=1., phase_bonus=0.)
            planner.validate_curriculum(curriculum)
            env.env_method('set_curriculum', curriculum, config)
            eval_env.set_curriculum(curriculum, config)
            if 'optimization_protocol' in prior:
                prior['optimization_protocol'] = {**prior['optimization_protocol'], 'initial_weights':weights}
        if not paper_protocol:
            save_initial_settings()
        write(args.output / "environment_prior.json", prior)
        if args.eval_workers>1:
            if args.method=='sac' or args.cogrow_learner!='ppo':
                raise ValueError('Parallel evaluator currently supports the matched PPO arms')
            from cogrow.robotics.vector_evaluation import ParallelNativeEvaluation
            eval_env=ParallelNativeEvaluation(eval_env,env_class,args.task,curriculum,config,reward_mode,
                args.horizon,args.eval_workers,args.output)
        if args.method == "sac" or args.cogrow_learner == 'sac':
            policy_kwargs = dict(net_arch=[128,128])
            if args.robocasa_interface in ('informed', 'mechanics', 'frontier', 'adaptive'):
                from cogrow.robocasa.informed_policy import InformedExtractor
                policy_kwargs['features_extractor_class'] = InformedExtractor
            learner_class, policy_class = SAC, 'MultiInputPolicy'
            if args.cogrow_learner == 'sac':
                from cogrow.robocasa.sac_policy import SharedRoutedSACPolicy
                from cogrow.robotics.sac_control import ObjectiveAwareSAC
                learner_class, policy_class = ObjectiveAwareSAC, SharedRoutedSACPolicy
            model = learner_class(policy_class, env, learning_rate=3e-4, gamma=.99,
                        buffer_size=100000, learning_starts=10000, batch_size=256,
                        train_freq=1, gradient_steps=-1, seed=args.seed, device=args.device,
                        policy_kwargs=policy_kwargs, verbose=0)
        else:
            policy_class = HeadActorCriticPolicy
            if args.robocasa_interface in ('informed', 'mechanics', 'frontier', 'adaptive'):
                from cogrow.robocasa.informed_policy import InformedHeadPolicy
                policy_class = InformedHeadPolicy
            if args.native_action_likelihood:
                from cogrow.robocasa.native_action_policy import NativeActionHeadPolicy
                policy_class = NativeActionHeadPolicy
            if args.native_clipped_action_likelihood:
                from cogrow.robocasa.clipped_action_policy import NativeClippedActionHeadPolicy
                policy_class = NativeClippedActionHeadPolicy
            learner = (args.experiment or {}).get('learner', {})
            if args.experiment and args.experiment.get('observation') == 'compact_geometry':
                from cogrow.robocasa.optimization import CompactGeometryHeadPolicy
                policy_class = CompactGeometryHeadPolicy
            model = PPO(policy_class, env, learning_rate=config['learning_rate'], n_steps=learner.get('n_steps',256),
                        batch_size=learner.get('batch_size',256), n_epochs=learner.get('n_epochs',4),
                        gamma=config['gamma'], gae_lambda=config['gae_lambda'],
                        clip_range=.2, ent_coef=config['entropy_coef'], vf_coef=.5, max_grad_norm=1.,
                        seed=args.seed, device=args.device, policy_kwargs=dict(log_std_init=-.5), verbose=0)
            if args.experiment:
                from cogrow.robocasa.informed_policy import apply_exploration_controls
                apply_exploration_controls(model.policy, curriculum, args.experiment.get('initial_exploration', {}))
                initial_hash=hashlib.sha256()
                for key,value in sorted(model.policy.state_dict().items()):
                    initial_hash.update(key.encode());initial_hash.update(value.detach().cpu().numpy().tobytes())
                write(args.output/'learner_runtime.json', dict(
                    n_envs=args.num_envs,n_steps=model.n_steps,batch_size=model.batch_size,n_epochs=model.n_epochs,
                    policy_class=type(model.policy).__name__,
                    initial_stds=model.policy.log_std.detach().exp().cpu().tolist(),
                    parameter_count=sum(p.numel() for p in model.policy.parameters()),
                    initial_parameters_sha256=initial_hash.hexdigest()))
        model.set_logger(configure(str(args.output / "sb3"), ["csv"]))
        if args.cogrow_learner == 'sac':
            runtime = dict(
                learner=('shared_trunk_SAC_value_feedback_v1' if args.sac_value_feedback else 'shared_trunk_SAC_v1'),model_class=type(model).__name__,
                policy_class=type(model.policy).__name__,
                parameter_count_including_targets=sum(parameter.numel() for parameter in model.policy.parameters()),
                entropy_temperature_parameters=int(model.log_ent_coef.numel()),
                hidden_sizes=[128,128],phase_head_capacity=model.policy.capacity,
                learning_rate=model.learning_rate,gamma=model.gamma,
                initial_entropy_temperature=float(model.log_ent_coef.detach().exp().cpu()),
                target_entropy=float(model.target_entropy),learning_starts=model.learning_starts,
                replay_capacity_transitions=model.replay_buffer.buffer_size*model.n_envs,
                batch_size=model.batch_size,train_frequency=model.train_freq.frequency,
                train_frequency_unit=model.train_freq.unit.value,gradient_steps=model.gradient_steps,
                revision_warmup_transitions=model.revision_warmup_transitions,
                control_stride=512,initial_replay_probability=config['frontier_reset_probability'])
            if args.sac_value_feedback:
                runtime['critic_value_feedback'] = dict(window_transitions=1024,
                    initial_resets=0, reset_requires_planner_command=True,
                    data_source='Executed policy-driven training transitions; no extra draws or environment interactions',
                    reset_scope='Selected critic and target outputs and their Adam states; actor/shared trunks/entropy retained')
            write(args.output/'learner_runtime.json', runtime)
        callback_class = PaperOnlineControl if paper_protocol else OnlineControl
        if args.cogrow_learner == 'sac':
            from cogrow.robotics.sac_control import SACOnlineControl
            callback_class = SACOnlineControl
            if args.sac_value_feedback:
                from cogrow.robotics.sac_value_control import SACValueOnlineControl
                callback_class = SACValueOnlineControl
        callback = callback_class(args, curriculum, config, eval_env, planner=planner)
        model.learn(args.total_steps, callback=callback)
        callback.finish()
    finally:
        if callback is not None and callback.pool is not None:
            callback.pool.shutdown(wait=True)
        env.close()
        if eval_env is not None:
            eval_env.close()
