import importlib.util
import jax
import jax.numpy as jnp
import numpy as np
import optax
from typing import NamedTuple
from flax.training.train_state import TrainState
from craftax.craftax_env import make_craftax_flow_env_from_name
from .models.actor_critic import (ActorCritic, ActorCriticConv, ActorCriticMoE,
    ActorCriticMoEImproved, ActorCriticMoEFrameStack, ActorCriticMoEShared, ActorCriticMoEGV)
from .wrappers import LogWrapper, OptimisticResetVecEnvWrapper, BatchEnvWrapper, AutoResetEnvWrapper

class Transition(NamedTuple):
    done: jnp.ndarray  # task_done (task completed OR killed)
    episode_done: jnp.ndarray  # flow_done (killed OR reached final task)
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    next_obs: jnp.ndarray
    info: jnp.ndarray
    player_state: jnp.ndarray
    inventory: jnp.ndarray
    # Global value fields (only used when use_global_value=True)
    value_g: jnp.ndarray  # Global value at current state
    next_value_g: jnp.ndarray  # Global value at next state (for GAE bootstrap)

def make_train(config, prev_model_state=None, return_test_network=False):
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_ENVS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    if config["MODULE_PATH"]:
        module_path = config["MODULE_PATH"]
        module_name = "reward_and_state"
        spec = importlib.util.spec_from_file_location(module_name, module_path)

        # Step 3: Create a new module based on the spec
        module = importlib.util.module_from_spec(spec)

        # Step 4: Execute the module in its own namespace
        # Note: This actually runs the module code and initializes any variables/functions
        spec.loader.exec_module(module)
        # module = importlib.import_module(module_name)
        module_dict = module.__dict__
    else:
        module_dict = None
    env = make_craftax_flow_env_from_name(
        config["ENV_NAME"], not config["USE_OPTIMISTIC_RESETS"], module_dict
    )
    env_params = env.default_params

    # Update env_params with intrinsics_reward setting
    intrinsics_reward = config.get("INTRINSICS_REWARD", False)
    if hasattr(env_params, "intrinsics_reward"):
        env_params = env_params.replace(intrinsics_reward=intrinsics_reward)

    heads, num_heads = env.heads_info

    heads = list(heads)
    task_to_skill_index = jnp.array(env.task_to_skill_index)
    num_tasks_ = len(task_to_skill_index)

    def map_player_state_to_skill(player_state):
        # Create a one-hot encoding of task_to_skill_index
        player_state_one_hot = jnp.eye(num_tasks_)[player_state]
        player_skill = (player_state_one_hot @ task_to_skill_index).astype(jnp.int32)

        return player_skill

    num_tasks = env.num_tasks

    env = LogWrapper(env)
    if config["USE_OPTIMISTIC_RESETS"]:
        env = OptimisticResetVecEnvWrapper(
            env,
            num_envs=config["NUM_ENVS"],
            reset_ratio=min(config["OPTIMISTIC_RESET_RATIO"], config["NUM_ENVS"]),
        )
    else:
        env = AutoResetEnvWrapper(env)
        env = BatchEnvWrapper(env, num_envs=config["NUM_ENVS"])

    def linear_schedule(count):
        frac = (
            1.0
            - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]))
            / config["NUM_UPDATES"]
        )
        return config["LR"] * frac

    if prev_model_state is not None:
        prev_state = prev_model_state
    else:
        prev_state = {}

    def param_updater(new_state):
        if "params" not in prev_state:
            return new_state
        for key, value in prev_state["params"]["params"].items():
            new_state["params"][key] = value
        return new_state

    def _create_network(num_heads):
        """Create network based on config NETWORK_TYPE."""
        network_type = config.get("NETWORK_TYPE", "moe")
        use_swiglu = config.get("USE_SWIGLU", False)
        num_shared_layers = config.get("NUM_SHARED_LAYERS", 0)
        use_global_value = config.get("USE_GLOBAL_VALUE", False)

        # If global value is enabled, use the GV variant (based on moe_shared)
        if use_global_value:
            return ActorCriticMoEGV(
                action_dim=env.action_space(env_params).n,
                layer_width=config["LAYER_SIZE"],
                num_layers=4,
                num_tasks=num_heads,
                num_shared_layers=num_shared_layers,
                use_improved=True,
            )
        elif network_type == "moe_improved":
            return ActorCriticMoEImproved(
                action_dim=env.action_space(env_params).n,
                layer_width=config["LAYER_SIZE"],
                num_layers=4,
                num_tasks=num_heads,
                use_swiglu=use_swiglu,
            )
        elif network_type == "moe_shared":
            return ActorCriticMoEShared(
                action_dim=env.action_space(env_params).n,
                layer_width=config["LAYER_SIZE"],
                num_layers=4,
                num_tasks=num_heads,
                num_shared_layers=num_shared_layers,
                use_improved=True,  # Always use improved blocks for shared
            )
        else:  # default: "moe"
            return ActorCriticMoE(
                action_dim=env.action_space(env_params).n,
                layer_width=config["LAYER_SIZE"],
                num_layers=4,
                num_tasks=num_heads,
            )

    if return_test_network:
        network = _create_network(num_heads)
        return network

    def train(rng):
        # INIT NETWORK
        if "Symbolic" in config["ENV_NAME"]:
            network = _create_network(num_heads)
        else:
            assert 0, "Not implemented atm"

        # Check if we're doing continuation (full TrainState with optimizer) vs new expert (just params)
        is_continuation = prev_model_state is not None and hasattr(prev_model_state, 'opt_state')

        if is_continuation:
            # Continuation: use the restored TrainState directly to preserve optimizer state
            train_state = prev_model_state
        else:
            # New expert or fresh training: create new TrainState with fresh optimizer
            rng, _rng = jax.random.split(rng)
            init_x = jnp.zeros((1, *env.observation_space(env_params).shape))
            init_states = jnp.zeros((1,), dtype=jnp.int32)
            network_params = network.init(_rng, init_x, init_states)
            network_params = jax.pure_callback(
                param_updater, network_params, network_params,
                vmap_method='sequential'
            )
            if config["ANNEAL_LR"]:
                tx = optax.chain(
                    optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                    optax.adam(learning_rate=linear_schedule, eps=1e-5),
                )
            else:
                tx = optax.chain(
                    optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                    optax.adam(config["LR"], eps=1e-5),
                )
            train_state = TrainState.create(
                apply_fn=network.apply,
                params=network_params,
                tx=tx,
            )

        ex_state = {}

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        obsv, env_state = env.reset(_rng, env_params)
        # Initialize per-env latest snapshot tracking
        ex_state = {
            **ex_state,
            "best_player_state": env_state.env_state.player_state,
            "latest_obs": obsv,
            "latest_inner_state": env_state.env_state,
            "skill_steps": jnp.zeros((config["NUM_ENVS"],), dtype=jnp.int32),
        }

        # Initialize PopArt statistics for global value (if enabled)
        if config.get("USE_GLOBAL_VALUE", False):
            ex_state["popart_mean_g"] = jnp.float32(0.0)
            ex_state["popart_std_g"] = jnp.float32(1.0)

        # Helper to mask-broadcast over leading env dimension
        def apply_mask(mask, new, old):
            m = mask
            while m.ndim < new.ndim:
                m = m[..., None]
            return jnp.where(m, new, old)

        # Update 'latest snapshot' when player_state increases
        def update_latest_snapshot(ex_state, env_state, obs):
            new_player_state = env_state.env_state.player_state
            prev_best = ex_state["best_player_state"]

            # For progressive curriculum, only track snapshots up to current frontier
            if config.get("PROGRESSIVE_RESET_CURRICULUM", False):
                current_reset_state = ex_state.get("progressive_reset_state", 0)
                is_relevant = new_player_state <= current_reset_state
                improved = jnp.logical_and(new_player_state > prev_best, is_relevant)
            else:
                improved = new_player_state > prev_best

            latest_obs = apply_mask(improved, obs, ex_state["latest_obs"])
            latest_inner = jax.tree.map(
                lambda n, o: apply_mask(improved, n, o),
                env_state.env_state,
                ex_state["latest_inner_state"],
            )
            best = jnp.where(improved, new_player_state, prev_best)
            return {
                **ex_state,
                "best_player_state": best,
                "latest_obs": latest_obs,
                "latest_inner_state": latest_inner,
            }

        # TRAIN LOOP
        def _update_step(runner_state, unused):
            # COLLECT TRAJECTORIES
            def _env_step(runner_state, unused):
                (
                    train_state,
                    env_state,
                    last_obs,
                    ex_state,
                    rng,
                    update_step,
                ) = runner_state

                # SELECT ACTION
                player_state = env_state.env_state.player_state
                state_skill = map_player_state_to_skill(player_state)
                inv = env_state.env_state.inventory

                rng, _rng = jax.random.split(rng)
                # Network returns (pi, value) or (pi, value, value_g) depending on use_global_value
                use_global_value = config.get("USE_GLOBAL_VALUE", False)
                if use_global_value:
                    pi, value, value_g = network.apply(train_state.params, last_obs, state_skill)
                else:
                    pi, value = network.apply(train_state.params, last_obs, state_skill)
                    value_g = jnp.zeros_like(value)  # Placeholder
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)

                # Capture monsters_killed BEFORE step (env_state is reset state after step when done=True)
                # Only available in full Craftax, not Craftax-Classic
                is_classic = "Classic" in config["ENV_NAME"]
                if not is_classic:
                    monsters_killed_prev = env_state.env_state.monsters_killed

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                obsv, env_state, reward, episode_done, info = env.step(
                    _rng, env_state, action, env_params
                )
                # episode_done = killed OR reached final task (actual episode termination)
                # done = task_done (task completed OR killed) - used for skill transitions
                done = info["task_done"]

                # Per-skill time limit
                skill_steps = ex_state["skill_steps"] + 1
                max_steps = config.get("MAX_EPISODE_STEPS", 100000)
                time_limit_reached = skill_steps >= max_steps
                done = jnp.logical_or(done, time_limit_reached)
                
                # Reset step counter on done
                skill_steps = skill_steps * (1 - done)
                ex_state["skill_steps"] = skill_steps
                
                info["time_limit_reached"] = time_limit_reached

                # Track latest snapshot whenever the environment "state" increases
                ex_state = update_latest_snapshot(ex_state, env_state, obsv)

                # If this step terminated and reset to 0, optionally restore to latest snapshot.
                # Otherwise, keep the reset and also reset the snapshot to this new 0 state.
                player_state_after = env_state.env_state.player_state
                was_zero_reset = jnp.logical_and(done, player_state_after == 0)

                # Track actual transition outcomes BEFORE optimistic reset
                # These are needed for success/failure metrics later
                actual_success_transition = jnp.logical_and(
                    done, player_state_after == (player_state + 1)
                )
                actual_failure_transition = jnp.logical_and(
                    done, player_state_after == 0
                )
                info["was_success_transition"] = actual_success_transition
                info["was_failure_transition"] = actual_failure_transition

                # Track gnomish ladder unlock (monsters_killed[:, 1] >= 8 means dungeon floor cleared)
                # Use pre-step state; aggregation handles episode-end masking via returned_episode
                # Only available in full Craftax, not Craftax-Classic
                if not is_classic:
                    gnomish_ladder_unlocked = (monsters_killed_prev[:, 1] >= 8).astype(jnp.float32) * 100.0
                    info["Achievements/gnomish_ladder_unlock"] = gnomish_ladder_unlocked

                # Optionally only enable latest-reset on specific skill(s)
                if config.get("PROGRESSIVE_RESET_CURRICULUM", False):
                    # Progressive curriculum: goal is advancing from current_reset_state to current_reset_state+1
                    # This prevents bias from only resetting failures
                    current_reset_state = ex_state.get("progressive_reset_state", 0)
                    was_goal_state = jnp.logical_and(done, player_state_after == current_reset_state + 1)
                    zero_or_goal = jnp.logical_or(was_zero_reset, was_goal_state)
                    # Reset environments at or past the current frontier
                    at_or_past_current = player_state >= current_reset_state
                    reset_gate = jnp.logical_and(zero_or_goal, at_or_past_current)
                elif config.get("LATEST_RESET_FRONTIER_ONLY", False):
                    # Original: only reset at frontier (last) skill
                    was_goal_state = jnp.logical_and(done, player_state_after == config["SUCCESS_STATE_INDEX"])
                    zero_or_goal = jnp.logical_or(was_zero_reset, was_goal_state)
                    frontier_state = config["SUCCESS_STATE_INDEX"] - 1
                    on_frontier = player_state == frontier_state
                    reset_gate = jnp.logical_and(zero_or_goal, on_frontier)
                else:
                    was_goal_state = jnp.logical_and(done, player_state_after == config["SUCCESS_STATE_INDEX"])
                    zero_or_goal = jnp.logical_or(was_zero_reset, was_goal_state)
                    reset_gate = zero_or_goal
                if config.get("LATEST_RESET_PROB", 0.0) > 0:
                    rng, rng_choice = jax.random.split(rng)
                    choose_latest = jax.random.bernoulli(
                        rng_choice,
                        p=config["LATEST_RESET_PROB"],
                        shape=reset_gate.shape,
                    )
                    use_latest = jnp.logical_and(reset_gate, choose_latest)
                else:
                    use_latest = jnp.zeros_like(reset_gate, dtype=jnp.bool_)

                keep_reset = jnp.logical_and(reset_gate, jnp.logical_not(use_latest))

                # Apply chosen next state/obs
                latest_inner = ex_state["latest_inner_state"]
                env_inner_selected = jax.tree.map(
                    lambda latest, cur: apply_mask(use_latest, latest, cur),
                    latest_inner,
                    env_state.env_state,
                )
                env_state = env_state.replace(env_state=env_inner_selected)
                obsv = apply_mask(use_latest, ex_state["latest_obs"], obsv)

                # Optionally rebase snapshot to the new 0 state when we keep the reset
                if config.get("LATEST_RESET_REBASE_ON_FRESH", True):
                    ex_state = {
                        **ex_state,
                        "best_player_state": apply_mask(
                            keep_reset, player_state_after, ex_state["best_player_state"]
                        ),
                        "latest_obs": apply_mask(
                            keep_reset, obsv, ex_state["latest_obs"]
                        ),
                        "latest_inner_state": jax.tree.map(
                            lambda new, old: apply_mask(keep_reset, new, old),
                            env_state.env_state,
                            ex_state["latest_inner_state"],
                        ),
                    }

                # Compute next_value_g for GAE bootstrap (value of next state)
                if use_global_value:
                    next_state_skill = map_player_state_to_skill(env_state.env_state.player_state)
                    _, _, next_value_g = network.apply(train_state.params, obsv, next_state_skill)
                else:
                    next_value_g = jnp.zeros_like(value)  # Placeholder

                transition = Transition(
                    done=done,
                    episode_done=episode_done,
                    action=action,
                    value=value,
                    reward=reward,
                    log_prob=log_prob,
                    obs=last_obs,
                    next_obs=obsv,
                    info=info,
                    player_state=player_state,
                    inventory=inv,
                    value_g=value_g,
                    next_value_g=next_value_g,
                )
                runner_state = (
                    train_state,
                    env_state,
                    obsv,
                    ex_state,
                    rng,
                    update_step,
                )
                return runner_state, transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )

            # CALCULATE ADVANTAGE
            (
                train_state,
                env_state,
                last_obs,
                ex_state,
                rng,
                update_step,
            ) = runner_state
            state_skill = map_player_state_to_skill(env_state.env_state.player_state)
            use_global_value = config.get("USE_GLOBAL_VALUE", False)
            gae_use_episode_done = config.get("GAE_USE_EPISODE_DONE", False)
            # GAE bootstrap is disabled when using episode_done (they're mutually exclusive approaches)
            use_gae_bootstrap = (
                config.get("USE_GLOBAL_VALUE_GAE_BOOTSTRAP", True) and
                use_global_value and
                not gae_use_episode_done
            )
            if use_global_value:
                _, last_val, last_val_g = network.apply(train_state.params, last_obs, state_skill)
            else:
                _, last_val = network.apply(train_state.params, last_obs, state_skill)
                last_val_g = jnp.zeros_like(last_val)

            # Get PopArt stats for denormalizing global value
            popart_mean_g = ex_state.get("popart_mean_g", jnp.float32(0.0))
            popart_std_g = ex_state.get("popart_std_g", jnp.float32(1.0))

            def _calculate_gae(traj_batch, last_val, last_val_g, popart_mean_g, popart_std_g):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    # Use episode_done for GAE when configured (allows value propagation across skills)
                    if gae_use_episode_done:
                        done = transition.episode_done
                    else:
                        done = transition.done  # task_done
                    value, reward = transition.value, transition.reward
                    # Standard GAE without bootstrap
                    if not use_gae_bootstrap:
                        # When task completes (transition.done) but episode continues (not episode_done),
                        # clamp next_value and gae to be non-negative - succeeding should never be penalized
                        if gae_use_episode_done:
                            task_success = jnp.logical_and(transition.done, jnp.logical_not(transition.episode_done))
                            next_value_used = jnp.where(task_success, jnp.maximum(next_value, 0.0), next_value)
                            gae_used = jnp.where(task_success, jnp.maximum(gae, 0.0), gae)
                        else:
                            next_value_used = next_value
                            gae_used = gae
                        delta = reward + config["GAMMA"] * next_value_used * (1 - done) - value
                        gae = (
                            delta
                            + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae_used
                        )
                    else:
                        # GAE with global value bootstrap on success transitions
                        was_success = transition.info["was_success_transition"]
                        # Denormalize next_value_g for bootstrap
                        next_value_g_denorm = transition.next_value_g * popart_std_g + popart_mean_g
                        # On success: bootstrap with global value; otherwise: standard GAE
                        bootstrap_value = jnp.where(
                            was_success,
                            next_value_g_denorm,  # Bootstrap with global value on success
                            next_value * (1 - done)  # Standard: zero if done, else next_value
                        )
                        delta = reward + config["GAMMA"] * bootstrap_value - value
                        # On success transitions, don't reset GAE (continue accumulating)
                        gae_done = jnp.where(was_success, 0.0, done)
                        gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - gae_done) * gae
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val, last_val_g, popart_mean_g, popart_std_g)

            # Calculate global value targets (for auxiliary loss)
            if use_global_value:
                def _calculate_gae_global(traj_batch, last_val_g, popart_mean_g, popart_std_g):
                    """Calculate targets for global value head (full episode returns)."""
                    def _get_advantages_global(gae_and_next_value, transition):
                        gae, next_value_g = gae_and_next_value
                        # Global value uses episode_done (actual episode termination)
                        episode_done = transition.episode_done
                        value_g = transition.value_g
                        reward = transition.reward
                        # Denormalize for target computation
                        next_value_g_denorm = next_value_g * popart_std_g + popart_mean_g
                        delta = reward + config["GAMMA"] * next_value_g_denorm * (1 - episode_done) - (value_g * popart_std_g + popart_mean_g)
                        gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - episode_done) * gae
                        return (gae, value_g), gae

                    _, advantages_g = jax.lax.scan(
                        _get_advantages_global,
                        (jnp.zeros_like(last_val_g), last_val_g),
                        traj_batch,
                        reverse=True,
                    )
                    # Targets in normalized space
                    targets_g_denorm = advantages_g + traj_batch.value_g * popart_std_g + popart_mean_g
                    targets_g = (targets_g_denorm - popart_mean_g) / jnp.maximum(popart_std_g, 1e-6)
                    return advantages_g, targets_g

                advantages_g, targets_g = _calculate_gae_global(traj_batch, last_val_g, popart_mean_g, popart_std_g)
            else:
                advantages_g = jnp.zeros_like(advantages)
                targets_g = jnp.zeros_like(targets)

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(carry, batch_info):
                    train_state, agg = carry
                    traj_batch, advantages, targets, targets_g = batch_info

                    # Policy/value network
                    def _loss_fn(params, traj_batch, gae, targets, targets_g):
                        # RERUN NETWORK
                        state_skill = map_player_state_to_skill(traj_batch.player_state)
                        use_global_value = config.get("USE_GLOBAL_VALUE", False)
                        if use_global_value:
                            pi, value, value_g = network.apply(params, traj_batch.obs, state_skill)
                        else:
                            pi, value = network.apply(params, traj_batch.obs, state_skill)
                            value_g = jnp.zeros_like(value)
                        log_prob = pi.log_prob(traj_batch.action)

                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss_per_sample = 0.5 * jnp.maximum(value_losses, value_losses_clipped)

                        # CALCULATE ACTOR LOSS
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        # Advantage normalization: per-skill (optional) or global
                        gae_raw = gae
                        # Skill ids for optional per-skill ops and frontier weighting
                        skill_ids = map_player_state_to_skill(traj_batch.player_state)
                        if config.get("PER_SKILL_ADV_NORM", False):
                            eps = 1e-8
                            # Per-skill counts, sums, and sums of squares
                            counts = jnp.bincount(skill_ids, length=num_heads)
                            sum_adv = jnp.bincount(skill_ids, weights=gae, length=num_heads)
                            sum_sq = jnp.bincount(
                                skill_ids, weights=gae * gae, length=num_heads
                            )
                            mean = sum_adv / jnp.maximum(counts, 1)
                            var = sum_sq / jnp.maximum(counts, 1) - mean * mean
                            std = jnp.sqrt(jnp.maximum(var, eps))

                            per_mean = mean[skill_ids]
                            per_std = jnp.maximum(std[skill_ids], eps)
                            gae_per = (gae - per_mean) / per_std

                            # Fallback to global when per-skill sample count is too small
                            min_count = config.get("PER_SKILL_ADV_MIN_COUNT", 32)
                            sample_counts = counts[skill_ids]
                            gae_global = (gae - gae.mean()) / (gae.std() + eps)
                            gae = jnp.where(sample_counts >= min_count, gae_per, gae_global)
                            # Optional clipping to suppress heavy tails on tiny groups
                            gae = jnp.clip(gae, -5.0, 5.0)
                        else:
                            gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config["CLIP_EPS"],
                                1.0 + config["CLIP_EPS"],
                            )
                            * gae
                        )
                        loss_actor_per_sample = -jnp.minimum(loss_actor1, loss_actor2)

                        # Per-skill dynamic balancing: upweight skills inversely to their minibatch share
                        if config.get("PER_SKILL_BALANCE", True):
                            num_samples = skill_ids.shape[0]
                            per_skill_counts = jnp.bincount(skill_ids, length=num_heads).astype(jnp.int32)
                            threshold = jnp.int32(config.get("PER_SKILL_BALANCE_THRESHOLD", 64))
                            cap = jnp.float32(config.get("PER_SKILL_BALANCE_CAP", 4.0))
                            # scale_k = clip(num_samples / count_k, 1, cap) if count_k >= threshold else 1
                            counts_f = jnp.maximum(per_skill_counts.astype(jnp.float32), 1.0)
                            raw_scale = jnp.clip(num_samples / counts_f, 1.0, cap)
                            enable = (per_skill_counts >= threshold).astype(jnp.float32)
                            per_skill_scale = 1.0 + (raw_scale - 1.0) * enable
                            weights = per_skill_scale[skill_ids]
                        else:
                            weights = jnp.ones_like(loss_actor_per_sample, dtype=jnp.float32)
                        weight_sum = jnp.maximum(weights.sum(), 1.0)

                        # Weighted means for actor/value losses
                        loss_actor = (weights * loss_actor_per_sample).sum() / weight_sum
                        value_loss = (weights * value_loss_per_sample).sum() / weight_sum
                        entropy = pi.entropy().mean()

                        # Global value loss (auxiliary task)
                        if use_global_value:
                            value_loss_g = 0.5 * jnp.square(value_g - targets_g).mean()
                            global_value_coeff = config.get("GLOBAL_VALUE_COEFF", 0.1)
                        else:
                            value_loss_g = jnp.float32(0.0)
                            global_value_coeff = 0.0

                        total_loss = (
                            loss_actor
                            + config["VF_COEF"] * value_loss
                            + global_value_coeff * value_loss_g
                            - config["ENT_COEF"] * entropy
                        )
                        # Per-skill diagnostics (computed on raw, unnormalized advantages)
                        eps = 1e-8
                        skill_ids = map_player_state_to_skill(traj_batch.player_state)
                        counts = jnp.bincount(skill_ids, length=num_heads).astype(jnp.float32)
                        # approx KL using action log-probs
                        approx_kl = (traj_batch.log_prob - log_prob)
                        entropies = pi.entropy()
                        vloss_per_sample = value_loss_per_sample
                        adv_sum = jnp.bincount(skill_ids, weights=gae_raw, length=num_heads)
                        adv_sq_sum = jnp.bincount(skill_ids, weights=gae_raw * gae_raw, length=num_heads)
                        kl_sum = jnp.bincount(skill_ids, weights=approx_kl, length=num_heads)
                        ent_sum = jnp.bincount(skill_ids, weights=entropies, length=num_heads)
                        vloss_sum = jnp.bincount(
                            skill_ids, weights=vloss_per_sample, length=num_heads
                        )

                        return total_loss, (
                            value_loss,
                            value_loss_g,
                            loss_actor,
                            entropy,
                            kl_sum,
                            ent_sum,
                            vloss_sum,
                            adv_sum,
                            adv_sq_sum,
                            counts,
                        )

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    (out, grads) = grad_fn(
                        train_state.params, traj_batch, advantages, targets, targets_g
                    )
                    total_loss, (
                        _vl,
                        _vl_g,
                        _la,
                        _ent,
                        kl_sum,
                        ent_sum,
                        vloss_sum,
                        adv_sum,
                        adv_sq_sum,
                        counts,
                    ) = out
                    
                    # --- STABILIZATION: Min Transition Count Masking ---
                    # 1. Identify active skills (enough samples to be stable)
                    min_count = config.get("MIN_TRANSITION_COUNT", 32)
                    active_skills_mask = (counts >= min_count) # Shape: [num_heads]
                    
                    # 2. Apply gradients to get CANDIDATE new state
                    new_train_state = train_state.apply_gradients(grads=grads)
                    
                    # 3. Masking: Keep old state for inactive skills
                    # We must mask both params and opt_state to prevent momentum drift
                    def mask_update_fn(path, new_leaf, old_leaf):
                        # Path is a tuple of dict keys / sequence indices
                        # Example path: ('params', 'actor_networks', '0', 'layers_0', 'kernel')
                        skill_idx = None
                        for i, key in enumerate(path):
                            if key in ['actor_networks', 'critic_networks'] and i + 1 < len(path):
                                try:
                                    # Flax stores list submodules as string indices '0', '1', ...
                                    skill_idx = int(path[i+1])
                                    break
                                except ValueError:
                                    pass
                        
                        if skill_idx is not None:
                            # If skill is active, use new_leaf. Else use old_leaf.
                            is_active = active_skills_mask[skill_idx]
                            return jnp.where(is_active, new_leaf, old_leaf)
                        
                        # For shared parameters or non-network params, update normally
                        return new_leaf

                    train_state = jax.tree_util.tree_map_with_path(
                        mask_update_fn, new_train_state, train_state
                    )

                    # Update aggregation
                    agg = {
                        "kl_sum": agg["kl_sum"] + kl_sum,
                        "ent_sum": agg["ent_sum"] + ent_sum,
                        "vloss_sum": agg["vloss_sum"] + vloss_sum,
                        "vloss_g_sum": agg["vloss_g_sum"] + _vl_g,
                        "adv_sum": agg["adv_sum"] + adv_sum,
                        "adv_sq_sum": agg["adv_sq_sum"] + adv_sq_sum,
                        "count_sum": agg["count_sum"] + counts,
                    }
                    losses = (total_loss, 0)
                    return (train_state, agg), losses

                (
                    train_state,
                    traj_batch,
                    advantages,
                    targets,
                    targets_g_state,
                    rng,
                    agg_carry,
                ) = update_state
                rng, _rng = jax.random.split(rng)
                batch_size = config["MINIBATCH_SIZE"] * config["NUM_MINIBATCHES"]
                assert (
                    batch_size == config["NUM_STEPS"] * config["NUM_ENVS"]
                ), "batch size must be equal to number of steps * number of envs"
                permutation = jax.random.permutation(_rng, batch_size)
                batch = (traj_batch, advantages, targets, targets_g_state)
                batch = jax.tree.map(
                    lambda x: x.reshape((batch_size,) + x.shape[2:]), batch
                )
                shuffled_batch = jax.tree.map(
                    lambda x: jnp.take(x, permutation, axis=0), batch
                )

                # # Sort by skill to improve MoE training stability
                # shuffled_player_state = shuffled_batch[0].player_state
                # shuffled_skill_ids = map_player_state_to_skill(shuffled_player_state)
                # sort_indices = jnp.argsort(shuffled_skill_ids)
                # shuffled_batch = jax.tree.map(
                #     lambda x: jnp.take(x, sort_indices, axis=0), shuffled_batch
                # )
                minibatches = jax.tree.map(
                    lambda x: jnp.reshape(
                        x, [config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])
                    ),
                    shuffled_batch,
                )
                # Initialize per-epoch aggregator from carried state
                agg_init = agg_carry
                (train_state, agg), losses = jax.lax.scan(
                    _update_minbatch, (train_state, agg_init), minibatches
                )
                update_state = (
                    train_state,
                    traj_batch,
                    advantages,
                    targets,
                    targets_g_state,
                    rng,
                    agg,
                )
                return update_state, losses

            update_state = (
                train_state,
                traj_batch,
                advantages,
                targets,
                targets_g,
                rng,
                {
                    "kl_sum": jnp.zeros((num_heads,), dtype=jnp.float32),
                    "ent_sum": jnp.zeros((num_heads,), dtype=jnp.float32),
                    "vloss_sum": jnp.zeros((num_heads,), dtype=jnp.float32),
                    "vloss_g_sum": jnp.float32(0.0),
                    "adv_sum": jnp.zeros((num_heads,), dtype=jnp.float32),
                    "adv_sq_sum": jnp.zeros((num_heads,), dtype=jnp.float32),
                    "count_sum": jnp.zeros((num_heads,), dtype=jnp.float32),
                },
            )
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )

            train_state = update_state[0]
            agg = update_state[-1]

            # Update PopArt statistics for global value (if enabled)
            if config.get("USE_GLOBAL_VALUE", False):
                # Get targets_g from update_state (index 4)
                targets_g_batch = update_state[4]
                # Compute batch statistics for PopArt update
                # Denormalize targets to original scale for statistics
                old_mean_g = ex_state.get("popart_mean_g", jnp.float32(0.0))
                old_std_g = ex_state.get("popart_std_g", jnp.float32(1.0))
                targets_g_denorm = targets_g_batch * old_std_g + old_mean_g
                batch_mean_g = targets_g_denorm.mean()
                batch_std_g = jnp.maximum(targets_g_denorm.std(), 1e-6)
                # EMA update for PopArt statistics
                popart_alpha = config.get("POPART_ALPHA", 0.001)
                new_mean_g = (1 - popart_alpha) * old_mean_g + popart_alpha * batch_mean_g
                new_std_g = (1 - popart_alpha) * old_std_g + popart_alpha * batch_std_g
                ex_state = {**ex_state, "popart_mean_g": new_mean_g, "popart_std_g": new_std_g}

            # Per-skill diagnostics (averaged over all epochs and minibatches)
            counts = jnp.maximum(agg["count_sum"], 1.0)
            per_skill_kl = agg["kl_sum"] / counts
            per_skill_entropy = agg["ent_sum"] / counts
            per_skill_value_loss = agg["vloss_sum"] / counts
            adv_mean = agg["adv_sum"] / counts
            adv_var = jnp.maximum(agg["adv_sq_sum"] / counts - adv_mean * adv_mean, 1e-8)
            adv_std = jnp.sqrt(adv_var)

            skill_ids_full = map_player_state_to_skill(traj_batch.player_state)
            rewards = traj_batch.reward.astype(jnp.float32)
            skill_done = traj_batch.info["task_done"].astype(jnp.float32)

            def _skill_reward_scan(carry, inputs):
                running_sum = carry + inputs[0]
                done_step = inputs[1]
                completed_reward = running_sum * done_step
                running_sum = running_sum * (1.0 - done_step)
                return running_sum, completed_reward

            init_running = ex_state.get(
                "skill_reward_running",
                jnp.zeros((config["NUM_ENVS"],), dtype=jnp.float32),
            )
            final_running, completed_rewards = jax.lax.scan(
                _skill_reward_scan,
                init_running,
                (rewards, skill_done),
            )
            ex_state = {**ex_state, "skill_reward_running": final_running}

            skill_ids_flat = skill_ids_full.reshape(-1)
            completed_rewards_flat = completed_rewards.reshape(-1)
            skill_done_flat = skill_done.reshape(-1)
            skill_episode_reward_sum = jnp.bincount(
                skill_ids_flat,
                weights=completed_rewards_flat,
                length=num_heads,
            )
            skill_episode_counts = jnp.bincount(
                skill_ids_flat,
                weights=skill_done_flat,
                length=num_heads,
            )
            per_skill_reward = jnp.where(
                skill_episode_counts > 0,
                skill_episode_reward_sum / skill_episode_counts,
                0.0,
            )

            def process(x, returned_episode, is_special=False, is_nearest=False):
                # reached_ep = returned_episode
                reached_ep = traj_batch.player_state == config["SUCCESS_STATE_INDEX"]
                if is_nearest:
                    # mask_seen = (x[:, :, :, 0, :] < 30) and (x[:, :, :, 1, :] < 30)
                    mask_seen = jnp.logical_and(
                        x[:, :, :, 0, :] < 30, x[:, :, :, 1, :] < 30
                    )
                    return (mask_seen * returned_episode[:, :, None, None]).sum(
                        axis=(0, 1)
                    ) / returned_episode.sum()
                elif is_special:
                    # Reshape returned_episode to match the dimensions of x for broadcasting
                    # also we want returned episode to track the success rates directly
                    return (x * returned_episode[:, :, None]).sum(
                        axis=(0, 1)
                    ) / returned_episode.sum()
                else:
                    return (x * returned_episode).sum() / returned_episode.sum()

            metric = {
                key: process(
                    value,
                    traj_batch.info["returned_episode"],
                    is_special=(key == "reached_state"),
                    is_nearest=(key == "closest_blocks"),
                )
                for key, value in traj_batch.info.items()
            }
            player_state_one_hot = jax.nn.one_hot(
                traj_batch.player_state, num_classes=num_tasks_
            )
            state_occurrences = player_state_one_hot.sum(
                axis=(0, 1)
            )  # Sum over batch and timesteps
            total_weights = traj_batch.info["returned_episode"].sum()
            state_rates = state_occurrences / total_weights
            metric["state_rates"] = state_rates
            # Attach per-skill diagnostics to metric
            metric["per_skill_kl"] = per_skill_kl
            metric["per_skill_entropy"] = per_skill_entropy
            metric["per_skill_value_loss"] = per_skill_value_loss
            # Global value loss (averaged over epochs and minibatches)
            num_updates = config["UPDATE_EPOCHS"] * config["NUM_MINIBATCHES"]
            metric["value_loss_g"] = agg["vloss_g_sum"] / num_updates
            metric["per_skill_reward"] = per_skill_reward
            metric["per_skill_adv_mean"] = adv_mean
            metric["per_skill_adv_std"] = adv_std
            metric["per_skill_counts"] = counts
            metric["per_skill_episode_counts"] = skill_episode_counts

            # Calculate per-skill transition success/failure from done episodes
            # Use the actual transition outcomes saved in info BEFORE optimistic resets
            # This prevents optimistic resets from hiding true success/failure outcomes
            player_state_before = traj_batch.player_state
            was_success_transition = traj_batch.info["was_success_transition"]
            was_failure_transition = traj_batch.info["was_failure_transition"]

            # Aggregate per skill
            skill_ids_full = map_player_state_to_skill(player_state_before)
            skill_ids_flat = skill_ids_full.reshape(-1)
            success_transitions_flat = was_success_transition.reshape(-1).astype(jnp.float32)
            failure_transitions_flat = was_failure_transition.reshape(-1).astype(jnp.float32)

            per_skill_successes = jnp.bincount(
                skill_ids_flat,
                weights=success_transitions_flat,
                length=num_heads,
            )
            per_skill_failures = jnp.bincount(
                skill_ids_flat,
                weights=failure_transitions_flat,
                length=num_heads,
            )

            # Calculate current batch success rate (raw, no prior smoothing)
            # successes / (successes + failures), with epsilon to avoid division by zero
            # EMA will handle smoothing over time
            per_skill_total_transitions = per_skill_successes + per_skill_failures
            batch_success_rate = per_skill_successes / (per_skill_total_transitions + 1e-8)

            # Exponential moving average to track recent performance (decay old failures)
            # EMA update: new = alpha * batch + (1-alpha) * old
            # Higher alpha (e.g., 0.2) = faster adaptation, lower = more smoothing
            ema_alpha = config.get("SUCCESS_RATE_EMA_ALPHA", 0.1)
            prev_ema = ex_state.get(
                "per_skill_success_rate_ema",
                jnp.zeros((num_heads,), dtype=jnp.float32),  # Initialize to 0
            )
            per_skill_success_rate_ema = ema_alpha * batch_success_rate + (1.0 - ema_alpha) * prev_ema
            ex_state = {**ex_state, "per_skill_success_rate_ema": per_skill_success_rate_ema}

            # Progressive curriculum: advance to next state when current state is mastered
            if config.get("PROGRESSIVE_RESET_CURRICULUM", False):
                current_reset_state = ex_state.get("progressive_reset_state", 0)
                threshold = config.get("PROGRESSIVE_RESET_THRESHOLD", 0.2)
                frontier = config["SUCCESS_STATE_INDEX"] - 1

                # Check if current state has exceeded threshold and we're not at frontier yet
                # Map state to skill index to get the right success rate
                current_skill = map_player_state_to_skill(jnp.array([current_reset_state]))[0]
                current_success_rate = per_skill_success_rate_ema[current_skill]

                can_advance = jnp.logical_and(
                    current_success_rate >= threshold,
                    current_reset_state < frontier
                )

                # Advance to next state if threshold met
                new_reset_state = jnp.where(
                    can_advance,
                    current_reset_state + 1,
                    current_reset_state
                )
                ex_state = {**ex_state, "progressive_reset_state": new_reset_state}
                metric["progressive_reset_state"] = new_reset_state
                metric["progressive_threshold_met"] = can_advance.astype(jnp.float32)
            else:
                metric["progressive_reset_state"] = -1  # Not using progressive mode

            metric["per_skill_success_rate"] = per_skill_success_rate_ema
            metric["per_skill_success_rate_batch"] = batch_success_rate
            metric["per_skill_successes"] = per_skill_successes
            metric["per_skill_failures"] = per_skill_failures
            metric["per_skill_total_transitions"] = per_skill_total_transitions

            # Calculate transition success rate: b/(a+b) where
            # a = transitions from (goal_state-1) to 0 (failure)
            # b = transitions from (goal_state-1) to goal_state (success)
            goal_state = config["SUCCESS_STATE_INDEX"]
            penultimate_state = goal_state - 1
            
            # Find transitions from penultimate state
            current_states = traj_batch.player_state[:-1]  # All states except last
            next_states = traj_batch.player_state[1:]      # All states except first
            episode_mask = traj_batch.info["returned_episode"][1:]  # Only count completed episodes
            
            # Count transitions from penultimate_state to 0 (failure)
            failure_transitions = jnp.logical_and(
                jnp.logical_and(current_states == penultimate_state, next_states == 0),
                episode_mask > 0  # Only count in completed episodes
            ).sum()
            
            # Count transitions from penultimate_state to goal_state (success)  
            success_transitions = jnp.logical_and(
                jnp.logical_and(current_states == penultimate_state, next_states == goal_state),
                episode_mask > 0  # Only count in completed episodes
            ).sum()
            
            # Calculate success rate: b/(a+b), handle division by zero
            total_transitions = failure_transitions + success_transitions
            transition_success_rate = jnp.where(
                total_transitions > 0,
                success_transitions / total_transitions,
                0.0
            )
            
            metric["transition_success_rate"] = transition_success_rate
            metric["failure_transitions"] = failure_transitions
            metric["success_transitions"] = success_transitions

            # inventory when done
            # inventory = jnp.array(
            #     [
            #         traj_batch.inventory.wood,
            #         traj_batch.inventory.stone,
            #         traj_batch.inventory.coal,
            #         traj_batch.inventory.iron,
            #         traj_batch.inventory.diamond,
            #         traj_batch.inventory.sapling,
            #         traj_batch.inventory.wood_pickaxe,
            #         traj_batch.inventory.stone_pickaxe,
            #         traj_batch.inventory.iron_pickaxe,
            #         traj_batch.inventory.wood_sword,
            #         traj_batch.inventory.stone_sword,
            #         traj_batch.inventory.iron_sword,
            #     ]
            # ).astype(jnp.float16)
            # Handle inventory differently for Craftax Classic vs full Craftax vs Fabrax
            if "Classic" in config["ENV_NAME"] or "Fabrax" in config["ENV_NAME"]:
                # Craftax Classic & Fabrax: all inventory fields are scalars, can use tree_flatten
                flat_values, _ = jax.tree_util.tree_flatten(traj_batch.inventory)
                inventory = jnp.stack(flat_values, axis=0).astype(jnp.float16)
            else:
                # Full Craftax: has array fields (armour, potions), handle separately
                scalar_inventory = jnp.stack([
                    traj_batch.inventory.wood,
                    traj_batch.inventory.stone,
                    traj_batch.inventory.coal,
                    traj_batch.inventory.iron,
                    traj_batch.inventory.diamond,
                    traj_batch.inventory.sapling,
                    traj_batch.inventory.pickaxe,
                    traj_batch.inventory.sword,
                    traj_batch.inventory.bow,
                    traj_batch.inventory.arrows,
                    traj_batch.inventory.torches,
                    traj_batch.inventory.ruby,
                    traj_batch.inventory.sapphire,
                    traj_batch.inventory.books,
                ], axis=0).astype(jnp.float16)

                # Stack array fields along the first axis to match scalar_inventory shape
                armour_stacked = jnp.moveaxis(traj_batch.inventory.armour, -1, 0).astype(jnp.float16)
                potions_stacked = jnp.moveaxis(traj_batch.inventory.potions, -1, 0).astype(jnp.float16)
                inventory = jnp.concatenate([scalar_inventory, armour_stacked, potions_stacked], axis=0)
            # done_point = traj_batch.done
            done_point = traj_batch.player_state == config["SUCCESS_STATE_INDEX"]
            avg_item = (
                jax.nn.one_hot(inventory, num_classes=10) * done_point[None, ..., None]
            ).sum(axis=(-3, -2)) / done_point.sum()
            metric["average_item"] = avg_item

            # Recover RNG from update_state (index 5); last element is per-skill agg
            # update_state = (train_state, traj_batch, advantages, targets, targets_g, rng, agg)
            rng = update_state[5]

            # wandb logging
            if config["DEBUG"] and config["USE_WANDB"]:

                def callback(metric, update_step):
                    to_log = create_log_dict(metric, config)
                    batch_log(update_step, to_log, config)

                jax.debug.callback(
                    callback,
                    metric,
                    update_step,
                )

            runner_state = (
                train_state,
                env_state,
                last_obs,
                ex_state,
                rng,
                update_step + 1,
            )
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (
            train_state,
            env_state,
            obsv,
            ex_state,
            _rng,
            0,
        )

        if config.get("RETURN_RUNNER_STEP", False):
            return runner_state, _update_step

        # runner_state, metric = jax.lax.scan(
        #     _update_step, runner_state, None, config["NUM_UPDATES"]
        # )
        def cond_fun(loop_carry):
            i, _, success_state_rate, _ = loop_carry
            jax.debug.print("success_state_rate {x}", x=success_state_rate)
            return jnp.logical_and(
                (i < config["NUM_UPDATES"] - 1),
                (success_state_rate < config["SUCCESS_STATE_RATE"]),
            )

        # Define the body function
        def body_fun(loop_carry):
            i, runner_state, _, metric = loop_carry
            runner_state, metric = _update_step(runner_state, None)
            success_state_rate = metric["reached_state"][config["SUCCESS_STATE_INDEX"]]
            return i + 1, runner_state, success_state_rate, metric

        # Execute the while loop
        runner_state, metric = _update_step(runner_state, None)
        # Initialize the loop carry
        initial_carry = (0, runner_state, 0, metric)
        num_steps, runner_state, success_rate, metric = jax.lax.while_loop(
            cond_fun, body_fun, initial_carry
        )
        return {
            "runner_state": runner_state,
            "num_steps": num_steps,
            "info": metric,
        }  # , "info": metric}

    return train
