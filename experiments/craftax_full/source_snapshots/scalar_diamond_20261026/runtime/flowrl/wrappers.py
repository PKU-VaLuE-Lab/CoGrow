import jax
import jax.numpy as jnp
import chex
import numpy as np
from flax import struct
from functools import partial
from typing import Optional, Tuple, Union, Any


class GymnaxWrapper(object):
    """Base class for Gymnax wrappers."""

    def __init__(self, env):
        self._env = env

    # provide proxy access to regular attributes of wrapped object
    def __getattr__(self, name):
        return getattr(self._env, name)


class BatchEnvWrapper(GymnaxWrapper):
    """Batches reset and step functions"""

    def __init__(self, env, num_envs: int):
        super().__init__(env)

        self.num_envs = num_envs

        self.reset_fn = jax.vmap(self._env.reset, in_axes=(0, None))
        self.step_fn = jax.vmap(self._env.step, in_axes=(0, 0, 0, None))

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, rng, params=None):
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs, env_state = self.reset_fn(rngs, params)
        return obs, env_state

    @partial(jax.jit, static_argnums=(0, 4))
    def step(self, rng, state, action, params=None):
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs, state, reward, done, info = self.step_fn(rngs, state, action, params)

        return obs, state, reward, done, info


class AutoResetEnvWrapper(GymnaxWrapper):
    """Provides standard auto-reset functionality, providing the same behaviour as Gymnax-default."""

    def __init__(self, env):
        super().__init__(env)

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, key, params=None):
        return self._env.reset(key, params)

    @partial(jax.jit, static_argnums=(0, 4))
    def step(self, rng, state, action, params=None):

        rng, _rng = jax.random.split(rng)
        obs_st, state_st, reward, done, info = self._env.step(
            _rng, state, action, params
        )

        rng, _rng = jax.random.split(rng)
        obs_re, state_re = self._env.reset(_rng, params)

        # Auto-reset environment based on termination
        def auto_reset(done, state_re, state_st, obs_re, obs_st):
            state = jax.tree.map(
                lambda x, y: jax.lax.select(done, x, y), state_re, state_st
            )
            obs = jax.lax.select(done, obs_re, obs_st)

            return obs, state

        obs, state = auto_reset(done, state_re, state_st, obs_re, obs_st)

        return obs, state, reward, done, info


class OptimisticResetVecEnvWrapper(GymnaxWrapper):
    """
    Provides efficient 'optimistic' resets.
    The wrapper also necessarily handles the batching of environment steps and resetting.
    reset_ratio: the number of environment workers per environment reset.  Higher means more efficient but a higher
    chance of duplicate resets.
    """

    def __init__(self, env, num_envs: int, reset_ratio: int):
        super().__init__(env)

        self.num_envs = num_envs
        self.reset_ratio = reset_ratio
        assert (
            num_envs % reset_ratio == 0
        ), "Reset ratio must perfectly divide num envs."
        self.num_resets = self.num_envs // reset_ratio

        self.reset_fn = jax.vmap(self._env.reset, in_axes=(0, None))
        self.step_fn = jax.vmap(self._env.step, in_axes=(0, 0, 0, None))

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, rng, params=None):
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs, env_state = self.reset_fn(rngs, params)
        return obs, env_state

    @partial(jax.jit, static_argnums=(0, 4))
    def step(self, rng, state, action, params=None):

        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs_st, state_st, reward, done, info = self.step_fn(rngs, state, action, params)

        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_resets)
        obs_re, state_re = self.reset_fn(rngs, params)

        rng, _rng = jax.random.split(rng)
        reset_indexes = jnp.arange(self.num_resets).repeat(self.reset_ratio)

        being_reset = jax.random.choice(
            _rng,
            jnp.arange(self.num_envs),
            shape=(self.num_resets,),
            p=done,
            replace=False,
        )
        reset_indexes = reset_indexes.at[being_reset].set(jnp.arange(self.num_resets))

        obs_re = obs_re[reset_indexes]
        state_re = jax.tree.map(lambda x: x[reset_indexes], state_re)

        # Auto-reset environment based on termination
        def auto_reset(done, state_re, state_st, obs_re, obs_st):
            state = jax.tree.map(
                lambda x, y: jax.lax.select(done, x, y), state_re, state_st
            )
            obs = jax.lax.select(done, obs_re, obs_st)

            return state, obs

        state, obs = jax.vmap(auto_reset)(done, state_re, state_st, obs_re, obs_st)

        return obs, state, reward, done, info


class OptimisticResetVecEnvWrapperFlowReady(GymnaxWrapper):
    """
    Optimistic reset wrapper designed for external flow logic.

    The step is split into 3 parts to allow flow logic to be compiled separately:
    1. step_env_only: Run env step (partial jit cached)
    2. (External) Compute flow reward/completion, update done signal
    3. do_resets: Run resets and auto-reset logic (partial jit cached)

    This allows the flow logic (part 2) to recompile when the module changes,
    while parts 1 and 3 remain cached.
    """

    def __init__(self, env, num_envs: int, reset_ratio: int):
        super().__init__(env)

        self.num_envs = num_envs
        self.reset_ratio = reset_ratio
        assert (
            num_envs % reset_ratio == 0
        ), "Reset ratio must perfectly divide num envs."
        self.num_resets = self.num_envs // reset_ratio

        self.reset_fn = jax.vmap(self._env.reset, in_axes=(0, None))
        self.step_fn = jax.vmap(self._env.step, in_axes=(0, 0, 0, None))

    def __hash__(self):
        # Hash based on configuration so JAX persistent cache works across runs
        return hash((self.num_envs, self.reset_ratio, self.num_resets))

    def __eq__(self, other):
        if not isinstance(other, OptimisticResetVecEnvWrapperFlowReady):
            return False
        return (self.num_envs == other.num_envs and
                self.reset_ratio == other.reset_ratio and
                self.num_resets == other.num_resets)

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, rng, params=None):
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs, env_state = self.reset_fn(rngs, params)
        return obs, env_state

    @partial(jax.jit, static_argnums=(0, 4))
    def step_env_only(self, rng, state, action, params=None):
        """
        Part 1: Run environment step only (cached).

        Returns obs, state, reward (env reward), done (killed), info with all
        intermediate values for flow computation.
        """
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs_st, state_st, reward, done, info = self.step_fn(rngs, state, action, params)

        # Return the rng for use in do_resets
        return obs_st, state_st, reward, done, info, rng

    @partial(jax.jit, static_argnums=(0, 3))
    def do_resets(self, rng, state_st, params, obs_st, done):
        """
        Part 3: Do optimistic resets (cached).

        Args:
            rng: Random key
            state_st: State after env step
            params: Env params
            obs_st: Obs after env step
            done: Done signal (updated by flow logic - task_done, not just killed)

        Returns:
            obs: Final observation (reset if done)
            state: Final state (reset if done)
        """
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_resets)
        obs_re, state_re = self.reset_fn(rngs, params)

        rng, _rng = jax.random.split(rng)
        reset_indexes = jnp.arange(self.num_resets).repeat(self.reset_ratio)

        # Ensure done is float for probability weighting
        done_float = done.astype(jnp.float32)

        # Handle case where no envs are done (avoid division by zero in choice)
        total_done = done_float.sum()
        safe_done = jnp.where(total_done > 0, done_float, jnp.ones_like(done_float))

        being_reset = jax.random.choice(
            _rng,
            jnp.arange(self.num_envs),
            shape=(self.num_resets,),
            p=safe_done,
            replace=False,
        )
        reset_indexes = reset_indexes.at[being_reset].set(jnp.arange(self.num_resets))

        obs_re = obs_re[reset_indexes]
        state_re = jax.tree.map(lambda x: x[reset_indexes], state_re)

        # Auto-reset environment based on termination
        def auto_reset(done, state_re, state_st, obs_re, obs_st):
            state = jax.tree.map(
                lambda x, y: jax.lax.select(done, x, y), state_re, state_st
            )
            obs = jax.lax.select(done, obs_re, obs_st)
            return state, obs

        state, obs = jax.vmap(auto_reset)(done, state_re, state_st, obs_re, obs_st)

        return obs, state


@struct.dataclass
class LogEnvState:
    env_state: Any
    episode_returns: float
    episode_lengths: int
    returned_episode_returns: float
    returned_episode_lengths: int
    timestep: int


class LogWrapper(GymnaxWrapper):
    """Log the episode returns and lengths."""

    def __init__(self, env):
        super().__init__(env)

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, key: chex.PRNGKey, params=None):
        obs, env_state = self._env.reset(key, params)
        state = LogEnvState(env_state, 0.0, 0, 0.0, 0, 0)
        return obs, state

    @partial(jax.jit, static_argnums=(0, 4))
    def step(
        self,
        key: chex.PRNGKey,
        state,
        action: Union[int, float],
        params=None,
    ):
        obs, env_state, reward, done, info = self._env.step(
            key, state.env_state, action, params
        )
        new_episode_return = state.episode_returns + reward
        new_episode_length = state.episode_lengths + 1
        state = LogEnvState(
            env_state=env_state,
            episode_returns=new_episode_return * (1 - done),
            episode_lengths=new_episode_length * (1 - done),
            returned_episode_returns=state.returned_episode_returns * (1 - done)
            + new_episode_return * done,
            returned_episode_lengths=state.returned_episode_lengths * (1 - done)
            + new_episode_length * done,
            timestep=state.timestep + 1,
        )
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["timestep"] = state.timestep
        info["returned_episode"] = done
        return obs, state, reward, done, info


class CraftRecipeOverrideWrapper(GymnaxWrapper):
    """
    Overrides crafting recipe costs at evaluation time.

    Implementation:
    - If the agent selects a crafting action but does not meet the *override* resource
      requirements, the action is replaced with NOOP.
    - If the crafting action succeeds, any *additional* resources beyond what the base
      env already consumed are subtracted from inventory, and `inventory_diff` is updated.

    Notes:
    - This is designed for OOD generalization evaluation; it does not change the base
      environment's internal recipe logic.
    - Expects `state.inventory` and `state.inventory_diff` to exist and be `flax.struct`
      dataclasses that support `.replace(...)`.
    """

    def __init__(self, env, override_specs: list[dict], noop_action: int = 0):
        """
        Args:
            env: underlying env
            override_specs: list of dicts with:
                - action_id: int
                - target_field: str (inventory field that increases on successful craft)
                - required: dict[str, int] (resource -> required amount)
            noop_action: action id to use when requirements not met (default 0)
        """
        super().__init__(env)
        self._override_specs = override_specs
        self._noop_action = noop_action

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, key, params=None):
        return self._env.reset(key, params)

    @partial(jax.jit, static_argnums=(0, 4))
    def step(self, rng, state, action, params=None):
        pre_inventory = state.inventory
        pre_achievements = state.achievements

        effective_action = action
        for spec in self._override_specs:
            action_id = spec["action_id"]
            required = spec["required"]

            is_craft_action = jnp.equal(effective_action, action_id)
            have_all = jnp.array(True)
            for resource_field, amount in required.items():
                have_all = jnp.logical_and(
                    have_all,
                    jnp.greater_equal(getattr(pre_inventory, resource_field), amount),
                )

            should_block = jnp.logical_and(is_craft_action, jnp.logical_not(have_all))
            effective_action = jnp.where(should_block, self._noop_action, effective_action)

        obs, new_state, reward, done, info = self._env.step(
            rng, state, effective_action, params
        )

        for spec in self._override_specs:
            post_inventory = new_state.inventory
            action_id = spec["action_id"]
            target_field = spec.get("target_field", None)
            achievement_index = spec.get("achievement_index", None)
            required = spec["required"]

            did_attempt = jnp.equal(effective_action, action_id)
            if target_field is not None:
                crafted = jnp.greater(
                    getattr(post_inventory, target_field),
                    getattr(pre_inventory, target_field),
                )
            elif achievement_index is not None:
                crafted = jnp.logical_and(
                    jnp.logical_not(pre_achievements[achievement_index]),
                    new_state.achievements[achievement_index],
                )
            else:
                crafted = jnp.array(False)
            success = jnp.logical_and(did_attempt, crafted)

            def _apply_extra_cost(state_to_adjust):
                inv = state_to_adjust.inventory
                inv_diff = state_to_adjust.inventory_diff
                for resource_field, amount in required.items():
                    pre_val = getattr(pre_inventory, resource_field)
                    post_val = getattr(inv, resource_field)

                    observed_cost = jnp.maximum(pre_val - post_val, 0)
                    extra_cost = jnp.maximum(amount - observed_cost, 0)

                    new_val = jnp.maximum(post_val - extra_cost, 0)
                    inv = inv.replace(**{resource_field: new_val})
                    inv_diff = inv_diff.replace(**{resource_field: new_val - pre_val})

                return state_to_adjust.replace(inventory=inv, inventory_diff=inv_diff)

            new_state = jax.lax.cond(success, _apply_extra_cost, lambda s: s, new_state)

        return obs, new_state, reward, done, info
