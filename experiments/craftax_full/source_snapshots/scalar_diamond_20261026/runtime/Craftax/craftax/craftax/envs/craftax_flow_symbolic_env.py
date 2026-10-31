from craftax.craftax.util.code_parser import task_and_reward_funcs
import jax
from jax import lax
from craftax.environment_base import spaces
from typing import Tuple, Optional
import chex

from craftax.craftax.envs.common import log_achievements_to_info
from craftax.environment_base.environment_bases import EnvironmentNoAutoReset
from craftax.craftax.constants import *
from craftax.craftax.game_logic import craftax_step as craftax_step_default, is_game_over
from craftax.craftax.game_logic_warp import craftax_step as craftax_step_warp
from craftax.craftax.craftax_state import EnvState, EnvParams, StaticEnvParams
from craftax.craftax.renderer import render_craftax_symbolic
from craftax.craftax.world_gen.world_gen import generate_world as generate_world_default
from craftax.craftax.world_gen.world_gen_warp import generate_world as generate_world_warp

# Import true warp (NVIDIA Warp kernels) - optional
try:
    from craftax.craftax.game_logic_tru_warp import WARP_AVAILABLE as TRUE_WARP_AVAILABLE
except ImportError:
    TRUE_WARP_AVAILABLE = False


def get_map_obs_shape():
    num_mob_classes = 5
    num_mob_types = 8
    num_blocks = len(BlockType)
    num_items = len(ItemType)

    return (
        OBS_DIM[0],
        OBS_DIM[1],
        num_blocks + num_items + num_mob_classes * num_mob_types + 1,
    )


def get_flat_map_obs_shape():
    map_obs_shape = get_map_obs_shape()
    return map_obs_shape[0] * map_obs_shape[1] * map_obs_shape[2]


def get_inventory_obs_shape():
    return 51


class CraftaxSymbolicEnvNoAutoReset(EnvironmentNoAutoReset):
    def __init__(
        self,
        static_env_params: Optional[StaticEnvParams] = None,
        module_dict=None,
        include_relative_positions: bool = True,
        use_warp: bool = False,
        use_true_warp: bool = False,
    ):
        super().__init__()

        if static_env_params is None:
            static_env_params = self.default_static_params()
        # Set include_relative_positions on static_env_params for game_logic
        static_env_params = static_env_params.replace(include_relative_positions=include_relative_positions)
        self.static_env_params = static_env_params
        self.include_relative_positions = include_relative_positions
        self.use_warp = use_warp
        self.use_true_warp = use_true_warp

        # Select step function based on flags
        if use_true_warp:
            if not TRUE_WARP_AVAILABLE:
                raise RuntimeError(
                    "use_true_warp=True but NVIDIA Warp is not available. "
                    "Install with: pip install warp-lang"
                )
            from craftax.craftax.game_logic_tru_warp import craftax_step_true_warp
            self._craftax_step = craftax_step_true_warp
            print(f"[CraftaxEnv] Using TRUE WARP step function (NVIDIA Warp kernels)")
        elif use_warp:
            self._craftax_step = craftax_step_warp
            print(f"[CraftaxEnv] Using optimized JAX warp step function")
        else:
            self._craftax_step = craftax_step_default
            print(f"[CraftaxEnv] Using default step function")

        self._generate_world = generate_world_warp if use_warp else generate_world_default

        if module_dict is not None:

            (
                self.check_task_completion,
                self.check_task_reward,
                self.num_tasks,
                common_heads,
                num_common_heads,
                self.task_to_skill_index,
            ) = task_and_reward_funcs(module_dict)
            self.heads_info = [
                common_heads,
                num_common_heads,
            ]
        else:
            assert 0, "Module dict is None"

    @property
    def default_params(self) -> EnvParams:
        return EnvParams()

    @staticmethod
    def default_static_params() -> StaticEnvParams:
        return StaticEnvParams()

    def step_env(
        self, rng: chex.PRNGKey, state: EnvState, action: int, params: EnvParams
    ) -> Tuple[chex.Array, EnvState, float, bool, dict]:
        prev_monsters_killed = state.monsters_killed
        prev_player_level = state.player_level
        state, env_reward = self._craftax_step(rng, state, action, params, self.static_env_params)
        player_intrinsics = jnp.array(
            [
                state.player_health,
                state.player_food,
                state.player_drink,
                state.player_energy,
            ]
        )
        killed = self.is_terminal(state, params)
        in_lava = (
            state.map[state.player_level,state.player_position[0], state.player_position[1]]
            == BlockType.LAVA.value
        )
        in_lava_pen = -state.player_health * in_lava
        # Compute per-level and level-index diffs
        monsters_killed_diff = state.monsters_killed - prev_monsters_killed
        player_level_diff = state.player_level - prev_player_level
        #done = self.is_terminal(state, params)
        reward = self.check_task_reward(
            state.player_state,
            state.intrinsics_diff,
            state.inventory_diff,
            state.closest_blocks,
            state.closest_blocks_prev,
            player_level_diff,
            monsters_killed_diff,
            env_reward,
            in_lava_pen,
            state.achievements_diff,
        )

        new_player_state, task_done = self.check_task_completion(
            state.player_state,
            state.closest_blocks,
            state.closest_blocks_prev,
            state.player_level,
            state.monsters_killed,
            state.inventory,
            state.inventory_diff,
            player_intrinsics,
            state.intrinsics_diff,
            state.achievements,
        )
        player_state_diff = new_player_state - state.player_state
        task_done = jnp.logical_or(task_done, killed)
        done = jnp.logical_or(killed, state.player_state == self.num_tasks)

        info = log_achievements_to_info(state, done)
        info["discount"] = self.discount(state, params)

        state = state.replace(player_state=new_player_state)
        state = state.replace(task_done=task_done)
        state = state.replace(player_state_diff=player_state_diff)
        info["task_done"] = task_done
        info["closest_blocks"] = state.closest_blocks_prev
        info["reached_state"] = jnp.arange(self.num_tasks + 1) <= state.player_state
        info["env_reward"] = env_reward

        return (
            lax.stop_gradient(self.get_obs(state)),
            lax.stop_gradient(state),
            reward,
            done,
            info,
        )

    def reset_env(
        self, rng: chex.PRNGKey, params: EnvParams
    ) -> Tuple[chex.Array, EnvState]:
        rng, _rng = jax.random.split(rng)
        state = self._generate_world(_rng, params, self.static_env_params)

        return self.get_obs(state), state

    def get_obs(self, state: EnvState) -> chex.Array:
        pixels = render_craftax_symbolic(
            state, include_relative_positions=self.include_relative_positions
        )
        return pixels

    def is_terminal(self, state: EnvState, params: EnvParams) -> bool:
        return is_game_over(state, params, self.static_env_params)

    @property
    def name(self) -> str:
        return "Craftax-Symbolic-NoAutoReset-v1"

    @property
    def num_actions(self) -> int:
        return len(Action)

    def action_space(self, params: Optional[EnvParams] = None) -> spaces.Discrete:
        return spaces.Discrete(len(Action))

    def observation_space(self, params: EnvParams) -> spaces.Box:
        flat_map_obs_shape = get_flat_map_obs_shape()
        inventory_obs_shape = get_inventory_obs_shape()
        # closest_blocks includes 3 extra ladder channels (down, up, down_blocked)
        relative_positions_shape = (
            2 * (len(BlockType) + 3) if self.include_relative_positions else 0
        )

        obs_shape = flat_map_obs_shape + inventory_obs_shape + relative_positions_shape

        return spaces.Box(
            0.0,
            1.0,
            (obs_shape,),
            dtype=jnp.float32,
        )


# class CraftaxSymbolicEnv(environment.Environment):
#     def __init__(self, static_env_params: Optional[StaticEnvParams] = None):
#         super().__init__()

#         if static_env_params is None:
#             static_env_params = self.default_static_params()
#         self.static_env_params = static_env_params

#     @property
#     def default_params(self) -> EnvParams:
#         return EnvParams()

#     @staticmethod
#     def default_static_params() -> StaticEnvParams:
#         return StaticEnvParams()

#     def step_env(
#         self, rng: chex.PRNGKey, state: EnvState, action: int, params: EnvParams
#     ) -> Tuple[chex.Array, EnvState, float, bool, dict]:
#         state, reward = craftax_step(rng, state, action, params, self.static_env_params)

#         done = self.is_terminal(state, params)
#         info = log_achievements_to_info(state, done)
#         info["discount"] = self.discount(state, params)

#         return (
#             lax.stop_gradient(self.get_obs(state)),
#             lax.stop_gradient(state),
#             reward,
#             done,
#             info,
#         )

#     def reset_env(
#         self, rng: chex.PRNGKey, params: EnvParams
#     ) -> Tuple[chex.Array, EnvState]:
#         rng, _rng = jax.random.split(rng)
#         state = generate_world(_rng, params, self.static_env_params)

#         return self.get_obs(state), state

#     def get_obs(self, state: EnvState) -> chex.Array:
#         pixels = render_craftax_symbolic(state)
#         return pixels

#     def is_terminal(self, state: EnvState, params: EnvParams) -> bool:
#         return is_game_over(state, params, self.static_env_params)

#     @property
#     def name(self) -> str:
#         return "Craftax-Symbolic-v1"

#     @property
#     def num_actions(self) -> int:
#         return len(Action)

#     def action_space(self, params: Optional[EnvParams] = None) -> spaces.Discrete:
#         return spaces.Discrete(len(Action))

#     def observation_space(self, params: EnvParams) -> spaces.Box:
#         flat_map_obs_shape = get_flat_map_obs_shape()
#         inventory_obs_shape = get_inventory_obs_shape()
#         relative_positions_shape = 2 * len(BlockType)

#         obs_shape = flat_map_obs_shape + inventory_obs_shape + relative_positions_shape

#         return spaces.Box(
#             0.0,
#             1.0,
#             (obs_shape,),
#             dtype=jnp.float32,
#         )
