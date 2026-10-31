from craftax.craftax.constants import *
from craftax.craftax.craftax_state import Inventory
import jax
import jax.numpy as jnp

def task_0_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=3):
    return inventory.wood >= n
def task_0_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    # Compute l2 distance to closest wood block before and after
    prev_dist = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.TREE.value, :, 0])
    curr_dist = jax.numpy.linalg.norm(closest_blocks[BlockType.TREE.value, :, 0])
    closest_blocks_changes = prev_dist - curr_dist
    sparse_reward = inventory_diff.wood
    dense_reward = 0.01 * closest_blocks_changes
    return sparse_reward + (sparse_reward == 0.0) * dense_reward + health_penalty
def task_0_network_number():
    return 0

def task_1_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    # Main gain item is 'wood_pickaxe'
    return inventory.pickaxe >= 1
def task_1_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    # Sparse reward: reward is the number of wood_pickaxe gained in this step
    sparse_reward = achievements_diff[Achievement.MAKE_WOOD_PICKAXE.value]
    # Dense reward: move closer to crafting table
    prev_dist = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.CRAFTING_TABLE.value, :, 0])
    curr_dist = jax.numpy.linalg.norm(closest_blocks[BlockType.CRAFTING_TABLE.value, :, 0])
    dense_reward = 0.01 * (prev_dist - curr_dist)
    return sparse_reward + (sparse_reward == 0.0) * dense_reward + health_penalty
def task_1_network_number():
    return 2

def task_2_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=3):
    return inventory.wood >= n
def task_2_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    # Compute l2 distance to closest wood block before and after
    prev_dist = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.TREE.value, :, 0])
    curr_dist = jax.numpy.linalg.norm(closest_blocks[BlockType.TREE.value, :, 0])
    closest_blocks_changes = prev_dist - curr_dist
    sparse_reward = inventory_diff.wood
    dense_reward = 0.01 * closest_blocks_changes
    return sparse_reward + (sparse_reward == 0.0) * dense_reward + health_penalty
def task_2_network_number():
    return 0

def task_3_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    # Main gain item is 'stone'
    return inventory.stone >= n
def task_3_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    # Sparse reward: inventory_diff.stone
    # Dense reward: 0.1 * (l2dist_prev - l2dist)
    l2dist_prev = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.STONE.value, :, 0])
    l2dist = jax.numpy.linalg.norm(closest_blocks[BlockType.STONE.value, :, 0])
    closest_blocks_changes = l2dist_prev - l2dist
    sparse_reward = inventory_diff.stone
    dense_reward = 0.01 * closest_blocks_changes
    reward = sparse_reward + (sparse_reward == 0.0) * dense_reward
    return reward + health_penalty
def task_3_network_number():
    return 4

def task_4_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    # Main gain item is 'stone_pickaxe'
    return inventory.pickaxe >= 2
def task_4_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    # Sparse reward: reward is the number of stone_pickaxe gained this step
    sparse_reward = achievements_diff[Achievement.MAKE_STONE_PICKAXE.value]
    # Dense reward: move closer to crafting table
    prev_dist = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.CRAFTING_TABLE.value, :, 0])
    curr_dist = jax.numpy.linalg.norm(closest_blocks[BlockType.CRAFTING_TABLE.value, :, 0])
    dense_reward = 0.01 * (prev_dist - curr_dist)
    return sparse_reward + (sparse_reward == 0) * dense_reward + health_penalty
def task_4_network_number():
    return 5

def task_5_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    # Main gain item is 'stone'
    return inventory.stone >= n
def task_5_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    # Sparse reward: inventory_diff.stone
    # Dense reward: 0.1 * (l2dist_prev - l2dist)
    l2dist_prev = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.STONE.value, :, 0])
    l2dist = jax.numpy.linalg.norm(closest_blocks[BlockType.STONE.value, :, 0])
    closest_blocks_changes = l2dist_prev - l2dist
    sparse_reward = inventory_diff.stone
    dense_reward = 0.01 * closest_blocks_changes
    reward = sparse_reward + (sparse_reward == 0.0) * dense_reward
    return reward + health_penalty
def task_5_network_number():
    return 4

def task_6_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=3):
    return inventory.wood >= n
def task_6_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    # Compute l2 distance to closest wood block before and after
    prev_dist = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.TREE.value, :, 0])
    curr_dist = jax.numpy.linalg.norm(closest_blocks[BlockType.TREE.value, :, 0])
    closest_blocks_changes = prev_dist - curr_dist
    sparse_reward = inventory_diff.wood
    dense_reward = 0.01 * closest_blocks_changes
    return sparse_reward + (sparse_reward == 0.0) * dense_reward + health_penalty
def task_6_network_number():
    return 0

def task_7_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=3):
    # Main gain item is 'stone'
    return inventory.stone >= n
def task_7_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    # Sparse reward: inventory_diff.stone
    # Dense reward: 0.1 * (l2dist_prev - l2dist)
    l2dist_prev = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.STONE.value, :, 0])
    l2dist = jax.numpy.linalg.norm(closest_blocks[BlockType.STONE.value, :, 0])
    closest_blocks_changes = l2dist_prev - l2dist
    sparse_reward = inventory_diff.stone
    dense_reward = 0.01 * closest_blocks_changes
    reward = sparse_reward + (sparse_reward == 0.0) * dense_reward
    return reward + health_penalty
def task_7_network_number():
    return 4

def task_8_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    # Main gain item is 'coal'
    return inventory.coal >= n
def task_8_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    # Sparse reward: inventory_diff.coal
    # Dense reward: 0.1 * (l2dist_prev - l2dist_now) for closest COAL block
    l2dist_prev = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.COAL.value, :, 0])
    l2dist_now = jax.numpy.linalg.norm(closest_blocks[BlockType.COAL.value, :, 0])
    closest_blocks_changes = l2dist_prev - l2dist_now
    sparse_reward = inventory_diff.coal
    dense_reward = 0.01 * closest_blocks_changes
    return sparse_reward + (sparse_reward == 0.0) * dense_reward + health_penalty
def task_8_network_number():
    return 7

def task_9_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    return inventory.iron >= n
def task_9_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    # Sparse reward: amount of iron collected this step
    sparse_reward = inventory_diff.iron
    # Dense reward: 0.1 * (distance to closest iron block decreased)
    curr_dist = jnp.linalg.norm(closest_blocks[BlockType.IRON.value, :, 0])
    prev_dist = jnp.linalg.norm(closest_blocks_prev[BlockType.IRON.value, :, 0])
    closest_blocks_changes = prev_dist - curr_dist
    dense_reward = 0.01 * closest_blocks_changes
    # Only use dense reward if sparse_reward == 0
    reward = sparse_reward + (sparse_reward == 0.0) * dense_reward
    return reward + health_penalty
def task_9_network_number():
    return 9

def task_10_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    return inventory.pickaxe >= 3
def task_10_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    sparse_reward = achievements_diff[Achievement.MAKE_IRON_PICKAXE.value]
    # Dense reward: move closer to crafting table
    prev_dist = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.CRAFTING_TABLE.value, :, 0])
    curr_dist = jax.numpy.linalg.norm(closest_blocks[BlockType.CRAFTING_TABLE.value, :, 0])
    dense_reward = 0.01 * (prev_dist - curr_dist)
    return sparse_reward + (sparse_reward == 0.0) * dense_reward + health_penalty
def task_10_network_number():
    return 10

def task_11_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    return inventory.diamond >= n
def task_11_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    sparse_reward = inventory_diff.diamond
    closest_blocks_dist = jnp.linalg.norm(closest_blocks[BlockType.DIAMOND.value, :, 0])
    closest_blocks_prev_dist = jnp.linalg.norm(closest_blocks_prev[BlockType.DIAMOND.value, :, 0])
    closest_blocks_changes = closest_blocks_prev_dist - closest_blocks_dist
    dense_reward = 0.01 * closest_blocks_changes
    return sparse_reward + (sparse_reward == 0.0) * dense_reward + health_penalty
def task_11_network_number():
    return 14
