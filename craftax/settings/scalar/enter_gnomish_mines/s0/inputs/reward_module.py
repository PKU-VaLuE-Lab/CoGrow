GLOBAL_TO_LOCAL = {0: 0, 2: 1, 3: 2, 6: 3, 7: 4, 8: 5, 10: 6, 11: 7, 15: 8, 16: 9}

LOCAL_TO_GLOBAL = {0: 0, 1: 2, 2: 3, 3: 6, 4: 7, 5: 8, 6: 10, 7: 11, 8: 15, 9: 16}

from craftax.craftax.constants import *

from craftax.craftax.craftax_state import Inventory

import jax

def task_0_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=3):
    return inventory.wood >= n

def task_0_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    tree_idx = BlockType.TREE.value
    curr_vec = closest_blocks[tree_idx, :, 0]
    prev_vec = closest_blocks_prev[tree_idx, :, 0]
    curr_d = jax.numpy.linalg.norm(curr_vec)
    prev_d = jax.numpy.linalg.norm(prev_vec)
    dense_reward = 0.01 * (prev_d - curr_d)
    sparse_reward = inventory_diff.wood
    gate = (sparse_reward == 0)
    return sparse_reward + gate * dense_reward + health_penalty

def task_0_network_number():
    return GLOBAL_TO_LOCAL[0]

def task_1_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    jnp = jax.numpy
    have_pickaxe = jnp.greater_equal(jnp.asarray(inventory.pickaxe), 1)
    ach_done = achievements[Achievement.MAKE_WOOD_PICKAXE.value]
    return jnp.logical_or(have_pickaxe, ach_done)

def task_1_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    jnp = jax.numpy
    # Sparse reward: number of pickaxe tier gained this step (crafting wooden pickaxe increments from 0 to 1)
    sparse = jnp.asarray(inventory_diff.pickaxe, dtype=jnp.float32)
    # Dense reward: move closer to a crafting table
    curr_vec = closest_blocks[BlockType.CRAFTING_TABLE.value, :, 0]
    prev_vec = closest_blocks_prev[BlockType.CRAFTING_TABLE.value, :, 0]
    curr_d = jnp.linalg.norm(curr_vec)
    prev_d = jnp.linalg.norm(prev_vec)
    dense = 0.01 * (prev_d - curr_d)
    reward = sparse + (sparse == 0.0) * dense
    return reward + health_penalty

def task_1_network_number():
    return GLOBAL_TO_LOCAL[2]

def task_2_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=10):
    return inventory.wood >= n

def task_2_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    tree_idx = BlockType.TREE.value
    curr_vec = closest_blocks[tree_idx, :, 0]
    prev_vec = closest_blocks_prev[tree_idx, :, 0]
    curr_d = jax.numpy.linalg.norm(curr_vec)
    prev_d = jax.numpy.linalg.norm(prev_vec)
    dense_reward = 0.01 * (prev_d - curr_d)
    sparse_reward = inventory_diff.wood
    gate = (sparse_reward == 0)
    return sparse_reward + gate * dense_reward + health_penalty

def task_2_network_number():
    return GLOBAL_TO_LOCAL[0]

def task_3_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=8):
    return jnp.greater_equal(inventory.stone, n)

def task_3_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    sr = jnp.asarray(inventory_diff.stone, dtype=jnp.float32)
    curr_vec = closest_blocks[BlockType.STONE.value, :, 0]
    prev_vec = closest_blocks_prev[BlockType.STONE.value, :, 0]
    l2_curr = jnp.linalg.norm(curr_vec)
    l2_prev = jnp.linalg.norm(prev_vec)
    dr = 0.01 * (l2_prev - l2_curr)
    reward = sr + (jnp.equal(sr, 0.0) * dr)
    return reward + health_penalty

def task_3_network_number():
    return GLOBAL_TO_LOCAL[3]

def task_4_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    target = 1
    return jax.numpy.greater_equal(jax.numpy.array(inventory.sword), target)

def task_4_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    bt = BlockType.CRAFTING_TABLE.value
    curr_vec = closest_blocks[bt, :, 0]
    prev_vec = closest_blocks_prev[bt, :, 0]
    l2_curr = jax.numpy.linalg.norm(curr_vec)
    l2_prev = jax.numpy.linalg.norm(prev_vec)
    dense_reward = 0.01 * (l2_prev - l2_curr)
    sparse_reward = jax.numpy.array(inventory_diff.sword)
    mask = jax.numpy.equal(sparse_reward, 0)
    return (sparse_reward + mask * dense_reward) + health_penalty

def task_4_network_number():
    return GLOBAL_TO_LOCAL[6]

def task_5_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=2):
    target_tier = 2  # Stone sword tier
    return inventory.sword >= target_tier

def task_5_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    sparse_reward = inventory_diff.sword
    dist_prev = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.CRAFTING_TABLE.value, :, 0])
    dist_curr = jax.numpy.linalg.norm(closest_blocks[BlockType.CRAFTING_TABLE.value, :, 0])
    dense_reward = 0.01 * (dist_prev - dist_curr)
    return sparse_reward + (sparse_reward == 0) * dense_reward + health_penalty

def task_5_network_number():
    return GLOBAL_TO_LOCAL[7]

def task_6_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=10):
    return inventory.wood >= n

def task_6_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    tree_idx = BlockType.TREE.value
    curr_vec = closest_blocks[tree_idx, :, 0]
    prev_vec = closest_blocks_prev[tree_idx, :, 0]
    curr_d = jax.numpy.linalg.norm(curr_vec)
    prev_d = jax.numpy.linalg.norm(prev_vec)
    dense_reward = 0.01 * (prev_d - curr_d)
    sparse_reward = inventory_diff.wood
    gate = (sparse_reward == 0)
    return sparse_reward + gate * dense_reward + health_penalty

def task_6_network_number():
    return GLOBAL_TO_LOCAL[0]

def task_7_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=8):
    return jnp.greater_equal(inventory.stone, n)

def task_7_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    sr = jnp.asarray(inventory_diff.stone, dtype=jnp.float32)
    curr_vec = closest_blocks[BlockType.STONE.value, :, 0]
    prev_vec = closest_blocks_prev[BlockType.STONE.value, :, 0]
    l2_curr = jnp.linalg.norm(curr_vec)
    l2_prev = jnp.linalg.norm(prev_vec)
    dr = 0.01 * (l2_prev - l2_curr)
    reward = sr + (jnp.equal(sr, 0.0) * dr)
    return reward + health_penalty

def task_7_network_number():
    return GLOBAL_TO_LOCAL[3]

def task_8_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=16):
    return inventory.arrows >= n

def task_8_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    sparse_reward = inventory_diff.arrows
    dist_prev = jax.numpy.linalg.norm(closest_blocks_prev[BlockType.CRAFTING_TABLE.value, :, 0])
    dist_curr = jax.numpy.linalg.norm(closest_blocks[BlockType.CRAFTING_TABLE.value, :, 0])
    dense_reward = 0.01 * (dist_prev - dist_curr)
    return sparse_reward + (sparse_reward == 0) * dense_reward + health_penalty

def task_8_network_number():
    return GLOBAL_TO_LOCAL[8]

def task_9_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    jnp = jax.numpy
    return achievements[Achievement.ENTER_DUNGEON.value]

def task_9_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    jnp = jax.numpy
    # Sparse reward: change in player level (descending gives positive reward)
    sparse_reward = player_level_diff
    # Dense reward: move closer to LADDER_DOWN (channel 37), using l2 distance to the closest instance (k=0)
    ladder_down_idx = 37
    prev_dist = jnp.linalg.norm(closest_blocks_prev[ladder_down_idx, :, 0])
    curr_dist = jnp.linalg.norm(closest_blocks[ladder_down_idx, :, 0])
    dense_reward = 0.01 * (prev_dist - curr_dist)
    return sparse_reward + (sparse_reward == 0) * dense_reward + health_penalty

def task_9_network_number():
    return GLOBAL_TO_LOCAL[10]

def task_10_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    jnp = jax.numpy
    target = 1
    return jnp.greater_equal(inventory.bow, target)

def task_10_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    jnp = jax.numpy
    chest_idx = BlockType.CHEST.value
    # Distances to closest chest (prev and current)
    prev_vec = closest_blocks_prev[chest_idx, :, 0]
    curr_vec = closest_blocks[chest_idx, :, 0]
    dist_prev = jnp.linalg.norm(prev_vec)
    dist_curr = jnp.linalg.norm(curr_vec)
    sparse_reward = inventory_diff.bow
    dense_reward = 0.01 * (dist_prev - dist_curr)
    return sparse_reward + (sparse_reward == 0) * dense_reward + health_penalty

def task_10_network_number():
    return GLOBAL_TO_LOCAL[11]

def task_11_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    target = 8
    return monsters_killed[1] >= target

def task_11_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    sparse_reward = monsters_killed_diff[1]
    dense_reward = 0.0
    return sparse_reward + (sparse_reward == 0.0) * dense_reward + health_penalty

def task_11_network_number():
    return GLOBAL_TO_LOCAL[15]

def task_12_is_done(inventory, inventory_diff, closest_blocks, closest_blocks_prev, player_level, monsters_killed, player_intrinsics, player_intrinsics_diff, achievements, n=1):
    return achievements[Achievement.ENTER_GNOMISH_MINES.value]

def task_12_reward(inventory_diff, closest_blocks, closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff, achievements_diff, health_penalty):
    sparse_reward = player_level_diff
    dense_reward = 0.0
    return sparse_reward + (sparse_reward == 0.0) * dense_reward + health_penalty

def task_12_network_number():
    return GLOBAL_TO_LOCAL[16]
