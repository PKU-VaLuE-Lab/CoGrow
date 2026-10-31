Generate one fixed, acyclic reward machine for the requested Full Craftax task.
Return only one JSON object, with no Markdown, using this exact top-level shape:

```json
{
  "format": "arm_fm_craftax_reward_machine",
  "format_version": 1,
  "task": "REQUESTED_TASK",
  "terminal_condition": {"type": "..."},
  "states": [
    {
      "id": "unique_lowercase_state_id",
      "goal": "short natural-language state goal",
      "success_condition": {"type": "SUPPORTED_CONDITION"},
      "reward": {
        "progress": {"type": "SUPPORTED_PROGRESS", "field": "WHEN_NEEDED", "target": 1},
        "dense_blocks": [],
        "dense_items": [],
        "achievements": []
      }
    }
  ]
}
```

The machine is a fixed *sequential* finite reward machine: states are entered
in list order, each state transitions irreversibly to the next when its own
success condition is true, and the final state transitions to terminal. This
is deliberately fixed before PPO begins: no online LLM call, state split,
state merge, rewrite, rollback, or generated reward code is allowed. Return
between one and eight states. Every state must have a behaviorally distinct,
short natural-language goal. The final state's success condition and the
top-level `terminal_condition` must be exactly the immutable task objective
provided below, byte-for-byte as JSON structure.

Use only the existing declarative BEAT runtime. Supported success predicates:

- `{"type":"inventory_at_least","field":"wood|stone|coal|iron|diamond|sapling|pickaxe|sword|bow|arrows|torches|ruby|sapphire|potions|books","target":INTEGER}`
- `{"type":"tool_tier_at_least","tool":"pickaxe|sword","tier":INTEGER}`
- `{"type":"player_level_at_least","level":INTEGER}`
- `{"type":"player_level_equals","level":INTEGER}`
- `{"type":"player_health_at_least","health":NUMBER}`
- `{"type":"player_food_at_least","value":NUMBER}`
- `{"type":"player_drink_at_least","value":NUMBER}`
- `{"type":"player_energy_at_least","value":NUMBER}`
- `{"type":"current_floor_has_diamond"}`
- `{"type":"current_level_kills_at_least","kills":INTEGER}`
- `{"type":"down_ladder_within","distance":NONNEGATIVE_INTEGER}`
- `{"type":"down_ladder_unlocked"}`
- `{"type":"all","conditions":[CONDITION,...]}` or `{"type":"any","conditions":[CONDITION,...]}`

Supported reward progress is only inventory, tool, player level, or current
level kills:

- `{"type":"inventory","field":"...","target":POSITIVE_INTEGER}`
- `{"type":"tool","field":"pickaxe|sword","target":POSITIVE_INTEGER}`
- `{"type":"player_level"}` or `{"type":"player_level","target":INTEGER}`
- `{"type":"current_level_kills","target":POSITIVE_INTEGER}`

`dense_blocks` may contain only actual Craftax BlockType names. `dense_items`
may contain only `LADDER_DOWN`. `achievements` may contain only actual Craftax
Achievement names. Use an empty list when a signal is not helpful. Ladder
proximity must be represented as `dense_items: ["LADDER_DOWN"]`, never as a
dense block. Do not add arbitrary code, hidden coordinates, an extra
observation, a reward scale, a health gate to the immutable terminal goal, a
new terminal predicate, or a task-specific environment modification.

Full Craftax facts: floor 0 is the surface, floor 1 the first dungeon, and
floor 2 Gnomish Mines. The surface begins with ten recorded hostile kills, so
its down ladder is already unlocked. Floor-1 clearing requires eight kills on
floor 1; passive kills do not count. A stone sword is a sensible preparation
for floor-1 combat: four wood creates a table, wood pickaxe and stone sword;
one stone is consumed by the sword. Do not require diamond collection for a
dungeon or mines task. `current_level_kills_at_least` must be combined with an
absolute floor condition when it represents floor-1 clearance.

Requested task and immutable terminal condition are appended below.

Quality constraints are mandatory. They are checked before a costly 1B-frame
run, so prefer one broad state over an invalid fine-grained chain.

- Preserve causal order. A separate stone-mining state must follow a wood
  pickaxe state; a separate iron-mining state must follow a stone pickaxe
  state. If you do not include those predecessors, combine their prerequisite
  work into the same broader state rather than placing an impossible state in
  the chain.
- Do not emit a resource/tool/combat/mining state with all of `dense_blocks`,
  `dense_items`, and `achievements` empty when an existing signal directly
  applies. Use `TREE`/`COLLECT_WOOD` for wood, `CRAFTING_TABLE` and the
  relevant `MAKE_*` achievement for tool crafting, `STONE`/`COLLECT_STONE`,
  `COAL`/`COLLECT_COAL`, `IRON`/`COLLECT_IRON`, `FURNACE`/`PLACE_FURNACE` for
  iron-pickaxe work, `DIAMOND`/`COLLECT_DIAMOND` for the final task, and
  `DEFEAT_ORC_SOLIDER` / `DEFEAT_ORC_MAGE` for the floor-1 kill state.
- A state whose purpose is the floor-1 down ladder must restrict its success
  condition with `player_level_equals: 1`, `down_ladder_unlocked`, and the
  intended `down_ladder_within` boundary. It must retain
  `dense_items: ["LADDER_DOWN"]`. Do not use bare ladder proximity, since the
  surface ladder also exists and is already unlocked.
- Keep state count low enough that each state has a useful control problem and
  budget; no redundant resource counter ranges or duplicate terminal states.
