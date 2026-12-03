# CoGrow planning prior

- The immutable objective is to collect one diamond from a fresh random
  `Craftax-Symbolic-v1` world with `always_diamond=false`. The PPO substrate,
  observation, optimizer, rollout shape, and final goal cannot be changed.
- Start from the supplied single broad task leaf. Split only an active phase
  when measured attempts and failures show two distinct control problems or a
  credit horizon that is materially too long. A split is not useful merely
  because a milestone contains several ordinary actions.
- Prefer a surface diamond whenever the current surface contains one. The
  controller may use complete current-floor diamond presence for XOR routing;
  the policy still receives no hidden diamond coordinate and must search with
  its ordinary radius-limited observation.
- Absolute floor order is surface 0, dungeon 1, Gnomish Mines 2, sewers 3,
  vaults 4, Troll Mines 5, fire 6, ice 7, and boss 8. Underground descent
  normally requires eight kills on the current floor. Use absolute level and
  current-level kill facts so returning to an earlier floor cannot satisfy a
  later boundary.
- Before committing to the dungeon route, preserve an iron pickaxe, an
  adequate weapon, torches, and useful reserves. Food, drink, energy, and
  health are part of the control problem: gather or consume supplies before
  they become critical, avoid unnecessary combat and projectile exposure, and
  recover when doing so is safer than continuing.
- A diamond-bearing floor calls for exploration and mining. A floor without a
  diamond calls for clearance and descent toward a lower candidate floor.
  Prefer an XOR only when this condition changes the required policy; do not
  duplicate equivalent branches.
- Reuse the existing declarative rewards and facts. Do not request generated code,
  hidden coordinates, replay, phase FIFOs, checkpoint handoffs, rollback, or a
  separate per-phase PPO update.
