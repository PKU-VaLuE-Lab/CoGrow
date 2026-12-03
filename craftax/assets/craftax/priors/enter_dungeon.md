# EnterDungeon planner prior

The immutable whole-task objective is to enter the first dungeon from a fresh world. Success is determined solely by reaching absolute player floor 1.

The player starts on absolute floor 0 with ten surface kills, so the down-ladder is already unlocked. Entering floor 1 requires standing on that ladder and issuing DESCEND; tools and crafting are unnecessary. Survival and exploration remain parts of this single control problem and do not strengthen its success condition.

fixed-prior PPO and CoGrow receive this identical single-leaf initialization. The fixed-prior baseline keeps it fixed; CoGrow retains its existing evidence-based training-time decision mechanism. The existing `down_ladder_within` and `down_ladder_unlocked` predicates remain available to that mechanism, but their availability does not imply an initial or predetermined split.

Retain the established environment, native observations, PPO settings, initial checkpoint, reward scales, reset rules, evaluation protocol, and CoGrow decision mechanism. Ladder shaping retains the existing capped-distance calculation and 0.01 dense scale, applied only when both states contain an unlocked down-ladder on the same floor. Add no policy coordinates, generated code, or other runtime features.
