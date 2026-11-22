Voyager-Craftax typed-library prior.
Task: UnlockGnomishLadder.
On absolute floor 1, kill eight hostile monsters so its down ladder is unlocked; descent is not required.
The terminal predicate is immutable:
{"conditions": [{"level": 1, "type": "player_level_equals"}, {"kills": 8, "type": "current_level_kills_at_least"}], "type": "all"}
The library may append one non-terminal typed card every 50M frames
only after the current conditional validation is at least 0.30.
It may not split/rewrite/delete/reorder existing library records,
roll back, alter native reward, or pass language to the policy.
