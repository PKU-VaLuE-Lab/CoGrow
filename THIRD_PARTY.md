# Third-party code and dependencies

The CoGrow MIT license applies to original CoGrow code. Upstream code retains its
own license and copyright notices. Those notices identify upstream authors,
not this submission's authors, and are intentionally preserved.

Run `python scripts/fetch_dependencies.py DOMAIN` from the repository root.
The shared fetcher writes checkouts and applies patches in `<domain>/third_party/`;
`scalar` uses `craftax/third_party/`.

- `craftax/third_party/craftax_baselines`: Full Craftax PPO infrastructure derived from
  [Craftax Baselines](https://github.com/MichaelTMatthews/Craftax_Baselines),
  together with the SAC/GRPO and logging adaptations used by the experiments.
  Unused ICM/E3B/RND branches and logging utilities are removed; PPO retains
  native rewards and the weak-prior reward adapter. The upstream MIT notice
  is in `craftax/third_party/craftax_baselines/LICENSE`.
- `pqn.py`, `pqn_wrappers.py`, `batch_renorm.py` in that directory derive from
  [PureJaxQL](https://github.com/mttga/purejaxql), revision
  `47af6d7b35c89ddfe633aaf7341bdb8964cb7cce`, under Apache 2.0
  (`LICENSE-PQN`). Import paths and the entry point are simplified; optional
  checkpoint callbacks preserve model parameters and BatchRenorm state.
- The RoboCasa [PQN-AC trainer](experiments/robocasa_paper/study_pqn.py)
  adapts the continuous-action learner from the same PureJaxQL revision to
  CPU PyTorch. Its upstream terms are included in the
  [Apache 2.0 license](craftax/third_party/craftax_baselines/LICENSE-PQN).
- [Craftax](https://github.com/MichaelTMatthews/Craftax) is installed externally
  at `c3c2e0d038c4e641f9481320c158f457f30c28f3`.
- [Language Table](https://github.com/google-research/language-table) is fetched
  at `42b319d46ec408cfe382cdbf45e71b6cf4be2900`. Its local patch replaces
  TensorFlow GFile with Python open for local simulator state files.
- [MineStudio](https://github.com/CraftJarvis/MineStudio) is fetched at
  `0e0d463fa5385bb0c75d8ef31c8bda3baadea2ce`. Its local patch preserves the
  experiment's parallel-launch behavior. Simulator binaries and
  [STEVE-1 weights](https://huggingface.co/CraftJarvis/MineStudio_STEVE-1.official)
  are separate downloads under their upstream terms.
- [JARVIS-1](https://github.com/CraftJarvis/JARVIS-1), revision
  `aa9bd97debee045cb35b37564c71dee4c465b9ad`, provides external recipes and skill
  data. [Optimus-1](https://github.com/iLearn-Lab/NeurIPS24-Optimus-1), revision
  `409356cc324a3bf64f31653c6bc0f926b672f19c`, and
  [XENON](https://github.com/ml-postech/XENON), revision
  `250e15d2da806f00a1123f5e7c33f8a6edbffbaa`, provide dependency-graph priors.
  They are fetched separately and excluded from this release. The fetch script
  sorts Optimus-1 recipe enumeration, preserving the experiment's ordering.

The Craftax ARM-FM, SkillRL, and Voyager implementations are typed adaptations
for the shared Craftax learner, not copies of those projects' complete agents.
The Minecraft comparison drivers similarly adapt planning mechanisms to the
shared frozen-controller interface.

## October 2026 experiment dependencies

- The retained Full Craftax SCALAR comparison uses
  [flow-rl](https://github.com/renos/flow-rl) at
  `e0d940fc2b193d1d884038b8139d77cffbc7b6e2` and
  [its Craftax fork](https://github.com/renos/Craftax) at
  `96cd5e1706d02b09500e28d7498e635e578e4815`.
  `python scripts/fetch_dependencies.py scalar` prepares the two source archives;
  `craftax/scripts/prepare_scalar_runtime.py` documents the compatibility and
  matched-game patches. These upstream sources retain their original terms;
  the CoGrow MIT license does not relicense them. The small historical symbolic
  source snapshots in `craftax` identify the
  exact runtime used for the retained results.
- [RoboCasa](https://github.com/robocasa/robocasa) is pinned to
  `3443cdf3dd20f9ae8ed41adba442059b506891d0`, and its
  [robosuite](https://github.com/ARISE-Initiative/robosuite) dependency to
  `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`. Use the `robocasa`
  dependency-fetch domain. Simulator sources, their license files, downloaded
  textures/objects/fixtures, and Python environments remain in ignored local
  checkouts; the repository records their identities and required asset subset.
- `minecraft/runtime` retains the project's October Minecraft
  drivers and necessary `self_evolution` modules as a separate runtime. Its
  recent baseline names denote the documented shared-controller adaptations,
  not full replications of the original agents. Their reference list and
  implementation limits accompany the Minecraft bundle.
