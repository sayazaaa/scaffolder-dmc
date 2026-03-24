# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Scaffolder is a model-based reinforcement learning method that uses **privileged observations** to train better policies for partially-observable tasks. It extends the DreamerV3 codebase with a dual world model architecture. The accompanying **Sensory Scaffolding Suite (S3)** is a benchmark of 10 diverse POMDP tasks (locomotion, dexterous manipulation, piano playing, etc.).

Paper: "Privileged Sensing Scaffolds Reinforcement Learning" (ICLR 2024 Spotlight).

## Development Workflow

### Git & Deployment (ALWAYS follow this order)
1. Make all code changes **locally** (never edit on the server directly)
2. Commit with `git add -A && git commit -m "<message>"`
3. Sync to server: `rsync -av --exclude-from='.rsync-exclude' /Users/sayaza/Documents/Study/1029/scaffolder/ azhang@149:/home/azhang/scaffolder/`
   (`.rsync-exclude` excludes `CLAUDE.md`, `.claude/`, `.venv/`, `logdir/`, `wandb/`, `__pycache__/`, `.DS_Store`)
4. Run on server: `ssh 149 "cd /home/azhang/scaffolder && source .venv/bin/activate && ..."`

### Server Environment
- **SSH**: `ssh 149` (passwordless, host alias configured)
- **Server code path**: `/home/azhang/scaffolder`
- **Python env manager**: `uv` (NOT conda). Virtual env is at `/home/azhang/scaffolder/.venv`
- **Add packages**: `uv add <package>` (run on server inside project dir)
- **Never use `pip install` or `conda` for dependency management**

### JAX Memory Management (CRITICAL)
JAX pre-allocates GPU memory by default. Always set these env vars before running:
```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8   # cap at 80% GPU RAM
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
```
Or pass them inline: `XLA_PYTHON_CLIENT_PREALLOCATE=false python -u dreamerv3/train.py ...`

### Installation (server, one-time setup)
```bash
# On server — uv manages the virtualenv and python version
cd /home/azhang/scaffolder
uv venv --python 3.10   # creates .venv/
source .venv/bin/activate
uv add jax[cuda12]       # GPU JAX — adjust cuda version to match server
uv add -r requirements.txt
uv add -e .              # install package in editable mode
```

### Training (main entry point)
```bash
# General pattern: specify env config + model size config
XLA_PYTHON_CLIENT_PREALLOCATE=false python -u dreamerv3/train.py --logdir ~/logdir/<name> --configs <env_config>,<size>

# Sanity check on server (CPU fallback, small networks)
XLA_PYTHON_CLIENT_PREALLOCATE=false python -u dreamerv3/train.py --logdir ~/logdir/test --configs dmc_cheetah_run,sanity_check

# DMC training example
XLA_PYTHON_CLIENT_PREALLOCATE=false python -u dreamerv3/train.py --logdir ~/logdir/dmc_cheetah --configs dmc_cheetah_run,small
```

### Viewing Results
```bash
tensorboard --logdir ~/logdir/
```

### Config System
All config options live in `dreamerv3/configs.yaml`. Multiple config blocks are composed left-to-right via `--configs block1,block2`. Any config key can be overridden at the command line: `--batch_size 16 --run.train_ratio 32`. Model sizes: `xsmall`, `small`, `medium`, `large`, `xlarge`. Debug/sanity configs: `debug`, `sanity_check`.

### DMC Environment Target
Goal: run Scaffolder on DeepMind Control Suite (DMC) tasks. The `task` config format is `dmc_domain_task` (e.g., `dmc_cheetah_run`, `dmc_walker_walk`). DMC provides privileged state observations alongside pixel observations — privileged states go to the full encoder (`full_mlp_keys`), pixels to the target encoder (`cnn_keys`).

## Architecture

### Dual World Model (Scaffolder's Core Contribution)

Scaffolder trains **two parallel world models** sharing a single training loop:

1. **Target world model** (`s`, `deter`/`stoch`): Encodes only the agent's target (limited) observations. This is what the deployed policy uses.
2. **Full/privileged world model** (`s⁺`, `full_deter`/`full_stoch`): Encodes all observations including privileged sensors. Used to scaffold training.

Key classes in `dreamerv3/agent.py`:
- **`Agent`** — Top-level agent. Owns `WorldModel` and `task_behavior` (an `ImagActorCritic`). The `train()` method trains both world models jointly; `policy()` supports modes: `train`, `eval`, `full_train`, `full_eval`, `explore`.
- **`WorldModel`** — Contains `DualMultiEncoder`, `DualRSSM`, separate heads (`self.heads` for target, `self.full_heads` for privileged), and three imagination functions:
  - `imagine_full_policy_in_full_wm` — privileged policy rolls out in privileged world model
  - `imagine_policy_in_full_wm` — target policy rolls out in privileged world model (augmented imagination via embed predictor)
  - `imagine_policy_in_wm` — target policy rolls out in target world model only
- **`ImagActorCritic`** — Maintains dual actors (`self.actor` / `self.full_actor`), dual critics, dual optimizers. `train()` trains full policy first, then target policy in either the full or target world model (controlled by `config.train_policy_in_full_wm`).
- **`VFunction`** — Value function critic with slow-target updates.

### Key Neural Network Components (`dreamerv3/nets.py`)
- **`DualRSSM`** — Two parallel RSSM sequence models (target + privileged) that share action inputs. Key methods: `observe_combined()`, `img_step()`, `img_full_step()`, `obs_combined_step()`.
- **`DualMultiEncoder`** — Dual encoder that splits observations into target keys vs. privileged keys (controlled by `mlp_keys`/`full_mlp_keys`/`cnn_keys`/`full_cnn_keys` regex patterns). Returns `(embed, full_embed)`.
- **`MultiDecoder`** — Decodes latent states back to observations (separate decoders for target and privileged states).
- **`RSSM`** — Base recurrent state-space model (GRU-based deterministic + categorical stochastic state).
- **`MLP`**, **`Linear`** — Core building blocks with configurable `dims` parameter to select which latent features to use as inputs (`'deter'` vs `'full_deter'`).

### Ninjax (`dreamerv3/ninjax.py`)
Custom lightweight JAX module system. All neural network modules extend `nj.Module`. State management is handled through a global `CONTEXT` dict with `pure()` / `grad()` wrappers that make stateful code compatible with JAX's functional transformations.

### JAX Agent Wrapper (`dreamerv3/jaxagent.py`)
`JAXAgent` wraps the pure-JAX agent with numpy I/O, JIT compilation, device placement, and checkpoint save/load. The `@jaxagent.Wrapper` decorator on `Agent` creates this bridge automatically.

### Embodied Framework (`dreamerv3/embodied/`)
Inherited from DreamerV3, provides the training infrastructure:
- **`core/`** — `Driver` (env stepping loop), `Config`, `Checkpoint`, `Logger`, `Counter`, `Timer`, `BatchEnv`, environment `Wrapper`s
- **`run/`** — Training scripts. Scaffolder primarily uses `train_full_eval.py` which manages three environments (train, eval, full_eval) and alternates between target and privileged policy rollouts.
- **`replay/`** — Experience replay buffers (`Uniform`, `Reverb`, `NaiveChunks`)
- **`envs/`** — Environment adapters (`FromGymnasium`, `FromGym`, `FromDM`, plus specific envs)

### Behaviors (`dreamerv3/behaviors.py`)
- **`Greedy`** — Default task behavior. Instantiates dual critics and the `ImagActorCritic`. The `train()` signature takes three imagination functions (full→full, target→full, target→target).
- **`Random`**, **`Explore`** — Alternative behaviors for exploration.

### Training Flow
1. `train.py:main()` parses configs, creates envs, replay buffer, agent, logger
2. `run/train_full_eval.py` is the main Scaffolder training loop:
   - Three `Driver` instances for train/eval/full_eval environments
   - Data collection alternates between target policy rollouts and full policy rollouts
   - `agent.train()` is called on replay batches, which jointly trains both world models and both actor-critics
   - Periodic evaluation with both target and privileged policies

### Observation Key Routing
The `dual_encoder` config controls which observation keys go to which encoder via regex patterns:
- `mlp_keys` / `cnn_keys` — target (limited) encoder
- `full_mlp_keys` / `full_cnn_keys` — privileged (full) encoder
- `'^$'` matches nothing; `'.*'` matches everything

### Environment Integration
Environments must follow the Gymnasium API and return observation dictionaries. The `task` config string has format `suite_taskname` (e.g., `gymnasium_FO32pxFixedGripper2DBlind7cmPick-v0`). Environment constructors are registered in `train.py:make_env()`.

### SLURM Scripts (`slurm/`)
Example batch job scripts for each S3 task. Use `timeout` + `scontrol requeue` pattern for long-running jobs on preemptible partitions.
