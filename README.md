# Scaffolder for DMC

基于 [Scaffolder](https://openreview.net/forum?id=EpVe8jAjdx)（ICLR 2024 Spotlight）的 DeepMind Control Suite (DMC) 适配版本。Scaffolder 使用特权观测（privileged observations）来辅助训练部分可观测任务的策略，本仓库在原始代码基础上完成了 DMC 环境的适配和现代依赖兼容。

原始论文和代码见 [DREAMERV3_README.md](DREAMERV3_README.md) 和 [原始 README (Scaffolder)](https://github.com/penn-pal-lab/scaffolder)。

## 环境安装

使用 [uv](https://docs.astral.sh/uv/) 管理 Python 环境：

```bash
# 创建虚拟环境 (Python 3.10)
uv venv --python 3.10 .venv
source .venv/bin/activate

# 安装所有依赖 (GPU 服务器)
uv add 'jax[cuda12]' optax tensorflow-probability dm-control mujoco \
      cloudpickle rich numpy 'ruamel.yaml>=0.17' tensorflow tensorboard

# Mac 本地开发 (CPU only)
uv add jax optax tensorflow-probability dm-control mujoco \
      cloudpickle rich numpy 'ruamel.yaml>=0.17' tensorflow tensorboard
```

## 快速开始

### DMC 训练 (GPU)

```bash
# walker_walk, 视觉输入, small 模型
XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 \
  python -u dreamerv3/train.py \
  --logdir ./results/dmc_walker_walk \
  --configs dmc_vision,small \
  --jax.prealloc False
```

### DMC 训练 (CPU, 本地验证)

```bash
MUJOCO_GL=glfw python -u dreamerv3/train.py \
  --logdir ./results/test \
  --configs dmc_vision \
  --run.steps 1000 \
  --jax.prealloc False \
  --jax.platform cpu \
  --batch_size 2 --batch_length 16 \
  --envs.amount 1 --envs.parallel none \
  --rssm.deter 64 --rssm.units 64 --rssm.stoch 4 --rssm.classes 4
```

### 查看结果

```bash
tensorboard --logdir ./results/
```

## 配置系统

所有配置在 `dreamerv3/configs.yaml`，通过 `--configs` 组合多个配置块，命令行可覆盖任意参数：

- **环境配置**: `dmc_vision`（像素输入）, `dmc_proprio`（状态输入）
- **模型大小**: `xsmall`, `small`, `medium`, `large`, `xlarge`
- **调试**: `debug`, `sanity_check`
- **任务格式**: `--task dmc_walker_walk`, `--task dmc_cheetah_run`

```bash
# 示例：cheetah_run, 中等模型
python -u dreamerv3/train.py --logdir ./results/cheetah --configs dmc_vision,medium --task dmc_cheetah_run
```

## JAX 显存管理

GPU 训练时务必禁用 JAX 预分配，否则会占满显存：

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# 或限制显存比例
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
```

## 相较原始代码的改动

所有改动均在基础设施层面，**未修改算法核心代码**：

1. `setup.py` → `pyproject.toml`：兼容 uv 包管理
2. `dreamerv3/embodied/core/config.py`：适配 ruamel.yaml 新版 API
3. `dreamerv3/train.py`：修复 `make_env` 中的变量名 bug；TensorBoard logger 改为可选
4. `dreamerv3/embodied/core/logger.py`：修复 ffmpeg 7.x 兼容性（移除已删除的 `fifo` filter）

## 项目结构

```
dreamerv3/
  agent.py          # Agent, WorldModel, ImagActorCritic, VFunction
  behaviors.py      # Greedy (默认), Random, Explore
  nets.py           # DualRSSM, DualMultiEncoder, RSSM, MLP 等
  ninjax.py         # 自定义 JAX 模块系统
  jaxagent.py       # JAX ↔ numpy 桥接, JIT, checkpoint
  train.py          # 入口: 解析配置, 创建环境/agent/replay
  configs.yaml      # 所有配置项
  embodied/
    core/           # Driver, Config, Logger, Checkpoint 等基础设施
    envs/           # DMC, Atari, Gymnasium 等环境适配器
    replay/         # 经验回放 (Uniform, Reverb 等)
    run/            # 训练循环 (train, train_full_eval 等)
```

## 引用

```bibtex
@inproceedings{hu2024privileged,
  title={Privileged Sensing Scaffolds Reinforcement Learning},
  author={Edward S. Hu and James Springer and Oleh Rybkin and Dinesh Jayaraman},
  booktitle={The Twelfth International Conference on Learning Representations},
  year={2024},
}
```
