# Scaffolder for DMC

原始论文和代码见 [DREAMERV3_README.md](DREAMERV3_README.md) 和 [原始 README (Scaffolder)](https://github.com/penn-pal-lab/scaffolder)。

## 环境安装

使用 [uv](https://docs.astral.sh/uv/) 管理 Python 环境

```bash
# 创建虚拟环境 (Python 3.10)
uv venv --python 3.10 .venv
source .venv/bin/activate

# 安装所有依赖
uv add 'jax[cuda12]' optax tensorflow-probability dm-control mujoco \
      cloudpickle rich numpy 'ruamel.yaml>=0.17' tensorflow tensorboard

# CPU
uv add jax optax tensorflow-probability dm-control mujoco \
      cloudpickle rich numpy 'ruamel.yaml>=0.17' tensorflow tensorboard
```

## 快速开始

### DMC 训练 (GPU)

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 \
  python -u dreamerv3/train.py \
  --logdir ./results/dmc_walker_walk \
  --configs dmc_vision,small \
  --jax.prealloc False
```

