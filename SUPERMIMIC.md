> 历史实验记录。安装方式见 [项目首页](README.md)。命令中的本地模型、数据、视频与日志需另行准备。

# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone both repos as siblings:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic
```

## Usage

Available task IDs:

- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation

Train a world model and policy:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  <TASK_ID> --runner.run_name <description>
```

Play back a trained model:

```bash
uv run src/supermimic/scripts/play.py \
  <TASK_ID> --wandb-path <RUN_PATH>
```

## Unitree G1 羽毛球

两台 G1 根据实时来球在 MuJoCo 中连续对打。林丹风格的左手 G1 与李宗伟风格的右手 G1 各有独立的选球和动作模型。[运行说明与模型参数](BADMINTON.md)

全场任务 `SuperMimic-Badminton-Power-G1` 支持双机并行强化学习、脚步和跳杀专项训练，以及独立开球的逐分评测。[全身控制、训练和实测录像](POWER_RL.md)

`SuperMimic-Badminton-Placement-G1` 支持有选手引拍和三轴手腕控制的双机对拉，可输出实际触拍拍面、离拍速度和逐拍落点。[运行命令和同球腕控对照](POWER_RL.md#三轴手腕控制选手引拍与实际落点) · [1∶1 场地与下肢实测](POWER_RL.md#实尺球场与大步对拉)

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
