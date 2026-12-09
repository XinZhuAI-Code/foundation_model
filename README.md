# FusionMAE · TokaFM v2.4

本工程从规范化网格上的窗口文件开始，完成多装置 0D、1D、2D 信号的掩码预训练、验证、断点续训和按 Query 预测。训练代码位于 `tokafm/`。所有命令都在包含 `pyproject.toml` 的目录执行。

## 本机试跑

在 PowerShell 中激活已装有 PyTorch 的环境。本机的 `data/demo` 已含 16 个训练窗口、4 个验证窗口。

```powershell
cd C:\Users\20386\code\FusionMAE
conda activate main
python -m tokafm.train --data data/demo --output runs/demo --preset smoke --steps 3 --batch-size 2
```

新检出的工程可用下面的命令生成同一份模拟数据。生成器要求输出目录尚未创建。已有 PyTorch 的环境可以从源码目录直接运行。需要安装成 Python 包时运行 `python -m pip install -e .`。

```bash
python -m tokafm.demo_data --output data/demo
```

## 真实数据

`--data` 指向含 `train/` 和 `val/` 的父目录，两者都至少存一个 `.pt`。加载器递归读取各目录。请先按放电炮号划分训练集、验证集与测试集；同一炮的相邻窗口应留在同一个集合。读取对象是用 `torch.save` 保存的字典，张量在 CPU 上加载。

| 字段 | 含义 |
| --- | --- |
| `device`、`key` | 注册表装置编号和稳定的窗口标识。固定种子的遮蔽依赖窗口标识。 |
| `fields` | 该窗口包含的诊断条目。每个条目携带 `mod`、`qty`、`chan`、`role`、`kind`、`values`。 |
| `values` | 0D 为 `[10]`，1D 为 `[65,10]`，2D 为 `[65,65,10]`。单帧 2D 也可传 `[65,65]` 加 `t_idx`。 |
| `obs_valid`、`target_valid` | 观测和监督的有效位，可广播至对应网格。缺测处应标明，避免补零被当成真实测量。 |
| `unit`、`sign`、`center`、`scale`、`asinh` | 从训练集冻结的通道变换。输入可保留物理值，推理时用同一组参数做反变换。 |
| `queries` | 可选的输出描述列表。省略时请求窗口中的全部场。每个有效 Query 对全部有效编码行做交叉注意力。 |

真实窗口需先按装置注册表完成 ID 映射、时间及空间对齐。完整窗口契约见 `tokafm/dataset.py` 开头，构造实例见 `tokafm/demo_data.py`。DataLoader 在随机遮蔽后按批内最大长度分别补输入和 Query，生成局部与主干行掩码。注意力跳过 padding，损失只统计有效监督点。

## 单机八卡预训练

在 Linux 服务器的工程根目录中执行。把窗口放到 `data/windows/train/`、`data/windows/val/`，或把 `--data` 替换成实际数据根目录。

```bash
/gfs/foundation_model/foundation_model_env/bin/python -m torch.distributed.run \
  --standalone --nproc-per-node=8 --module tokafm.train \
  --data data/windows --output runs/v2s_seed42 --preset V2-S \
  --steps 20000 --batch-size 8 --accum 4 --seed 42
```

这是联合预训练配置。每卡每个微批 8 个窗口，累积 4 次，8 张卡的标称全局批量是 256。长窗口若超过显存，可在**新训练**中改为 `--batch-size 4 --accum 8`。模型规格、解码器及其余参数可用 `python -m tokafm.train --help` 查看。自动精度在支持 BF16 的 CUDA 设备上使用 BF16。已安装并配置 SwanLab 时，添加 `--swanlab` 开启记录。

训练按已成功提交的优化步数计数。每 500 步默认验证和保存，结束时再验证一次。输出目录中：

- `metrics.jsonl` 记录训练、验证和跳步事件，以及各损失项的有效权重和均值。某项没有有效监督时，其均值记为 `null`。
- `latest.pt` 保存模型、EMA、优化器及数据游标。原命令末尾加 `--resume` 从这里续训，保留原来的 `--steps`、数据、卡数、批量和其余训练配置。需要按计划中途停机时可用 `--stop-after` 设定暂停步数。
- `selected_ema.pt` 保存验证总损失最低的 EMA 权重，用于下面的评估和预测。独立实验请指定新的输出目录。

## 评估和预测

```bash
python -m tokafm.evaluate --checkpoint runs/demo/selected_ema.pt --split data/demo/val
python -m tokafm.predict --checkpoint runs/demo/selected_ema.pt --window data/demo/val/00000.pt --output runs/demo/prediction.pt
```

评估会输出窗口数、总损失与六项指标。复核训练验证指标时使用相同设备、种子、精度和微批大小。预测按输入文件中的请求顺序返回每个场的 `normalized`、`physical` 和请求时间槽 `requested_slots`。推理文件可只提供输入和 Query 描述。
