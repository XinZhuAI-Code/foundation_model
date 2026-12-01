# TEEM

本仓库包含磁平衡演化基础模型的三模态数据处理、MAST FusionMAE 训练、GenToka 下游评估及对应测试。

- `tools/` 包含数据读取、重采样、分片、质检与归档工具。
- `training/` 包含模型、训练、推理与评估入口。
- `tests/` 包含数据处理与模型协议测试。

使用与训练节点匹配的 PyTorch CUDA 环境安装 `requirements-a100.txt`，训练监控的额外依赖列在 `requirements-a100-monitor.txt`。在仓库根目录运行以下命令查看参数。

```bash
python -m training.launch --help
python -m training.infer --help
python -m training.gentoka_run --help
```

跨机备份读取环境变量 `TEEM_BACKUP_NODES`，其值为 SSH 别名到远端作业目录绝对路径的 JSON 对象。SSH 用户、跳板和密钥由运行者的 SSH 配置提供。自定义传输插件调用回调时传入远端作业目录。

封版工具读取 `TEEM_RELEASE_ROOT`、`TEEM_RELEASE_PRIMARY`、`TEEM_RELEASE_SECONDARY`、`TEEM_RELEASE_NODE2`、`TEEM_RELEASE_NODE3` 和 `TEEM_RELEASE_BRIDGE`。ROOT 与 BRIDGE 为挂载根路径，其他值为各节点在 ROOT 下的目录名。
