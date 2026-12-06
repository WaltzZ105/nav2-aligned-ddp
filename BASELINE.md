# NAV2 原生 DDP · R2R/RxR 扩量训练

用本项目原来的 PyTorch / DDP 训练入口，在 2026-11-28 发布的 R2R 和英语 RxR 训练集上，从 Qwen3.5-4B 的预训练权重初始化。输入为一张 RGB、导航指令和最近 16 个实际动作，输出为 31 × 37 的热图和每个格子的三步动作分布。基础权重和视觉模块冻结，训练 40 处语言注意力投影的 LoRA（rank 8、alpha 16）、输入投影和 NAV2 输出头。

| | 旧 GH200 对照 | 本仓库 |
|---|---:|---:|
| 训练 episode | 15,502 | 30,752 |
| 索引状态 | 3,932,724 | 9,076,146 |
| 全局 batch | 32 | 32 |
| 峰值学习率 | 6e-5 | 6e-5 |
| 更新步数 | 122,897（历史权重） | 283,630（计划） |

默认四卡，每卡 8 条，每次反传后更新一次。AdamW 的 `betas=(0.9, 0.999)`、`weight_decay=0.01`、梯度裁剪 1.0，前 30 次更新 warmup，然后 cosine 衰减。数据准备沿用旧 NAV2 的五组均衡抽样，每 40 个抽样位置分配 3 个仅 FFF、9 个其他 F、12 个 L、12 个 R 和 4 个 STOP。全量数据都进入候选池，抽样预算等于数据量，同一状态可能重复抽到，部分状态可能未被抽到。最后一个全局批次有 18 条，按实际样本数和动作监督格数汇总损失。

## 1. 安装环境

需要 Linux、NVIDIA GPU 和 Python 3.12。下面以 A800、A100 或 H100 可用的 PyTorch cu124 为例。其他 GPU 请先安装支持该卡型的 PyTorch 构建。

```bash
git clone https://github.com/WaltzZ105/nav2-aligned-ddp.git
cd nav2-aligned-ddp
conda create -y -n nav2-ddp python=3.12
conda activate nav2-ddp
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.is_bf16_supported())'
```

训练直接读取 TAR 中的 JPEG 和 NPZ。训练环境只需数据和基础模型。闭环 SR 测评需另外准备 Habitat 和 MP3D 场景。

## 2. 下载数据和模型

在 HF 数据集页面登录并同意条款后，下载权限会自动开通。训练机使用同一个 HF 账号的读取权限登录。完整数据约 330 GB，建议为数据、基础模型、检查点和临时文件至少预留 380 GB。数据盘、模型盘和输出盘可分别指定。 [HF 数据集](https://huggingface.co/datasets/WaltzZ105/nav2-r2r-rxr-aligned-20261128)

```bash
hf auth login
hf download WaltzZ105/nav2-r2r-rxr-aligned-20261128 \
  --repo-type dataset --revision b4272d6b3bf188533d452aa044747376ee8dc425 \
  --local-dir /data/nav2-aligned
hf download Qwen/Qwen3.5-4B --local-dir /data/models/Qwen3.5-4B
```

已有完整快照时，从下一节开始。目录要保留 `dataset_release.json`、`UPLOAD_COMPLETE.json`、`CHECKSUMS.jsonl.gz`、`indexes/` 和 `shards/`。数据按 HF 快照原样摆放，TAR 保持原文件。要逐一复核所有文件的 SHA-256，可对上面固定的 revision 执行下面的命令。它会读取约 330 GB。

```bash
bash launch.sh prepare --data-root /data/nav2-aligned --verify-only
```

## 3. 生成协议、短测、正式训练

```bash
bash launch.sh prepare \
  --data-root /data/nav2-aligned \
  --model-path /data/models/Qwen3.5-4B \
  --work-dir "$PWD/work/aligned"

export CUDA_VISIBLE_DEVICES=0,1,2,3
export NPROC_PER_NODE=4
protocol="$PWD/work/aligned/protocol.json"
output="$PWD/runs/aligned-b32"

bash launch.sh preflight --protocol "$protocol" --output "$output" --micro 8
bash launch.sh train --protocol "$protocol" --output "$output" --micro 8
```

准备阶段校验索引、偏移表、分片大小与训练计数，生成固定随机种子的采样序列和训练协议。预检执行真实前向、反向、优化器更新，检查 LoRA 和双头梯度、最后的不足 32 条批次，以及恢复断点后的下一次更新。正式训练会重新初始化模型和优化器，短测权重保存在单独的预检目录。

如果每卡 8 条显存不足，把两条命令中的 `--micro 8` 都改为 `--micro 4`，四卡自动累积 2 次，仍保持全局 batch 32。代码接受单节点 1、2、4、8 卡，以及使 `GPU 数 × 每卡 micro × 累积 = 32` 的组合。四卡 A800 是本次 GPU 验收使用的配置。

## 4. 查看日志与续训

- `checkpoints/train_log.jsonl` 记录热图损失、动作损失、学习率、全局样本数和吞吐。这个快照是 train-only，日志不含离线验证或闭环 SR。
- `checkpoints/latest.pt` 是训练参数权重，供测评。每 500 步及最后一步保存，最后一步也会保存编号权重。
- `checkpoints/resume_latest.pt` 包含模型、AdamW、已完成步数和各 rank 的随机状态。续训用原协议、原 GPU 数、原 micro 和原输出目录，重新执行同一条 `train` 命令。换输出目录或换协议可开始一轮新实验。
- `checkpoints/COMPLETE.json` 写入完成步数和耗时。

## 5. 交付验收

2026-11-29，核对了 12 份正式训练索引的 SHA-256、状态计数和原 NAV2 输入字段。四张 A800 使用 Torch 2.6.0+cu124 和 Transformers 5.20.2，在本版分片中抽取的 146 条真实状态上跑通了准备、预检和 5 次正式入口优化器更新。短测覆盖 R2R 和 RxR 各 73 条、最后一批 18 条、单独标签 TAR 读取，以及保存并恢复模型、AdamW、随机状态后继续更新。最终 `latest.pt` 和 `resume_latest.pt` 均已写出。试跑验证训练链路，正式 283,630 步训练由接手方运行。

源码沿用公开 NAV2 仓库的模型、LoRA、损失和采样逻辑。该训练入口直接通过 PyTorch DDP 启动。闭环评测代码与模拟器部署步骤见原仓库。 [原 NAV2 仓库](https://github.com/WaltzZ105/nav2)
