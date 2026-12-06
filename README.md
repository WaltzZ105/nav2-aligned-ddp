# NAV2 · 视觉 LoRA 与视觉关键帧 Memory v2

在原生 NAV2 上从 Qwen3.5-4B 基础权重开始训练。输入是单目 RGB、指令、最近 16 个已执行动作和同一路径的历史视觉记忆。模型预测热图及候选格上的三步动作。此分支是交接版本，原有训练入口见 [基线说明](BASELINE.md)。

| 模块 | 更新方式 | 峰值 LR |
|---|---|---:|
| Qwen 语言注意力 | 沿用 40 个投影上的 LoRA，rank 8、α 16 | 6e-5 |
| Qwen ViT | 每个视觉 Transformer block 的 attn.qkv、attn.proj、mlp.linear_fc1、mlp.linear_fc2，LoRA rank 16、α 16、dropout 0。原 ViT 权重、patch embedding 和 merger 冻结 | 2e-5 |
| 输入投影、NAV2 网格解码器、双头、v2 Memory 压缩器和读取器 | 联合训练 | 6e-5 |

三个参数组均用 30 个优化器更新步线性升到峰值，再按整个数据预算做余弦衰减至峰值的 10%。AdamW β=(0.9,0.999)，weight decay 0.01，全局梯度裁剪 1，全局 batch 32。视觉 LR 和 rank 是本次待验证的实验设置。

## 数据如何连到 Memory

HF 的全量快照含 30,752 个训练 episode 和 9,076,146 条索引状态。准备程序遍历全部 12 份训练索引，以三步动作块的起点（step % 3 == 0）组成决策池，按池大小换算本次总步数。每 40 次均衡抽样中，纯 FFF、其他前进、左、右、STOP 分别占 3、9、12、12、4 个位置。池中各状态按固定种子抽取，允许重复。准确池大小和实际总步数写在 release-index.json。

祖先键由源 archive、scene、episode、指令和当前动作前缀组成。只读当前分支的严格祖先，缺失的祖先跳过；分叉后的兄弟节点不进入历史。每两次决策写一帧，当前步预测后才写入；历史保留近期 16 帧和远期 16 帧。每帧经当前 ViT、2×2 池化和指令调制的压缩器生成 4 个 1024 维 token，由第二层网格解码器门控读取。训练沿用 20% 整段记忆丢弃，否则逐帧以 10% 概率丢弃。

**原训练数据可直接复用。** 本地生成的 SQLite 保存祖先位置。训练时从 HF 快照的 TAR 读取历史 JPEG，每次用当前视觉 LoRA 重新编码，并对历史侧回传梯度。只有冻结的原始 Qwen 纯文本指令向量离线预计算。闭环评测按实际执行的轨迹建立记忆。

## 1. 安装和下载

需要 Linux、支持 BF16 的 NVIDIA GPU 和 CUDA PyTorch。以下是四张 A800 的环境示例。模型进程和模拟器进程使用两个独立的 Python 环境。

```bash
git clone -b vit-lora-memory-v2 https://github.com/WaltzZ105/nav2-aligned-ddp.git
cd nav2-aligned-ddp
conda create -y -n nav2-memory python=3.12
conda activate nav2-memory
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python memory_vit/test_memory_vit.py
```

先在 [HF 数据集页面](https://huggingface.co/datasets/WaltzZ105/nav2-r2r-rxr-aligned-20261128) 接受条款；已有完整快照可直接提供其本地路径。训练数据约 330 GB，还要为本地索引、模型和周期断点留空间。

```bash
export DATA=/data/nav2-aligned
export MODEL=/data/models/Qwen3.5-4B
export WORK=/data/nav2-memory-index
export RUN=/data/runs/nav2-vit-lora-memory
hf auth login
hf download WaltzZ105/nav2-r2r-rxr-aligned-20261128 --repo-type dataset \
  --revision b4272d6b3bf188533d452aa044747376ee8dc425 --local-dir "$DATA"
hf download Qwen/Qwen3.5-4B --local-dir "$MODEL"
```

## 2. 准备一次

```bash
bash launch.sh prepare --data-root "$DATA" --verify-only
python memory_vit/prepare_release.py --root "$DATA" --out "$WORK"
CUDA_VISIBLE_DEVICES=0 python memory_vit/text_cache.py --work "$WORK" --model "$MODEL"
```

第一条命令逐文件核对 SHA-256。第二条为整个训练集建索引；如已有该版本生成的 release-index.json，直接执行第三条。索引中记录 DATA 的绝对路径。第三条只需一张 GPU，重复执行会校验文本缓存。保持同一个 WORK 和 MODEL 续训。

## 3. 准备闭环评测并先短测

需要 Habitat-Lab / Habitat-Sim 0.2.4、可用的 EGL 驱动、R2R-VLNCE v1-3-preprocessed 的 val_unseen.json.gz，以及有权使用的 MP3D 场景（glb 与 navmesh）。训练 HF 快照仅含观测和监督，这些模拟器资产需另行准备。[模拟器安装和场景目录示例](https://github.com/WaltzZ105/nav2/blob/main/docs/SIMULATOR.md) · [VLN-CE 官方数据说明](https://github.com/jacobkrantz/VLN-CE)

```bash
export SIM_PY=/path/to/nav2-sim/bin/python
export EPISODES=/data/datasets/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz
export SCENES=/data/scene_datasets
# SCENES/mp3d/<scene>/<scene>.glb
common=(--model "$MODEL" --work "$WORK" --sim-python "$SIM_PY" --episodes "$EPISODES" \
        --scenes "$SCENES" --gpus 0 1 2 3 --micro 1)
python memory_vit/run.py "${common[@]}" --out "${RUN}-smoke" --every 3 --limit 4 --until-step 3
```

上面的短测会执行三个真实更新、写入断点、释放训练 GPU，再用同一断点进行四条固定 episode 的 Habitat 闭环。每卡 micro=1，四卡累计八次后更新，全局 batch 32。检查 smoke 目录中 train/train.jsonl 的 vision、language 梯度、history_frames 和 gate，以及 eval-000003/summary.json 中的 trace_verified。初始化时记忆门控为零，第一步压缩器梯度可以为零。四条 episode 只检查链路，无法用来判断策略效果。

## 4. 正式训练、恢复与 best

在训练环境执行。上面的 shell 数组 common 和环境变量需在同一终端定义。

```bash
python memory_vit/run.py "${common[@]}" --out "$RUN" --every 5000 --limit 128
```

默认每 5,000 个优化器更新和最后一步保存完整可恢复断点，随后跑固定的 128 条 R2R-CE val_unseen。每次选择最多 3 个动作再观察，遇 STOP 终止，最多 220 个原子动作。SR、SPL 以 0–1 表示。评测范围取自版本化的 panel640.json。128 条为过程中选权重的小面板；最终可另跑 640 条，其中包含这 128 条。

- train/train.jsonl 保留逐步损失、各组 LR、梯度裁剪前范数、历史帧数及门控。前 3 步、每 20 步和存档步另存各组裁剪后梯度。
- train/step-XXXXXX/model.pt 包含视觉和语言 LoRA、Memory、双头和投影；配套 rank-*.pt 包含优化器分片及随机状态。使用原基础模型加载。
- eval-XXXXXX/summary.json 保存 SR、SPL 等指标；同目录保存逐 episode 结果和逐决策动作、记忆帧龄。
- best.json 总是指向当前最高 SR 对应的 model.pt。相同 SR 保留较早断点。各周期断点均保留，可独立复核。
- 中断后在相同资源布局（卡数和 micro）、相同数据、同一 RUN 下重复正式命令。控制器自动恢复最后完整断点；若训练已存档而评测中断，会先补该次评测。未达存档点的更新从上一个存档重做。

单独用 best 跑完整 640 条：

```bash
BEST=$(python -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(p/json.loads((p/"best.json").read_text())["checkpoint"])' "$RUN")
python memory_vit/evaluate.py --model "$MODEL" --joint "$BEST" --model-python "$(command -v python)" \
  --sim-python "$SIM_PY" --episodes "$EPISODES" --scenes "$SCENES" --gpus 0 1 2 3 \
  --limit 640 --hours 12 --out "$RUN/best-640"
```

## 已验证的运行环境和范围

2026-12-06，在两张 RTX 5090（32 GB）、PyTorch 2.8.0+cu128、Transformers 5.20.2 上，用提交 `2692520536ac` 运行了实际 Qwen3.5-4B 训练和 Habitat 闭环。上面第 1 节的 cu124 安装示例面向 A800；5090 请使用支持该卡的 CUDA PyTorch 构建。本次使用机器已有的模型和模拟器环境。

- 从 HF 已发布的 part-04 提取 4,096 条真实训练状态，R2R 和 RxR 各半，使用独立短测索引和原始 TAR 里的图像及标签。每步全局 batch 32。这个短测覆盖分片读取和祖先检索，全量 12 份索引的构建与长训仍待在目标机执行。
- 完成 3 步训练，保存语言与视觉 LoRA、Memory、双头、输入投影及两个 rank 的优化器分片。重启训练进程，从第 3 步恢复至第 4 步。第 2 步视觉 LoRA 和 Memory 压缩器的裁剪后梯度范数分别为 0.04875 和 3.39e-7。
- 第 3、4 步的权重分别完成相同 2 条 R2R val_unseen 闭环。两次的记忆写入、帧龄、三步动作执行轨迹均通过校验。两次均为 0/2 成功，best.json 按相同 SR 保留第 3 步。该样本量和训练长度仅用于验收执行链路。
- CPU 回归测试另覆盖分支祖先检索、视觉适配器梯度及恢复、训练和在线写入特征一致性、best-SR 选择。
