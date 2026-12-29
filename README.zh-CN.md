# mahjong-tile-reader-v2

[English](README.md) | [日本語](README.ja.md) | **简体中文**

`TileReaderNetV2` 是一个面向四人立直麻将对手读牌与放铳危险度估计的局级因果 Transformer 模型（约 `27.06M` 参数）。模型以单局完整公开事件流（及可选自家手牌）作为输入，通过单次前向推理并行输出三家在每个公开行动边界上的 9 组预测：向听数分布、听牌概率、振听概率、听牌型分布、手牌理论听牌、有役可荣点炮牌、打点番段、核心役种多标签及手牌持有概率。

模型基于 2018–2026 年天凤凤凰卓筛选后的 `1,573,453` 局（`16,665,069` 手）训练，并在按完整半庄零重叠切分的 `32,358` 局（`342,697` 手 / `17,270,320` 个公开决策步）上进行了无抽样双视角评估。

## 相比 v1 的改动动机

在复盘检验早期的 `v1`（`5.56M` 参数）时，发现了 5 项直接制约读牌准确度的数据与工程问题，这也是重写 `v2` 的主要依据：

1. **事件级精确现物追踪**：`v1` 通过河牌序列 `kawa_rec` 做近邻反推，会把立直前同巡的生牌误判成现物。`v2` 让数据解码与线上推理共同调用 `ExactReadingStateMachine`，按事件精确维护 `own_disc`、`riichi_gen` 与 `temp_gen`（包含加杠）。
2. **区分桌面公开绝张与自家手握第 4 张**：`v1` 用包含自家手牌在内的 `tiles_seen >= 4` 直接把对应牌放铳率置零，这会误杀“自家手里握第 4 张、但对手正单骑/对倒听该牌”的情形。`v2` 仅在 `pub_seen >= 4`（纯桌面公开已见 4 张）时屏蔽点炮概率。
3. **整局无截断序列（`L <= 192`）**：将序列长度从 `L = 64` 放宽至 `L = 192`（全数据集 1,700 万手最长事件序列为 `165`），同时补齐赤 5、吃碰杠 `consumed` 牌与副露来源方向。
4. **全局跨局打散与长度分桶**：`v1` 按单分片顺序读取，导致同一局相邻巡手高度相关并出现短时记忆过拟合。`v2` 对 `16.66M` 手做全局打散，并在局部窗口内按长度分桶组批，两个 epoch 轮换不同观察视角。
5. **精确拆面子重算番段与役种真值**：`v1` 的启发式 `han` 估计会遗漏平和、三色、一通、双碰役牌、单骑对对以及待牌宝牌。`v2` 配套的 Rust 建库器在每个决策节点执行精确拆面子验证，区分纯手牌理论听牌与严格有役可荣点炮牌。

训练阶段结合 `10%` 的 `self_hand_dropout`，使单套权重同时适配带自家手牌视角与纯公开观战视角。

## 评估结果

全量验证集 `342,697` 手（`17,270,320` 个公开决策边界，`val_sup_steps = 0`）上的双视角测试结果：

| 评估指标 | 带自家手牌 (Egocentric) | 纯公开观战 (Public-Only) |
|---|---:|---:|
| `val_loss.total` | `3.0870` | `3.1138` |
| `table_danger` ROC-AUC / PR-AUC / ECE | `0.9325` / `0.2140` / `0.00054` | `0.9308` / `0.2059` / `0.00056` |
| `tenpai` ROC-AUC / PR-AUC / ECE | `0.9429` / `0.6974` / `0.00446` | `0.9424` / `0.6952` / `0.00416` |
| 分副露 `tenpai` AUC (`0` / `1` / `2` / `3+`) | `0.9014` / `0.8596` / `0.8373` / `0.9003` | `0.9003` / `0.8581` / `0.8360` / `0.8996` |
| `ron_waits` ROC-AUC / PR-AUC / ECE | `0.7571` / `0.1948` / `0.00080` | `0.7491` / `0.1858` / `0.00097` |
| `hand_waits` ROC-AUC / PR-AUC / ECE | `0.8348` / `0.1890` / `0.00043` | `0.8297` / `0.1806` / `0.00055` |
| `shanten` Acc / Macro-F1 | `59.09%` / `0.5977` | `58.97%` / `0.5963` |
| `furiten` ROC-AUC | `0.8248` | `0.8217` |
| `shape` Macro-AUC / Macro-F1@0.5 / Best-F1 | `0.7141` / `0.1625` / `0.3691` | `0.7089` / `0.1563` / `0.3646` |
| `han` Acc / Macro-F1 | `54.13%` / `0.4173` | `53.34%` / `0.4028` |
| `yaku` Macro-AUC | `0.9077` | `0.9034` |
| `hand_hold` ROC-AUC / PR-AUC / ECE | `0.7597` / `0.5489` / `0.00078` | `0.7486` / `0.5264` / `0.00100` |

与 `v1` 基线（`5.56M`，48k 局 × 3 epochs）对照：

| 指标 | `v1` 基线 | `v2` (Egocentric) | 变化说明 |
|---|---:|---:|---|
| `table_danger` ROC-AUC | `0.9088` | `0.9325` | `+0.0237` |
| `table_danger` LogLoss / ECE | `0.07553` / `0.00109` | `0.06380` / `0.00054` | LogLoss 降低 15.5%，ECE 减半 |
| `tenpai` ROC-AUC (`meld3+` AUC) | `0.9393` (`0.8540`) | `0.9429` (`0.9003`) | 3 副露以上 `+0.0463` |
| `shape` Macro-F1@0.5 (`chiitoi` F1@0.5) | `0.1317` (`0.1476`) | `0.1625` (`0.2338`) | 七对子提升 `0.0862` |
| `han` Macro-F1 (`3han` / `4-5han`) | `0.4003` (`0.1860` / `0.3372`) | `0.4173` (`0.2990` / `0.4258`) | 重算精确打点真值后中高番改善明显 |

CPU 单进程跑完一整场半庄（10 局 / 650 步）耗时 `0.87s`。

## 预训练权重

纯推理权重（已剥离优化器状态）托管于 [GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0)：

| 文件名 | 精度 | 大小 | SHA-256 | 说明 |
|---|---|---:|---|---|
| `tilereader_v2_anneal_fp32.pt` | FP32 | `103.29 MB` | `1518e7219cf4067d0d11df5d2d0b57c88bd37f42e85a30606d30a693ddc7276f` | 推荐最终版（含 2023–2026 均匀退火），与原断点数值差 `0.0` |
| `tilereader_v2_anneal_fp16.pt` | FP16 | `51.67 MB` | `07ad2b0157bfc7f0cdc3529f9204bb04042675a4e596c4e755b38a89a77e39d3` | 轻量半精度终版，9 头概率最大差 `2.82e-4` |
| `tilereader_v2_stage1_fp16.pt` | FP16 | `51.67 MB` | `ee753901567508a268fc516c51046814f86b628ddf475ecc0ef14588707fac4f` | Stage 1 2018–2026 全年代权重，未做近四年退火 |

## 安装与运行

```bash
pip install -r requirements.txt
# 或可编辑安装
pip install -e .
```

从 Release 下载权重至 `release_assets/` 后，可运行示例推理脚本：

```bash
python -u examples/infer_mjai.py \
  --ckpt release_assets/tilereader_v2_anneal_fp16.pt \
  --mjai examples/sample_hand.jsonl \
  --view-seat 0
```

传入 `--public-only` 可切换至纯公开观战视角：

```bash
python -u examples/infer_mjai.py \
  --ckpt release_assets/tilereader_v2_anneal_fp16.pt \
  --mjai examples/sample_hand.jsonl \
  --view-seat 0 \
  --public-only
```

Python API 调用方式：

```python
import json
from tilereader import TILE34_NAMES, TileReaderV2Predictor

predictor = TileReaderV2Predictor.from_checkpoint("release_assets/tilereader_v2_anneal_fp16.pt")

with open("examples/sample_hand.jsonl", encoding="utf-8") as fh:
    events = [json.loads(line) for line in fh if line.strip()]

steps = predictor.predict_mjai_hand(events, view_seat=0, hide_self_hand=False)
last = steps[-1]
top5 = sorted(zip(TILE34_NAMES, last["table_risk"]), key=lambda x: -x[1])[:5]
print("p_tenpai:", last["p_tenpai"])
print("top5_risk:", [(t, round(float(p), 4)) for t, p in top5])
```

## 建库与训练复现

编译与测试 Rust 建库器（`rust_builder`）：

```bash
cargo build --release --manifest-path rust_builder/Cargo.toml
cargo test --manifest-path rust_builder/Cargo.toml
```

从 `manifest.tsv`（每行 `game_id<TAB>path`）生成 `TR2V0001` 紧凑二进制分片：

```bash
./rust_builder/target/release/tr2_builder \
  --manifest /path/to/train_manifest.tsv \
  --out-dir ./data/train_full \
  --num-shards 256 \
  --workers 10
```

运行三阶段训练与双视角终评：

```bash
DATA_DIR=./data OUT_DIR=./outputs bash scripts/run_plan_b.sh
```

说明：`TR2HandDataset` 采用 `os.pread` 按需随机读分片而非 `mmap`，用于规避 WSL2 等环境下多进程 Worker 导致的 page cache 内存暴涨与 `SIGBUS` 问题。

## 测试与详细文档

运行独立单元测试（不依赖外部私有数据集）：

```bash
python -u tests/test_tilereader_v2.py
```

详细技术文档：
- 架构与状态机设计：[English](ARCHITECTURE.md) | [日本語](ARCHITECTURE.ja.md) | [简体中文](ARCHITECTURE.zh-CN.md)
- 模型卡片与细分指标：[English](MODEL_CARD.md) | [日本語](MODEL_CARD.ja.md) | [简体中文](MODEL_CARD.zh-CN.md)
- 发布操作记录：[RELEASE_GUIDE.md](RELEASE_GUIDE.md)

## 引用 (Citation)

```bibtex
@misc{mian2026tilereaderv2,
  author       = {MiaN2603},
  title        = {TileReaderNetV2: Hand-Level Causal Modeling for Opponent Hand Reading in Riichi Mahjong},
  year         = {2026},
  howpublished = {\url{https://github.com/MiaN2603/mahjong-tile-reader-v2}}
}
```

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
