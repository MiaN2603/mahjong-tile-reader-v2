# mahjong-tile-reader-v2

`TileReaderNetV2` 是一个用于四麻（日麻）对局复盘和局面分析的对手读牌模型（约 27.06M 参数）。模型输入整局完整公开事件流（可选带自家手牌），在单次前向中同步输出三名对手在每个公开行动边界上的听牌、向听、振听、待牌、可荣点炮牌、听牌型、番数区间、役种及手牌持有概率。

权重基于 2018–2026 年天凤凤凰卓筛选后的 `1,573,453` 局（`16,665,069` 手）训练，并在零重叠切分的 `32,358` 局（`342,697` 手 / `17,270,320` 公开决策步）上完成双视角验证。

## 为什么重写 v2

旧版 v1（`5.56M` 参数）在实际对局复盘中暴露出几个底层问题，v2 主要围绕这几件事重新设计：

- 修正现物与第 4 张牌规则 bug：v1 用跨河近邻比较 `kawa_rec` 会把立直前同巡生牌误标成现物，且把“含自家手牌在内共见 4 张”的牌直接将点炮概率清零（实际对手听牌时自家手里捏着第 4 张打出去依然点炮）。v2 改用与 Rust 建库器逐帧对齐的 `ExactReadingStateMachine`，只对 `pub_seen >= 4` 的公开绝张置零，现物严格按事件序列追踪（含加杠）。
- 放开整局序列长度并补齐动作字段：v1 截断在 `L=64`（中后巡丢失开局河牌），且未编码赤 5、吃碰杠消费牌与副露来源。v2 支持 `L <= 192`（全库 1,700 万手最长事件为 `165`，实际无截断）。
- 消除单分片顺序过拟合：v1 按单个 shard 顺序读取导致相邻巡高度相关，v2 改为全库 `16.66M` 手全局随机打散（局部窗口内按长度分桶组批减小 padding），两个 epoch 轮换不同视角座位。
- 修正番数与拆面子真值：v1 的启发式 `han` 估算漏掉了平和、三色、一通、双碰役牌、单骑对对及待牌宝牌，导致中高番大量落入 `1-2han`。v2 的 Rust 建库器对所有听牌状态精确拆面子并逐张核对有役可荣牌。
- 输出从 4 个头扩展到 9 个头，同时通过 10% `self_hand_dropout` 让单个模型兼容带自家手牌与纯公开观战两种输入。

## 评估结果

全量验证集 `342,697` 手（`17,270,320` 个公开决策步，无抽样）上的实测指标如下：

| 评估项 | 带自家手牌 (Egocentric) | 纯公开观战 (Public-Only) |
|---|---:|---:|
| `val_loss.total` | `3.0870` | `3.1138` |
| `table_danger` ROC-AUC / PR-AUC / ECE | `0.9325` / `0.2140` / `0.00054` | `0.9308` / `0.2059` / `0.00056` |
| `tenpai` ROC-AUC / PR-AUC / ECE | `0.9429` / `0.6974` / `0.00446` | `0.9424` / `0.6952` / `0.00416` |
| ↳ `meld0` / `meld1` / `meld2` / `meld3+` AUC | `0.9014` / `0.8596` / `0.8373` / `0.9003` | `0.9003` / `0.8581` / `0.8360` / `0.8996` |
| `ron_waits` ROC-AUC / PR-AUC / ECE | `0.7571` / `0.1948` / `0.00080` | `0.7491` / `0.1858` / `0.00097` |
| `hand_waits` ROC-AUC / PR-AUC / ECE | `0.8348` / `0.1890` / `0.00043` | `0.8297` / `0.1806` / `0.00055` |
| `shanten` Acc / Macro-F1 | `59.09%` / `0.5977` | `58.97%` / `0.5963` |
| `furiten` ROC-AUC | `0.8248` | `0.8217` |
| `shape` Macro-AUC / Macro-F1@0.5 / Best-F1 | `0.7141` / `0.1625` / `0.3691` | `0.7089` / `0.1563` / `0.3646` |
| `han` Acc / Macro-F1 | `54.13%` / `0.4173` | `53.34%` / `0.4028` |
| `yaku` Macro-AUC | `0.9077` | `0.9034` |
| `hand_hold` ROC-AUC / PR-AUC / ECE | `0.7597` / `0.5489` / `0.00078` | `0.7486` / `0.5264` / `0.00100` |

与旧版 v1（`5.56M`，48k 局×3 epoch）对比：

| 指标 | v1 | v2 (Egocentric) | 说明 |
|---|---:|---:|---|
| `table_danger` ROC-AUC | `0.9088` | `0.9325` | 提升 `0.0237` |
| `table_danger` LogLoss / ECE | `0.07553` / `0.00109` | `0.06380` / `0.00054` | LogLoss 下降 15.5%，ECE 减半 |
| `tenpai` ROC-AUC (`meld3+`) | `0.9393` (`0.8540`) | `0.9429` (`0.9003`) | 三副露以上听牌判断明显变稳 |
| `shape` Macro-F1@0.5 (七对子 F1@0.5) | `0.1317` (`0.1476`) | `0.1625` (`0.2338`) | 含 `shape` 细分 |
| `han` Macro-F1 (`3han` / `4-5han`) | `0.4003` (`0.1860` / `0.3372`) | `0.4173` (`0.2990` / `0.4258`) | 精确重算真值后中高番 F1 上升 |

推理速度：在纯 CPU 上跑完一整半庄（10 局 / 650 帧）约 `0.87s`。

## 权重文件

权重存放在 GitHub Releases（`v2.0.0`），已去除优化器状态：

| 文件 | 精度 | 大小 | SHA-256 | 说明 |
|---|---|---:|---|---|
| `tilereader_v2_anneal_fp32.pt` | FP32 | `103.29 MB` | `1518e7219cf4067d0d11df5d2d0b57c88bd37f42e85a30606d30a693ddc7276f` | 终版（含 2023–2026 均匀退火），与原断点误差 `0.0` |
| `tilereader_v2_anneal_fp16.pt` | FP16 | `51.67 MB` | `07ad2b0157bfc7f0cdc3529f9204bb04042675a4e596c4e755b38a89a77e39d3` | 同上半精度版，9 头概率最大差 `2.82e-4` |
| `tilereader_v2_stage1_fp16.pt` | FP16 | `51.67 MB` | `ee753901567508a268fc516c51046814f86b628ddf475ecc0ef14588707fac4f` | Stage 1 2018–2026 全年代权重，未做近四年退火 |

## 安装与使用

### 安装依赖

```bash
pip install -r requirements.txt
# 或者安装为可编辑包
pip install -e .
```

### 运行示例脚本

下载权重放到 `release_assets/` 后，可以直接用自带的 MJAI 示例局测试：

```bash
python -u examples/infer_mjai.py \
  --ckpt release_assets/tilereader_v2_anneal_fp16.pt \
  --mjai examples/sample_hand.jsonl \
  --view-seat 0
```

加 `--public-only` 可切换为纯公开观战视角（不读取任何自家起手牌和摸牌）：

```bash
python -u examples/infer_mjai.py \
  --ckpt release_assets/tilereader_v2_anneal_fp16.pt \
  --mjai examples/sample_hand.jsonl \
  --view-seat 0 \
  --public-only
```

### Python API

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

### 1. 编译并运行 Rust 建库器

`rust_builder` 把 MJAI 日志解析、向听查表和精确拆面子算番打包进紧凑二进制分片（`TR2V0001`）：

```bash
cargo build --release --manifest-path rust_builder/Cargo.toml
cargo test --manifest-path rust_builder/Cargo.toml
```

输入 `manifest.tsv` 格式为每行 `game_id<TAB>path_to_mjai`：

```bash
./rust_builder/target/release/tr2_builder \
  --manifest /path/to/train_manifest.tsv \
  --out-dir ./data/train_full \
  --num-shards 256 \
  --workers 10
```

### 2. 训练与全量评测

`scripts/run_plan_b.sh` 封装了三阶段流程（Stage 1 全量 2 epoch `mid_late` 主训 → Stage 2 近四年 `K=16 uniform` 退火校准 → Stage 3 全量双视角评估）：

```bash
DATA_DIR=./data OUT_DIR=./outputs bash scripts/run_plan_b.sh
```

需要注意，`TR2HandDataset` 使用 `os.pread` 按需随机读分片而非 `mmap`，在 WSL2 等多 worker 环境下可以避免 page cache 膨胀触发的 `SIGBUS`。

## 测试与文档

跑通全部独立单元测试（不依赖私有训练集）：

```bash
python -u tests/test_tilereader_v2.py
```

更多细节参见：
- [ARCHITECTURE.md](ARCHITECTURE.md)：模型张量流、`ModernSuitLinear3` 无拷贝等价实现、状态机规则与 `TR2V0001` 格式说明
- [MODEL_CARD.md](MODEL_CARD.md)：参数明细、数据集统计、三阶段超参与 9 头完整细分指标
- [RELEASE_GUIDE.md](RELEASE_GUIDE.md)：本地检查与 GitHub Release 上传命令

目录结构：

```text
mahjong-tile-reader-v2/
├── tilereader/
│   ├── __init__.py
│   ├── model.py          # TileReaderNetV2, ExactTileBoardBuilder, ModernSuitLinear3, compute_v2_loss
│   ├── data.py           # ExactReadingStateMachine, TR2HandDataset, collate_tr2_hands
│   └── inference.py      # MJAI 解析与 TileReaderV2Predictor
├── scripts/
│   ├── train.py          # 训练与流式评估主脚本
│   ├── export_weights.py # 权重剥离导出与数值对拍
│   └── run_plan_b.sh     # 三阶段训练脚本模板
├── rust_builder/         # Rust 数据建库工具
├── benchmarks/           # 全量终评 JSON 与训练日志
├── examples/             # CLI 示例与 MJAI 测试局
├── tests/                # 独立单元测试
├── ARCHITECTURE.md
├── MODEL_CARD.md
├── RELEASE_GUIDE.md
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## License

MIT License
