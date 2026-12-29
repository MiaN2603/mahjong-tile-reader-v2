# TileReaderNetV2

[English](README.md) | [日本語](README.ja.md) | **简体中文**

`TileReaderNetV2` 是一个面向四人立直麻将对手手牌推演与放铳风险估计的局级因果 Transformer（27.06M 参数）。模型基于天凤凤凰卓 2018–2026 年 1,573,453 局对局训练，在不接触对手暗牌的条件下，仅根据公开桌面事件流（及可选的自家手牌），在单次前向中输出三家向听数、听牌率、振听、待牌、役种、番段与 34 张牌的点炮概率。

## 评测表现

在 342,697 手未见凤凰卓对局（17,270,320 个公开决策步）及其中 8,000 手生牌切片上的评测结果如下：

| 评估维度 | 实测结果 |
|---|---|
| 读铳率准确度 | **99.94%**（5.87 亿次预测平均校准偏差 0.054%） |
| 避铳判断准确度 | **93.3%**（纯公开观战视角 **93.1%**） |
| 立直生牌避铳 | 最安全 5 张生牌放铳率 **2.3%**，最危险 3 张 **17.4%**（7.6×） |
| 读立直待牌准确率 | 真实待牌落入前 5 危险生牌 **59.2%**，前 10 达 **83.2%** |
| 读非立直手听牌准确率 | **94.3%**（预测 < 5% 时实际未听占 **99.2%**） |
| 读向听数准确率 | 误差 ≤ 1 向听 **96.7%**（精确命中 **59.1%**） |
| 役种识别准确率 | 清一色 **98.8%** · 混一色 **98.0%** · 役牌 **96.5%** · 对对 **96.2%** · 七对 **92.0%** |
| 推理耗时 | CPU 整半庄（约 650 步）**0.87 s** |

完整统计指标（`ROC-AUC`、`PR-AUC`、`LogLoss`、`ECE`）及与早期 `v1` 版本的定量对照见 [MODEL_CARD.zh-CN.md](MODEL_CARD.zh-CN.md)。

## 输出示例

```bash
python -u examples/infer_mjai.py --ckpt release_assets/tilereader_v2_anneal_fp16.pt --view-seat 0
```

```text
[Shimocha (+1) | seat 1 [RIICHI]]  tenpai=1.000  top_danger: 5s:13.51%, 6m:13.24%, 4m:10.92%  genbutsu: 3p,7p,8p,7s,9s,S
[Toimen   (+2) | seat 2]           tenpai=0.193  shanten=1 (0.56)  top_yaku: tanyao=0.94
[Kamicha  (+3) | seat 3]           tenpai=0.001  shanten=3+ (0.76)

[Table Danger]  Top-5 danger: 5s:15.55%, 6m:15.21%, 4m:12.56%, 5m:11.97%, 8s:10.36%
                Safest:       8p:0.00%, 9s:0.00%, S:0.03%, 3p:0.23%, E:0.49%
```

## 权重与用法

推理权重（已剥离优化器状态）托管于 [GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0)：

| 权重文件 | 大小 | 说明 |
|---|---:|---|
| `tilereader_v2_anneal_fp16.pt` | 51.7 MB | 默认推理权重（半精度，与 FP32 概率最大差 < 0.0003） |
| `tilereader_v2_anneal_fp32.pt` | 103.3 MB | 全精度最终权重（已完成 2023–2026 打法校准） |
| `tilereader_v2_stage1_fp16.pt` | 51.7 MB | Stage 1 权重（2018–2026 全年代均匀训练） |

```bash
pip install -e .
python -u examples/infer_mjai.py --ckpt release_assets/tilereader_v2_anneal_fp16.pt --view-seat 0
# 纯公开观战视角可附加 --public-only
```

```python
import json
from tilereader import TILE34_NAMES, TileReaderV2Predictor

predictor = TileReaderV2Predictor.from_checkpoint("release_assets/tilereader_v2_anneal_fp16.pt")
with open("examples/sample_hand.jsonl", encoding="utf-8") as f:
    events = [json.loads(line) for line in f if line.strip()]

last_step = predictor.predict_mjai_hand(events, view_seat=0)[-1]
top5_danger = sorted(zip(TILE34_NAMES, last_step["table_risk"]), key=lambda x: -x[1])[:5]
```

## 相关文档

- 评测指标、训练配方与 `v1` 对照：[MODEL_CARD.zh-CN.md](MODEL_CARD.zh-CN.md)（[English](MODEL_CARD.md) / [日本語](MODEL_CARD.ja.md)）
- 模型结构、单源状态机与 `TR2V0001` 格式：[ARCHITECTURE.zh-CN.md](ARCHITECTURE.zh-CN.md)（[English](ARCHITECTURE.md) / [日本語](ARCHITECTURE.ja.md)）
- 校验和与发布说明：[RELEASE_GUIDE.md](RELEASE_GUIDE.md)
- 单元测试：`python -u tests/test_tilereader_v2.py` 与 `cargo test --manifest-path rust_builder/Cargo.toml`
- 训练复现脚本：[scripts/run_plan_b.sh](scripts/run_plan_b.sh)

## 引用与协议

```bibtex
@misc{mian2026tilereaderv2,
  author       = {MiaN2603},
  title        = {TileReaderNetV2: Hand-Level Causal Modeling for Opponent Hand Reading in Riichi Mahjong},
  year         = {2026},
  howpublished = {\url{https://github.com/MiaN2603/mahjong-tile-reader-v2}}
}
```

MIT License ([LICENSE](LICENSE))。
