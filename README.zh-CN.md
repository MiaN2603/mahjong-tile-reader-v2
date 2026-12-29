# TileReaderNetV2

[English](README.md) | [日本語](README.ja.md) | **简体中文**

四人立直麻将对手读牌与放铳风险预测模型（`27.06M` 参数，天凤凤凰卓 2018–2026 年 `1,573,453` 局训练）。不偷看任何对手暗牌，仅凭弃牌河、副露、立直、宝牌（及可选自家手牌），单次前向输出三家向听数、听牌率、振听、待牌、役种、番段与 34 张牌的点炮概率。

## 实测表现

在 `342,697` 手未见凤凰卓对局（`1,727` 万步）及其中 `8,000` 手生牌切片上的实测结果：

| 维度 | 实测数字 |
|---|---|
| 点炮概率校准度 | **`99.94%`**（5.87 亿次预测与真实放铳率平均偏差仅 **`0.054%`**） |
| 桌面避铳区分度 | **`93.3%`**（纯公开观战视角亦有 **`93.1%`**） |
| 立直生牌安全率 | 最安全 5 张生牌放铳 **`2.3%`** vs 最危险 3 张 **`17.4%`**（**`7.6 倍`**） |
| 立直待牌命中率 | 对手真待牌落入前 5 危险生牌 **`59.2%`**，前 10 **`83.2%`** |
| 非立直抓听牌 | **`94.3%`** 区分度（判为 `< 5%` 安全区中 **`99.2%`** 确实未听） |
| 向听数预测 | 误差 1 向听以内 **`96.7%`**（精确命中 **`59.1%`**） |
| 役种识别 | 清一色 **`98.8%`** · 混一色 **`98.0%`** · 役牌 **`96.5%`** · 对对 **`96.2%`** · 七对 **`92.0%`** |
| 推理速度 | 普通 CPU 算完一整场半庄（约 650 步）耗时 **`0.87s`** |

完整机器学习指标（`ROC-AUC` / `PR-AUC` / `LogLoss` / `ECE`）及与早期 `v1` 版本的详细对比见 [MODEL_CARD.zh-CN.md](MODEL_CARD.zh-CN.md)。

## 输出示例

运行 [examples/infer_mjai.py](examples/infer_mjai.py) 解析自带示例局 [examples/sample_hand.jsonl](examples/sample_hand.jsonl)（东 1 局 4 巡：下家切 `7s` 立直、对家碰 `3p` 切 `8p`、上家连切幺九字牌）：

```text
[Shimocha (+1) | seat 1 [RIICHI]]  tenpai=1.000  top_danger: 5s:13.51%, 6m:13.24%, 4m:10.92%  genbutsu: 3p,7p,8p,7s,9s,S
[Toimen   (+2) | seat 2]           tenpai=0.193  shanten=1 (0.56)  top_yaku: tanyao=0.94
[Kamicha  (+3) | seat 3]           tenpai=0.001  shanten=3+ (0.76)

[Table Danger]  Top-5 danger: 5s:15.55%, 6m:15.21%, 4m:12.56%, 5m:11.97%, 8s:10.36%
                Safest:       8p:0.00%, 9s:0.00%, S:0.03%, 3p:0.23%, E:0.49%
```

## 权重与使用

从 [GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0) 下载权重至 `release_assets/`：

| 权重文件 | 大小 | 说明 |
|---|---:|---|
| `tilereader_v2_anneal_fp16.pt` | `51.7 MB` | 日常推荐版（半精度，与 FP32 误差不到 `0.0003`） |
| `tilereader_v2_anneal_fp32.pt` | `103.3 MB` | 全精度终版（已在 2023–2026 打法上校准） |
| `tilereader_v2_stage1_fp16.pt` | `51.7 MB` | Stage 1 权重（2018–2026 全年代均匀训练） |

```bash
pip install -r requirements.txt
python -u examples/infer_mjai.py --ckpt release_assets/tilereader_v2_anneal_fp16.pt --view-seat 0
# 加上 --public-only 即可体验纯公开观战视角
```

```python
import json
from tilereader import TILE34_NAMES, TileReaderV2Predictor

pred = TileReaderV2Predictor.from_checkpoint("release_assets/tilereader_v2_anneal_fp16.pt")
events = [json.loads(line) for line in open("examples/sample_hand.jsonl", encoding="utf-8") if line.strip()]
last = pred.predict_mjai_hand(events, view_seat=0)[-1]
top5 = sorted(zip(TILE34_NAMES, last["table_risk"]), key=lambda x: -x[1])[:5]
```

## 相关文档

- 详细指标、训练配方与 `v1` 对照：[MODEL_CARD.zh-CN.md](MODEL_CARD.zh-CN.md)（[English](MODEL_CARD.md) / [日本語](MODEL_CARD.ja.md)）
- 网络结构、单源状态机与 `TR2V0001` 格式：[ARCHITECTURE.zh-CN.md](ARCHITECTURE.zh-CN.md)（[English](ARCHITECTURE.md) / [日本語](ARCHITECTURE.ja.md)）
- 文件校验和与发布说明：[RELEASE_GUIDE.md](RELEASE_GUIDE.md)
- 独立测试：`python -u tests/test_tilereader_v2.py` 与 `cargo test --manifest-path rust_builder/Cargo.toml`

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
