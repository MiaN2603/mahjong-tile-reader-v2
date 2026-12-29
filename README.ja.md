# TileReaderNetV2

[English](README.md) | **日本語** | [简体中文](README.zh-CN.md)

四人立直麻雀向けの他家手牌読み・放銃危険度推定モデル（パラメータ数 `27.06M`、天鳳鳳凰卓 2018–2026 年 `1,573,453` 局学習）。他家の非公開手牌を一切入力せず、河・副露・立直・ドラ（および任意の自家手牌）のみから三家の向聴数・聴牌・振り聴・待ち・役・打点区分・34 牌放銃確率を一度に推論する。

## 性能サマリー

未学習の鳳凰卓 `342,697` 手（`17,270,320` ステップ）および `8,000` 手の生牌帯域評価における実測値：

| 項目 | 実測値 |
|---|---|
| 放銃確率の較正精度 | **`99.94%`**（延べ 5.87 億回の平均誤差 **`0.054%`**） |
| 放銃危険度の識別力 | **`93.3%`**（公開情報のみの観戦視点 **`93.1%`**） |
| 立直への生牌安全度 | 最安全 5 牌 **`2.3%`** vs 最危険 3 牌 **`17.4%`**（**`7.6 倍`**） |
| 立直待ち牌の的中率 | 真の待ち牌が危険上位 5 枚に **`59.2%`**、10 枚に **`83.2%`** |
| 非立直の聴牌判別 | **`94.3%`**（`< 5%` 安全帯の未聴牌率は **`99.2%`**） |
| 向聴数の推定 | 誤差 1 向聴以内 **`96.7%`**（完全一致 **`59.1%`**） |
| 役識別 | 清一色 **`98.8%`** · 混一色 **`98.0%`** · 役牌 **`96.5%`** · 対々和 **`96.2%`** · 七対子 **`92.0%`** |
| 推論速度 | CPU 単体で 1 半庄（約 650 ステップ） **`0.87 秒`** |

詳細な統計指標（`ROC-AUC` / `PR-AUC` / `LogLoss` / `ECE`）および旧版 `v1` との比較は [MODEL_CARD.ja.md](MODEL_CARD.ja.md) を参照。

## 出力例

同梱譜 [examples/sample_hand.jsonl](examples/sample_hand.jsonl)（東 1 局 4 巡目：下家 `7s` 立直、対面 `3p` ポン `8p` 切り、上家 么九牌切り）に対する出力：

```text
[Shimocha (+1) | seat 1 [RIICHI]]  tenpai=1.000  top_danger: 5s:13.51%, 6m:13.24%, 4m:10.92%  genbutsu: 3p,7p,8p,7s,9s,S
[Toimen   (+2) | seat 2]           tenpai=0.193  shanten=1 (0.56)  top_yaku: tanyao=0.94
[Kamicha  (+3) | seat 3]           tenpai=0.001  shanten=3+ (0.76)

[Table Danger]  Top-5 danger: 5s:15.55%, 6m:15.21%, 4m:12.56%, 5m:11.97%, 8s:10.36%
                Safest:       8p:0.00%, 9s:0.00%, S:0.03%, 3p:0.23%, E:0.49%
```

## 重みと使い方

[GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0) から重みを `release_assets/` に保存する：

| ファイル | サイズ | 推奨用途 |
|---|---:|---|
| `tilereader_v2_anneal_fp16.pt` | `51.7 MB` | 通常利用（軽量半精度、FP32 との差 `0.0003` 未満） |
| `tilereader_v2_anneal_fp32.pt` | `103.3 MB` | 完全精度版（2023–2026 年鳳凰卓適合済み） |
| `tilereader_v2_stage1_fp16.pt` | `51.7 MB` | Stage 1 重み（2018–2026 年均一学習） |

```bash
pip install -r requirements.txt
python -u examples/infer_mjai.py --ckpt release_assets/tilereader_v2_anneal_fp16.pt --view-seat 0
# 公開情報のみの観戦視点は --public-only を追加
```

```python
import json
from tilereader import TILE34_NAMES, TileReaderV2Predictor

pred = TileReaderV2Predictor.from_checkpoint("release_assets/tilereader_v2_anneal_fp16.pt")
events = [json.loads(line) for line in open("examples/sample_hand.jsonl", encoding="utf-8") if line.strip()]
last = pred.predict_mjai_hand(events, view_seat=0)[-1]
top5 = sorted(zip(TILE34_NAMES, last["table_risk"]), key=lambda x: -x[1])[:5]
```

## ドキュメント

- 全指標・学習設定・`v1` 比較：[MODEL_CARD.ja.md](MODEL_CARD.ja.md)（[English](MODEL_CARD.md) / [简体中文](MODEL_CARD.zh-CN.md)）
- アーキテクチャ・状態機械・`TR2V0001` 仕様：[ARCHITECTURE.ja.md](ARCHITECTURE.ja.md)（[English](ARCHITECTURE.md) / [简体中文](ARCHITECTURE.zh-CN.md)）
- チェックサム・リリース手順：[RELEASE_GUIDE.md](RELEASE_GUIDE.md)
- 単体テスト：`python -u tests/test_tilereader_v2.py` および `cargo test --manifest-path rust_builder/Cargo.toml`

## 引用・ライセンス

```bibtex
@misc{mian2026tilereaderv2,
  author       = {MiaN2603},
  title        = {TileReaderNetV2: Hand-Level Causal Modeling for Opponent Hand Reading in Riichi Mahjong},
  year         = {2026},
  howpublished = {\url{https://github.com/MiaN2603/mahjong-tile-reader-v2}}
}
```

MIT License ([LICENSE](LICENSE)).
