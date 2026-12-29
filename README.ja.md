# TileReaderNetV2

[English](README.md) | **日本語** | [简体中文](README.zh-CN.md)

`TileReaderNetV2` は、四人立直麻雀における他家の手牌読みと放銃危険度推定のための局単位因果 Transformer（27.06M パラメータ）である。天鳳鳳凰卓の選別済み牌譜 1,573,453 局（2018–2026 年）で学習し、非公開の他家手牌を入力とせず、公開イベント列（および任意の自家手牌）から三家の向聴数・聴牌・振り聴・待ち・役・打点区分・34 牌放銃確率を単一の順伝播で推定する。

## 評価結果

評価セット全 342,697 手（17,270,320 ステップ）および 8,000 手の生牌サブセットにおける計測値は以下の通りである。

| 項目 | 計測結果 |
|---|---|
| 放銃率推定精度 | **99.94%**（延べ 5.87 億回の平均較正誤差 0.054%） |
| 放銃危険度識別 | **93.3%**（公開情報のみの観戦視点 **93.1%**） |
| 立直への生牌回避 | 最安全 5 牌 **2.3%** vs 最危険 3 牌 **17.4%**（7.6 倍） |
| 立直待ち読み精度 | 真の待ち牌が危険上位 5 枚に **59.2%**、10 枚に **83.2%** |
| 非立直手の聴牌読み精度 | **94.3%**（予測 < 5% 帯の未聴牌率 **99.2%**） |
| 向聴数読み精度 | 誤差 1 向聴以内 **96.7%**（完全一致 **59.1%**） |
| 役読み精度 | 清一色 **98.8%** · 混一色 **98.0%** · 役牌 **96.5%** · 対々和 **96.2%** · 七対子 **92.0%** |
| 推論時間 | CPU 単体で 1 半庄（約 650 ステップ）**0.87 s** |

詳細な統計指標（`ROC-AUC`, `PR-AUC`, `LogLoss`, `ECE`）と `v1` ベースラインとの定量比較は [MODEL_CARD.ja.md](MODEL_CARD.ja.md) を参照。

## 出力例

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

## 重みと使い方

推論用重み（最適化器状態を除去済み）は [GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0) で配布している。

| ファイル | サイズ | 備考 |
|---|---:|---|
| `tilereader_v2_anneal_fp16.pt` | 51.7 MB | 標準推論用（FP32 との確率差最大 0.0003 未満） |
| `tilereader_v2_anneal_fp32.pt` | 103.3 MB | 全精度版（2023–2026 年鳳凰卓へ適合済み） |
| `tilereader_v2_stage1_fp16.pt` | 51.7 MB | Stage 1 重み（2018–2026 年均一学習） |

```bash
pip install -e .
python -u examples/infer_mjai.py --ckpt release_assets/tilereader_v2_anneal_fp16.pt --view-seat 0
# 公開情報のみの観戦視点には --public-only を指定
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

## ドキュメント

- 全指標・学習設定・`v1` 比較：[MODEL_CARD.ja.md](MODEL_CARD.ja.md)（[English](MODEL_CARD.md) / [简体中文](MODEL_CARD.zh-CN.md)）
- アーキテクチャ・状態機械・`TR2V0001` 仕様：[ARCHITECTURE.ja.md](ARCHITECTURE.ja.md)（[English](ARCHITECTURE.md) / [简体中文](ARCHITECTURE.zh-CN.md)）
- チェックサム・リリース手順：[RELEASE_GUIDE.md](RELEASE_GUIDE.md)
- 単体テスト：`python -u tests/test_tilereader_v2.py` および `cargo test --manifest-path rust_builder/Cargo.toml`
- 再学習スクリプト：[scripts/run_plan_b.sh](scripts/run_plan_b.sh)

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
