# mahjong-tile-reader-v2

[English](README.md) | **日本語** | [简体中文](README.zh-CN.md)

`TileReaderNetV2` は、四人立直麻雀における他家の手牌読みおよび放銃危険度推定のための局単位因果 Transformer モデル（パラメータ数 `27.06M`）である。一局の公開イベント列（および任意の自家手牌）を入力とし、単一の順伝播によって他家 3 名に対する 9 種類の予測（向聴数分布、聴牌確率、振り聴確率、待ち形分類、理論待ち牌、役ありロン可能牌、打点打点区分、役マルチラベル、各牌の所持確率）を同時に出力する。

天鳳鳳凰卓の選別済み牌譜（2018–2026 年、`1,573,453` 局 / `16,665,069` 手）で学習し、ゲーム単位で重複なく分割した評価用 `32,358` 局（`342,697` 手 / `17,270,320` 公開行動境界）に対してサブサンプリングなしの全量評価を行った。

## v1 からの主な改修点と動機

従来の `v1`（`5.56M` パラメータ）を実戦譜で検証する中で判明した 5 つの構造的課題を解決するために再設計した。

1. **イベント単位の厳密な現物判定**：河の配列比較（`kawa_rec`）に依存する近似では、立直宣言直前の同巡捨て牌を現物と誤認する不具合があった。本実装では、学習データ生成とオンライン推論の双方で `ExactReadingStateMachine` を単一ソースとして共有し、`own_disc`・`riichi_gen`・`temp_gen`（加槓を含む）をイベント単位で厳密に更新する。
2. **場に見えている 4 枚と自家手牌内の 4 枚目の分離**：自家手牌を含めた `tiles_seen >= 4` で危険度を 0 にしてしまうと、自家が 4 枚目を保持している場合にロンされ得るケースを見落とす。`pub_seen >= 4`（公開情報のみで 4 枚見え）のみを放銃不可としてマスクする設計に改めた。
3. **局全体の非打ち切り入力（`L <= 192`）**：系列長上限を `L = 64` から `L = 192` へ拡張し、データセット全 1,700 万手（最長 `165` イベント）を欠落なく保持する。赤ドラ、鳴きの消費牌（`consumed`）、鳴き元の情報もすべて入力に含めた。
4. **グローバルシャッフルと長さバケッティング**：シャード単位の逐次読み込みによる同一局内の局所的過学習を排除するため、`16.66M` 手全体をエポックごとにシャッフルした上で局所ウィンドウ内で系列長ソートを行い、さらにエポック間で視点座席をローテーションする。
5. **面子分解による翻数・役の厳密な教師ラベル生成**：ヒューリスティックな打点推定では平和・三色同順・一気通貫・双碰の役牌・単騎の対々和や待ち牌のドラが漏れやすかった。Rust 製ビルダーで全聴牌局面の面子分解を厳密に計算し、役ありロン可能牌と期待翻数区分を生成している。

さらに学習時に 10% の確率で自家手牌を隠蔽（`self_hand_dropout`）することで、単一の重みで自家視点と公開情報のみの観戦視点の双方に対応する。

## 評価結果

評価セット全 `342,697` 手（`17,270,320` 公開ステップ、`val_sup_steps = 0`）での測定値は以下の通りである。

| 評価項目 | 自家視点 (Egocentric) | 公開情報のみ (Public-Only) |
|---|---:|---:|
| `val_loss.total` | `3.0870` | `3.1138` |
| `table_danger` ROC-AUC / PR-AUC / ECE | `0.9325` / `0.2140` / `0.00054` | `0.9308` / `0.2059` / `0.00056` |
| `tenpai` ROC-AUC / PR-AUC / ECE | `0.9429` / `0.6974` / `0.00446` | `0.9424` / `0.6952` / `0.00416` |
| 副露数別 `tenpai` AUC (`0` / `1` / `2` / `3+`) | `0.9014` / `0.8596` / `0.8373` / `0.9003` | `0.9003` / `0.8581` / `0.8360` / `0.8996` |
| `ron_waits` ROC-AUC / PR-AUC / ECE | `0.7571` / `0.1948` / `0.00080` | `0.7491` / `0.1858` / `0.00097` |
| `hand_waits` ROC-AUC / PR-AUC / ECE | `0.8348` / `0.1890` / `0.00043` | `0.8297` / `0.1806` / `0.00055` |
| `shanten` Acc / Macro-F1 | `59.09%` / `0.5977` | `58.97%` / `0.5963` |
| `furiten` ROC-AUC | `0.8248` | `0.8217` |
| `shape` Macro-AUC / Macro-F1@0.5 / Best-F1 | `0.7141` / `0.1625` / `0.3691` | `0.7089` / `0.1563` / `0.3646` |
| `han` Acc / Macro-F1 | `54.13%` / `0.4173` | `53.34%` / `0.4028` |
| `yaku` Macro-AUC | `0.9077` | `0.9034` |
| `hand_hold` ROC-AUC / PR-AUC / ECE | `0.7597` / `0.5489` / `0.00078` | `0.7486` / `0.5264` / `0.00100` |

`v1` ベースライン（`5.56M` パラメータ、48k 局 × 3 エポック）との比較：

| 指標 | `v1` | `v2` (Egocentric) | 備考 |
|---|---:|---:|---|
| `table_danger` ROC-AUC | `0.9088` | `0.9325` | `+0.0237` |
| `table_danger` LogLoss / ECE | `0.07553` / `0.00109` | `0.06380` / `0.00054` | LogLoss 15.5% 減、ECE 半減 |
| `tenpai` ROC-AUC (`meld3+`) | `0.9393` (`0.8540`) | `0.9429` (`0.9003`) | 3 副露以上で `+0.0463` |
| `shape` Macro-F1@0.5 (`chiitoi`) | `0.1317` (`0.1476`) | `0.1625` (`0.2338`) | 七対子 F1@0.5 `+0.0862` |
| `han` Macro-F1 (`3han` / `4-5han`) | `0.4003` (`0.1860` / `0.3372`) | `0.4173` (`0.2990` / `0.4258`) | 厳密ラベル下で中高打点が改善 |

CPU のみを用いた 1 半庄（10 局 / 650 ステップ）の一括推論時間は `0.87s` である。

## 学習済みモデル重み

最適化器状態を除外した推論用重みを [GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0) にて公開している。

| ファイル名 | 精度 | サイズ | SHA-256 | 備考 |
|---|---|---:|---|---|
| `tilereader_v2_anneal_fp32.pt` | FP32 | `103.29 MB` | `1518e7219cf4067d0d11df5d2d0b57c88bd37f42e85a30606d30a693ddc7276f` | 最終推奨版（2023–2026 年均一アニーリング後）、元 ckpt との誤差 `0.0` |
| `tilereader_v2_anneal_fp16.pt` | FP16 | `51.67 MB` | `07ad2b0157bfc7f0cdc3529f9204bb04042675a4e596c4e755b38a89a77e39d3` | 軽量半精度版、確率値の最大絶対誤差 `2.82e-4` |
| `tilereader_v2_stage1_fp16.pt` | FP16 | `51.67 MB` | `ee753901567508a268fc516c51046814f86b628ddf475ecc0ef14588707fac4f` | Stage 1（2018–2026 年全体学習、直近アニーリング前） |

## 導入と推論例

```bash
pip install -r requirements.txt
# 開発用インストールの場合
pip install -e .
```

`v2.0.0` Release から重みを `release_assets/` に配置後、同梱の MJAI サンプル譜で動作確認できる。

```bash
python -u examples/infer_mjai.py \
  --ckpt release_assets/tilereader_v2_anneal_fp16.pt \
  --mjai examples/sample_hand.jsonl \
  --view-seat 0
```

観戦視点（公開情報のみ）で実行する場合は `--public-only` を付与する。

```bash
python -u examples/infer_mjai.py \
  --ckpt release_assets/tilereader_v2_anneal_fp16.pt \
  --mjai examples/sample_hand.jsonl \
  --view-seat 0 \
  --public-only
```

Python からの呼び出し例：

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

## データ構築と再学習

Rust 製ビルダー（`rust_builder`）のビルドおよび単体テスト：

```bash
cargo build --release --manifest-path rust_builder/Cargo.toml
cargo test --manifest-path rust_builder/Cargo.toml
```

`manifest.tsv`（`game_id<TAB>path` 形式）から `TR2V0001` バイナリシャードを生成する：

```bash
./rust_builder/target/release/tr2_builder \
  --manifest /path/to/train_manifest.tsv \
  --out-dir ./data/train_full \
  --num-shards 256 \
  --workers 10
```

3 段階の学習・評価パイプライン（Stage 1 主学習 → Stage 2 近 4 年均一アニーリング → Stage 3 両視点全量評価）：

```bash
DATA_DIR=./data OUT_DIR=./outputs bash scripts/run_plan_b.sh
```

なお `TR2HandDataset` では WSL2 等でのページキャッシュ肥大化に伴う `SIGBUS` 回避のため、`mmap` ではなく `os.pread` によるオンデマンド読込を採用している。

## テストと関連ドキュメント

独立単体テスト（外部データセット不要）：

```bash
python -u tests/test_tilereader_v2.py
```

詳細仕様：
- アーキテクチャおよび状態機械：[English](ARCHITECTURE.md) | [日本語](ARCHITECTURE.ja.md) | [简体中文](ARCHITECTURE.zh-CN.md)
- モデルカードおよび全頭詳細指標：[English](MODEL_CARD.md) | [日本語](MODEL_CARD.ja.md) | [简体中文](MODEL_CARD.zh-CN.md)
- リリース手順メモ：[RELEASE_GUIDE.md](RELEASE_GUIDE.md)

## 引用 (Citation)

```bibtex
@misc{mian2026tilereaderv2,
  author       = {MiaN2603},
  title        = {TileReaderNetV2: Hand-Level Causal Modeling for Opponent Hand Reading in Riichi Mahjong},
  year         = {2026},
  howpublished = {\url{https://github.com/MiaN2603/mahjong-tile-reader-v2}}
}
```

## ライセンス

MIT License ([LICENSE](LICENSE))
