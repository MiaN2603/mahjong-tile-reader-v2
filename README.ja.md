# mahjong-tile-reader-v2

[English](README.md) | **日本語** | [简体中文](README.zh-CN.md)

`TileReaderNetV2` は、四人立直麻雀向けの他家手牌読み・放銃危険度推定モデルである。他家の非公開手牌を一切参照せず、捨て牌（河）・副露・立直宣言・ドラ表示牌（および任意の自家手牌）のみから、他家 3 人の現在状況と各牌の放銃リスクを推論する。

天鳳鳳凰卓の選別済み牌譜 `1,573,453` 局（`16,665,069` 手、2018–2026 年）で学習し、未学習の評価用 `342,697` 手で性能を測定した。

## 実戦においてどの程度当たるのか

機械学習の指標ではなく、麻雀の卓上感覚に置き換えた実測値は以下の通りである。

| 卓上での問い | 未学習の鳳凰卓牌譜における実測値 |
|---|---|
| **相手の立直に対して、危険な生牌と安全な生牌を見分けられるか** | 現物・場 4 枚見えの枯れ牌を除いた「生牌」のみを対象とした場合（`76,982` 局面）、無作為に切ると平均 **`8.47%`** で放銃する。モデルが最も安全と評価した下位 5 枚の平均放銃率は **`2.30%`** に抑えられ、逆に最も危険と警告した上位 3 枚は **`17.41%`** に達する（危険度 **`7.56 倍`** の開き）。また、相手の実際の待ち牌はモデルの危険牌ランキング上位 5 枚に **`59.2%`**、上位 10 枚に **`83.2%`** の確率で含まれる。 |
| **場に聴牌者がいる局面での絞り込みは機能するか** | 役ありロン可能な待ちを持つ相手がいる局面では、モデルの最安全 5 枚の放銃率は **`0.07%`**、最危険 3 枚は **`21.13%`** となる。 |
| **表示される放銃確率（%）は実態と合っているか** | `342,697` 手・延べ 5 億 8,700 万枚の判定において、モデルが予測した放銃率と実際の放銃頻度の平均誤差は **`0.06%`** 未満（`ECE = 0.00054`）である。 |
| **リーチ前のダマテンや仕掛け（副露）の聴牌を見抜けるか** | 非立直の相手について「聴牌している人」と「未聴牌の人」を無作為に並べた場合、モデルは **`94.3%`** の確率で聴牌者により高い聴牌確率を付ける。モデルが `< 5%` と判定した相手の **`99.2%`** は実際に未聴牌であり、`>= 50%` と警告した相手の **`72.9%`** が実際に聴牌している。3 副露以上の仕掛けに対しても **`90.0%`** 超の識別率を保つ。 |
| **相手の向聴数をどの程度当てられるか** | 向聴数区分（`0 / 1 / 2 / 3+`）の完全一致率は **`59.1%`**、**誤差 1 向聴以内には `96.7%`** が収まる（`1,125,156` 局面）。 |
| **仕掛けや河から相手の狙い役を読めるか** | 識別精度（ROC-AUC）は清一色 **`98.8%`**、混一色 **`98.0%`**、役牌 **`96.5%`**、対々和 **`96.2%`**、混全帯・混老頭 **`95.6%`**、七対子 **`92.0%`**、断么九 **`91.2%`** である。 |
| **観戦モード（誰の手牌も見えない状態）でも動くか** | 学習時に 10% の確率で自家手牌を隠して訓練しているため、単一の重みで自家視点と完全公開視点の両方に対応する。公開視点のみでも聴牌識別 **`94.2%`**、卓全体の放銃危険度識別 **`93.1%`**（自家視点 `93.3%`）を維持する。 |
| **計算速度は実用レベルか** | 一般的な CPU 環境で 1 半庄まるごと（10 局・約 650 ステップ）を一括推論しても **`0.87 秒`** で完了する。 |

*注記：全体指標・較正誤差・役識別は評価セット全 `342,697` 手、生牌放銃率の帯域比較と向聴数誤差 1 以内率は同セットから抽出した `8,000` 手での計測値である。`ROC-AUC` / `PR-AUC` / `LogLoss` / `ECE` や旧 `v1` との詳細比較は [MODEL_CARD.ja.md](MODEL_CARD.ja.md) を参照されたい。*

## 実局サンプルでの出力例

同梱譜 [examples/sample_hand.jsonl](examples/sample_hand.jsonl)（東 1 局 4 巡目：下家が `7s` 切り立直、対面が `3p` をポンして `8p` 切り、上家が么九牌を連打）に推論を実行した出力抜粋：

```text
[Shimocha (+1) | seat 1 [RIICHI]]
  tenpai=1.000  furiten=0.004  shanten=0 (1.00)  han=1-2han (0.42)
  top_shapes : ryanmen=0.59, kanchan=0.16, chiitoi=0.14
  top_yaku   : riichi=1.00, pinfu=0.31, tanyao=0.16
  top_danger : 5s:13.51%, 6m:13.24%, 4m:10.92%, 5m:9.77%, 8s:9.23%
  genbutsu   : 3p, 7p, 8p, 7s, 9s, S

[Toimen (+2) | seat 2]
  tenpai=0.193  furiten=0.003  shanten=1 (0.56)  han=1-2han (0.79)
  top_yaku   : tanyao=0.94, yakuhai=0.07

[Kamicha (+3) | seat 3]
  tenpai=0.001  furiten=0.086  shanten=3+ (0.76)

[Table Joint Danger]
  Most dangerous : 5s:15.55%, 6m:15.21%, 4m:12.56%, 5m:11.97%, 8s:10.36%
  Safest         : 8p:0.00%, 9s:0.00%, S:0.03%, 3p:0.23%, E:0.49%
```

対面の `3p` ポン→`8p` 切りから断么九（`94%`）・1 向聴（聴牌率 `19.3%`）と読み切り、上家はほぼ未聴牌（`0.1%`）と判定した上で、現物の放銃率を `0%` に保ちつつ立直への本命危険牌（`5s / 6m / 4m`）を上位に挙げている。

## 旧版 v1 からの改善点

- **立直前後の現物誤判定を修正**：河配列の簡易比較を廃し、打牌・同巡現物・加槓をイベント単位で厳密に追跡する状態機械へ統一した。
- **「自家が 4 枚目を持っている牌」のバグを修正**：場の公開枚数が 4 枚の牌のみ放銃率 0 にし、自家手牌に 4 枚目がある牌を誤って安全牌扱いしないようにした。
- **局の途中打ち切りを撤廃**：入力長を `64` から `192` へ拡張し、データセット全手（最大 `165` イベント）を赤ドラ・鳴き消費牌ごと欠損なく入力する。
- **厳密な面子分解による打点・役ラベル**：ヒューリスティック計算から Rust での全聴牌面子分解に切り替え、平和・三色・一通・待ちドラを正確に教師付けした。
- **4 ヘッドから 9 ヘッド＋両視点対応へ拡張**：向聴数・振り聴・役ありロン可能牌・12 種役タグ・所持牌分布を追加し、観戦視点もサポートした。

## 重みファイルと導入手順

[GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0) から必要な重みを `release_assets/` にダウンロードして使用する（SHA-256 検証値はリリースページの `SHA256SUMS.txt` または [RELEASE_GUIDE.md](RELEASE_GUIDE.md) に掲載）。

| ファイル名 | サイズ | 用途の目安 |
|---|---:|---|
| `tilereader_v2_anneal_fp16.pt` | `51.67 MB` | **通常の推論向け推奨版**（容量半分、FP32 との確率差 `0.0003` 未満） |
| `tilereader_v2_anneal_fp32.pt` | `103.29 MB` | 研究・厳密較正向けの完全精度版（2023–2026 年鳳凰卓へ適合済み） |
| `tilereader_v2_stage1_fp16.pt` | `51.67 MB` | Stage 1（2018–2026 年全期間均一学習、直近アニーリング前） |

依存パッケージを導入し、サンプル譜で動作確認できる：

```bash
pip install -r requirements.txt
python -u examples/infer_mjai.py \
  --ckpt release_assets/tilereader_v2_anneal_fp16.pt \
  --mjai examples/sample_hand.jsonl \
  --view-seat 0
```

`--public-only` を付けると自家手牌を隠した観戦モードに切り替わる。Python コードからの呼び出し例：

```python
import json
from tilereader import TILE34_NAMES, TileReaderV2Predictor

predictor = TileReaderV2Predictor.from_checkpoint("release_assets/tilereader_v2_anneal_fp16.pt")
with open("examples/sample_hand.jsonl", encoding="utf-8") as fh:
    events = [json.loads(line) for line in fh if line.strip()]

last = predictor.predict_mjai_hand(events, view_seat=0)[-1]
top5 = sorted(zip(TILE34_NAMES, last["table_risk"]), key=lambda x: -x[1])[:5]
print("p_tenpai:", last["p_tenpai"])
print("top5_risk:", [(t, round(float(p), 4)) for t, p in top5])
```

## 詳細ドキュメントとテスト

- 全量評価指標・v1 との詳細比較・学習設定：[MODEL_CARD.ja.md](MODEL_CARD.ja.md)（[English](MODEL_CARD.md) / [简体中文](MODEL_CARD.zh-CN.md)）
- モデル構造・状態機械・`TR2V0001` フォーマット：[ARCHITECTURE.ja.md](ARCHITECTURE.ja.md)（[English](ARCHITECTURE.md) / [简体中文](ARCHITECTURE.zh-CN.md)）
- リリース資産・チェックサム：[RELEASE_GUIDE.md](RELEASE_GUIDE.md)
- 単体テスト（`python -u tests/test_tilereader_v2.py` および `cargo test --manifest-path rust_builder/Cargo.toml`）は外部データ不要で実行可能。再学習手順は [scripts/run_plan_b.sh](scripts/run_plan_b.sh) を参照。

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
