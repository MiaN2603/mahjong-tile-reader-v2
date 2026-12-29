# アーキテクチャおよび実装ノート

[English](ARCHITECTURE.md) | **日本語** | [简体中文](ARCHITECTURE.zh-CN.md)

本ドキュメントでは、`TileReaderNetV2` のネットワーク構成、学習・推論間で共通化された状態機械、損失関数のマスキング規則、およびコンパクトバイナリ形式 `TR2V0001` の仕様を解説する。

## 1. テンソル入出力と処理フロー

```text
MJAI stream / TR2V0001
        |
        v
ExactReadingStateMachine (単一ソース。他家のツモ牌は一切入力しない)
   +---> seq_tokens   (B, L<=192, 12)   -> EventStreamEmb -> 10x CausalTransformer (RoPE+SwiGLU) -> h_seq
   +---> raw_board    (N_sup, 19, 34)   -> ExactTileBoardBuilder (GPU, 40ch) -> ModernSuitResNet   -> sp
   +---> step_global  (N_sup, 24)       --+-> FiLM(h_steps + global_proj) -> TileSelfAttnBlock     -> tile_tok (N_sup, 34, 384)
                                          +-> 16d per-opp feat -> opp_queries + TileCrossQuery x2  -> opp_h    (N_sup, 3, 384)
                                                                                                        |
                                                                                                        v
                                                                                    9 Heads + ベイズ統合 table_risk
```

`B` はバッチ内の局数、`N_sup` はそのバッチ内で教師あり学習または評価の対象となる公開行動境界の総数である。空間デコーダおよびクエリ部に入る直前に有効ステップのみを `(N_sup, ...)` へパックすることで、パディングトークンに対する無駄な計算を排除している。

## 2. 単一ソース状態機械 (`ExactReadingStateMachine`)

学習時の特徴抽出と実戦推論時の MJAI パーサを別々に実装すると、鳴きの消費牌（`consumed`）の並び順、赤ドラ判定、あるいはツモ・鳴き時の一時振り聴・同巡現物（`temp_gen`）のリセット条件などで微細な乖離が生じやすい。`v2` では `tilereader/data.py` の `ExactReadingStateMachine` を唯一の状態遷移実装とし、`TR2HandDataset` と `TileReaderV2Predictor` の双方がこれを直接呼び出す（オンライン推論時は `mjai_events_to_sample` が辞書列を `build_hand_sample(..., include_targets=False)` へそのまま渡す）。

データ構造レベルで保証されるゼロリーク・ルール制約：
- 他家の `EV_TSUMO`（`actor != view_seat`）は `seq_tokens` および状態機械に一切入らない。
- `hide_self_hand=True`（または `tehais[view_seat]` に `"?"` が含まれる場合）では、自家の配牌・ツモもすべてスキップされ、`own_hand` と `self_hand_present` はゼロとなる。
- `exact_genbutsu = own_disc | riichi_gen | temp_gen` は打牌・加槓イベントごとに厳密に更新する。
- 枯れ牌の判定を `pub_dead_4`（公開情報のみで 4 枚見え：`pub_seen >= 4`）と `tot_dead_4`（自家手牌込みで 4 枚見え：`pub_seen + own_hand >= 4`）に分離し、自家の手牌に 4 枚目がある牌をロン対象から除外しない。

## 3. 各モジュールの実装詳細

### 3.1 時系列因果バックボーン（17.77M）

- `EventStreamEmbedding`：イベント種別、相対行動席、34 牌 ID、赤ドラ、ツモ切り/手出し、立直宣言牌、`consumed_1/2`、消費牌の赤マスク、相対鳴き対象、巡目バケットの各埋め込みと `tiles_left / 70.0` の線形射影を加算し、`RMSNorm` を通す。
- `CausalTransformerBlock` × 10 層：`d_model=384, nhead=6, ffn_dim=1024`。Pre-RMSNorm、RoPE、SwiGLU、および `F.scaled_dot_product_attention(..., is_causal=True)` を採用し、時刻 `t` が `0..=t` のみ参照する因果性を保証している。

### 3.2 ゼロコピー数牌分離空間デコーダ（2.97M）

34 牌（萬子 0..8、筒子 9..17、索子 18..26、字牌 27..33）に対し単純な `Conv1d(k=3)` を適用すると、`9m` と `1p` や `9s` と `東` など無関係な境界を越えて畳み込まれてしまう。また ROCm 7.2 環境の MIOpen は空間長 34 の小さな 1 次元畳み込みと GroupNorm で性能低下を起こしやすかった。

そこで `ModernSuitLinear3` は、数牌ごとの `Conv1d(k=3, p=1)` および字牌の `Linear(k=1)` と数学的に等価な演算を純粋な GEMM のみで実装している：
1. 数牌 `(N, 27, C)` を `(N, 3, 9, C)` として扱い、字牌 `(N, 7, C)` は独立の `honor_lin` へ通す。
2. `torch.cat([left, suits, right], dim=-1)` で巨大な結合テンソルを確保する代わりに、`suit_lin.weight` を入力チャネル方向に `(w_l, w_m, w_r)` の 3 つに分割し、`F.linear(suits, w_m)`（全 0..8）、`F.linear(suits[:, :, :-1, :], w_l)`（1..8 へ加算）、`F.linear(suits[:, :, 1:, :], w_r)`（0..7 へ加算）をインプレース累積する。

これにより学習済みチェックポイントのキー名・形状を一切変えず（`strict=True` 互換）、`float64` で連結版との数値差 `< 1e-12` を保ったまま、CPU 単体でも 1 半荘（650 ステップ）あたり `0.87s` で推論可能となった。

### 3.3 他家クエリとベイズ統合（4.95M + 1.38M）

`h_steps + global_proj(step_global)` による FiLM 変調と 1 層の `TileSelfAttnBlock` の後、下家・対面・上家に対応する 3 つの学習可能クエリへ `opp_ctx_proj(ctx)` と 16 次元の個別特徴ベクトル（`riichi`, `nmeld/4`, `nmeld_oh(4)`, `score_rel`, `is_oya`, `wind_oh(4)`, `vis_fuuro_dora/4`, `n_disc/18`, `n_tedashi/18`, `tedashi_ratio`）を直接加算し、2 層の `TileCrossQueryBlock` へ入力する。

卓全体の放銃危険度は以下の式で算出する：

$$p_{\text{opp\_risk}}(r, t) = p_{\text{tenpai}}(r) \cdot \bigl(1 - p_{\text{furiten}}(r)\bigr) \cdot p_{\text{ron\_wait}}(r, t) \cdot \mathbb{I}[\text{valid\_ron}(r, t)]$$

$$p_{\text{table\_risk}}(t) = 1 - \prod_{r=0}^{2} \bigl(1 - p_{\text{opp\_risk}}(r, t)\bigr)$$

立直宣言済みの他家に対しては、`probs_from_out` 内で `p_tenpai = 1.0` および `p_shanten[..., 0] = 1.0` を固定値として付与する。

## 4. 条件付きマスク付きマルチタスク損失

`compute_v2_loss` はすべて `float32` で計算し、各タスクの有効サンプルのみで正規化する：

| 損失項目 | 重み | 有効マスク範囲 |
|---|---:|---|
| `shanten` (4-CE) | `0.8` | 非立直の他家 (`~opp_riichi`) |
| `tenpai` (BCE) | `1.0` | 非立直の他家 (`~opp_riichi`) |
| `furiten` (BCE) | `0.4` | 正解が聴牌の他家 |
| `shape` (7-BCE) | `0.6` | 正解が聴牌の他家 |
| `hand_waits` (34-BCE) | `1.2` | 正解が聴牌の他家 |
| `ron_waits` (34-BCE) | `2.5` | 聴牌かつ非振り聴、かつ `(~exact_gen) & (~pub_dead_4)` の生牌のみ |
| `han` (4-CE) | `0.6` | 聴牌かつ役ありロン可能牌が存在する局面 |
| `yaku` (12-BCE) | `0.6` | 聴牌かつ役ありロン可能牌が存在する局面 |
| `hand_hold` (34-BCE) | `1.0` | 全ステップ、かつ `~tot_dead_4` の牌のみ |

## 5. `TR2V0001` バイナリ形式

`rust_builder` は MJAI 牌譜を並列再生し、各局を連続する 3 ブロックのバイナリレコード（`shard_*.bin` + リトルエンディアン `uint64` オフセット配列 `shard_*.idx`）として出力する。データセット読み込み側は `os.pread` による O(1) ランダムアクセスを行う。

1. `HandHeader`（固定 92 バイト）：`game_hash (u64)`, `year (u16)`, `kyoku_idx`, `bakaze`, `kyoku_num`, `honba`, `kyotaku`, `oya`, `init_dora_ind`, `init_dora_aka`, `n_events (u16)`, `n_snaps (u16)`, `hdr_flags (u16)`, `scores[4] (i32)`, `init_tehais[4][13] (u8)`。
2. `EventRec[]`（各 8 バイト）：`ev_type, actor, tile_37, flags, consumed_1, consumed_2, turn, tiles_left`。
3. `TruthSnap[]`（各 16 バイト）：向聴数・待ち形・役・待ち牌が変化したタイミングにのみ出力される差分スナップショット。34 ビットの `hand_waits` と `ron_waits` を `u32` と `yaku_and_hi` の上位ビットへ圧縮格納する。

この形式により、`1,573,453` 局（`16,665,069` 手）の学習コーパス全体を `18.79 GB` に収めている。
