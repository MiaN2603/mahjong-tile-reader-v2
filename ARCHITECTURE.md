# Architecture and Implementation Notes

**English** | [日本語](ARCHITECTURE.ja.md) | [简体中文](ARCHITECTURE.zh-CN.md)

This document summarizes the network topology, single-source state machine invariants, loss masking, and compact binary storage format (`TR2V0001`) used by `TileReaderNetV2`.

## 1. Tensor Flow

```text
MJAI stream / TR2V0001
        |
        v
ExactReadingStateMachine (single source of truth; opponent draws excluded)
   +---> seq_tokens   (B, L<=192, 12)   -> EventStreamEmb -> 10x CausalTransformer (RoPE+SwiGLU) -> h_seq
   +---> raw_board    (N_sup, 19, 34)   -> ExactTileBoardBuilder (GPU, 40ch) -> ModernSuitResNet   -> sp
   +---> step_global  (N_sup, 24)       --+-> FiLM(h_steps + global_proj) -> TileSelfAttnBlock     -> tile_tok (N_sup, 34, 384)
                                          +-> 16d per-opp feat -> opp_queries + TileCrossQuery x2  -> opp_h    (N_sup, 3, 384)
                                                                                                        |
                                                                                                        v
                                                                                    9 Heads + Bayesian table_risk
```

`B` denotes the number of hands in a batch and `N_sup` the total number of packed supervised (or evaluated) decision boundaries across those hands. Packing only active steps before entering the spatial and query decoders avoids wasted computation on sequence padding.

## 2. Single-Source State Machine (`ExactReadingStateMachine`)

Maintaining separate feature extractors for offline training and online MJAI inference often introduces subtle state drift, such as mismatched meld `consumed` ordering, akadora tracking, or `temp_gen` resets on draws and calls. `tilereader/data.py` defines a single `ExactReadingStateMachine` shared verbatim by `TR2HandDataset` and `TileReaderV2Predictor`. During online inference, `mjai_events_to_sample` converts MJAI dictionaries into the identical record layout expected by `build_hand_sample(..., include_targets=False)`.

Hard zero-leakage and rule invariants enforced before tensor construction:
- Opponent `EV_TSUMO` events (`actor != view_seat`) never enter `seq_tokens` or `ExactReadingStateMachine`.
- When `hide_self_hand=True` (or when `tehais[view_seat]` contains masked `"?"` tiles), observer starting hands and draws are ignored, leaving `own_hand` and `self_hand_present` zeroed.
- `exact_genbutsu = own_disc | riichi_gen | temp_gen`, updated strictly per discard and kakan event.
- Dead-tile masks are separated into `pub_dead_4` (`pub_seen >= 4`, used to block impossible ron waits without zeroing private fourth copies) and `tot_dead_4` (`pub_seen + own_hand >= 4`, used solely to mask `hand_hold`).

## 3. Model Components

### 3.1 Temporal Causal Backbone (`17.77M` params)

- `EventStreamEmbedding` sums embeddings for event type, relative actor, tile-34, akadora indicator, tsumogiri/tedashi, riichi-discard flag, `consumed_1/2`, consumed-aka mask, relative call target, turn bucket, plus a linear projection of `tiles_left / 70.0`, followed by `RMSNorm`.
- Ten `CausalTransformerBlock` layers (`d_model=384`, `nhead=6`, `ffn_dim=1024`) with Pre-RMSNorm, RoPE, SwiGLU, and PyTorch `scaled_dot_product_attention(..., is_causal=True)`. Causality restricts token `t` to attend only to `0..=t`.

### 3.2 Zero-Copy Suit-Isolated Spatial Decoder (`2.97M` params)

Indexing the 34 tiles linearly (`0..8` man, `9..17` pin, `18..26` sou, `27..33` honors) causes naive `Conv1d(k=3)` layers to bleed across boundaries (`9m <-> 1p`, `9p <-> 1s`, `9s <-> E`). Moreover, small spatial-length `Conv1d + GroupNorm` executes poorly under ROCm 7.2 MIOpen kernels.

`ModernSuitLinear3` implements the exact mathematical equivalent of suit-split `Conv1d(k=3, p=1)` plus an independent `k=1` honor projection using pure GEMMs:
1. Suit channels `(N, 27, C)` are viewed as `(N, 3, 9, C)`, while honor tiles `(N, 7, C)` pass through `honor_lin`.
2. Rather than materializing `torch.cat([left, suits, right], dim=-1)`, `suit_lin.weight` is chunked along the input channel dimension into `(w_l, w_m, w_r)`, accumulating `F.linear(suits, w_m)` across `0..8`, `F.linear(suits[:, :, :-1, :], w_l)` onto `1..8`, and `F.linear(suits[:, :, 1:, :], w_r)` onto `0..7`.

Parameter names and shapes remain unchanged (preserving `strict=True` compatibility with earlier checkpoints), float64 forward/backward matches the concatenated reference within `< 1e-12`, and CPU inference latency drops to `0.87s` per full hanchan (650 steps).

### 3.3 Opponent Queries and Bayesian Fusion (`4.95M + 1.38M` params)

After FiLM conditioning from `h_steps + global_proj(step_global)` and one `TileSelfAttnBlock`, three learned opponent queries receive `opp_ctx_proj(ctx)` plus a 16-dimensional direct per-opponent feature vector (`riichi`, `nmeld/4`, `nmeld_oh(4)`, `score_rel`, `is_oya`, `wind_oh(4)`, `vis_fuuro_dora/4`, `n_disc/18`, `n_tedashi/18`, `tedashi_ratio`), followed by two `TileCrossQueryBlock` layers.

Joint table risk is computed analytically from the predicted heads:

$$p_{\text{opp\_risk}}(r, t) = p_{\text{tenpai}}(r) \cdot \bigl(1 - p_{\text{furiten}}(r)\bigr) \cdot p_{\text{ron\_wait}}(r, t) \cdot \mathbb{I}[\text{valid\_ron}(r, t)]$$

$$p_{\text{table\_risk}}(t) = 1 - \prod_{r=0}^{2} \bigl(1 - p_{\text{opp\_risk}}(r, t)\bigr)$$

For opponents with an active riichi declaration, `probs_from_out` sets `p_tenpai = 1.0` and `p_shanten[..., 0] = 1.0`.

## 4. Masked Multi-Task Loss

`compute_v2_loss` evaluates every loss term in `float32` normalized over its valid conditional mask:

| Term | Weight | Valid Conditioning Mask |
|---|---:|---|
| `shanten` (4-CE) | `0.8` | Non-riichi opponents (`~opp_riichi`) |
| `tenpai` (BCE) | `1.0` | Non-riichi opponents (`~opp_riichi`) |
| `furiten` (BCE) | `0.4` | Ground-truth tenpai opponents |
| `shape` (7-BCE) | `0.6` | Ground-truth tenpai opponents |
| `hand_waits` (34-BCE) | `1.2` | Ground-truth tenpai opponents |
| `ron_waits` (34-BCE) | `2.5` | Tenpai, non-furiten, and live `(~exact_gen) & (~pub_dead_4)` tiles |
| `han` (4-CE) | `0.6` | Tenpai with valid yaku-verified ron waits |
| `yaku` (12-BCE) | `0.6` | Tenpai with valid yaku-verified ron waits |
| `hand_hold` (34-BCE) | `1.0` | All steps on `~tot_dead_4` tiles |

## 5. `TR2V0001` Binary Format

`rust_builder` replays raw MJAI logs in parallel and writes compact hand-level records (`shard_*.bin` + `shard_*.idx` little-endian `uint64` offsets for O(1) `os.pread` access):

1. `HandHeader` (92 bytes): `game_hash (u64)`, `year (u16)`, `kyoku_idx`, `bakaze`, `kyoku_num`, `honba`, `kyotaku`, `oya`, `init_dora_ind`, `init_dora_aka`, `n_events (u16)`, `n_snaps (u16)`, `hdr_flags (u16)`, `scores[4] (i32)`, `init_tehais[4][13] (u8)`.
2. `EventRec[]` (8 bytes each): `ev_type, actor, tile_37, flags, consumed_1, consumed_2, turn, tiles_left`.
3. `TruthSnap[]` (16 bytes each): Delta-encoded truth snapshots emitted only when an opponent's shanten, wait shape, yaku flags, or wait masks change, storing 34-bit `hand_waits` and `ron_waits` packed into `u32` + upper bits of `yaku_and_hi`.

The entire `1,573,453`-game (`16,665,069`-hand) training corpus occupies `18.79 GB`.
