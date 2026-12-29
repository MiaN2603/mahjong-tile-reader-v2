# 技术架构与实现说明

[English](ARCHITECTURE.md) | [日本語](ARCHITECTURE.ja.md) | **简体中文**

本文档介绍 `TileReaderNetV2` 的网络结构、训练推理单源状态机、多任务掩码损失以及配套二进制数据格式 `TR2V0001` 的实现细节。

## 1. 数据流与张量形状

```text
MJAI stream / TR2V0001
        |
        v
ExactReadingStateMachine (单源，不读对手 tsumo)
   +---> seq_tokens   (B, L<=192, 12)   -> EventStreamEmb -> 10x CausalTransformer (RoPE+SwiGLU) -> h_seq
   +---> raw_board    (N_sup, 19, 34)   -> ExactTileBoardBuilder (GPU, 40ch) -> ModernSuitResNet   -> sp
   +---> step_global  (N_sup, 24)       --+-> FiLM(h_steps + global_proj) -> TileSelfAttnBlock     -> tile_tok (N_sup, 34, 384)
                                          +-> 16d per-opp feat -> opp_queries + TileCrossQuery x2  -> opp_h    (N_sup, 3, 384)
                                                                                                        |
                                                                                                        v
                                                                                    9 Heads + 贝叶斯 table_risk
```

其中 `B` 为 batch 内小局数，`N_sup` 为本批实际用于训练监督或评测的决策边界总数。在进入空间与 Query 解码器前将有效步打包展平为 `(N_sup, ...)`，可使序列 padding 不占用解码算力。

## 2. 单源状态机 (`ExactReadingStateMachine`)

训练特征提取与线上 MJAI 解析若由两套代码各自维护，极易产生隐蔽口径偏移（如吃碰 `consumed` 排序、赤 5 标记以及摸牌/鸣牌清空同巡振听现物 `temp_gen` 的时机）。为此 `tilereader/data.py` 中的 `ExactReadingStateMachine` 被离线数据集 `TR2HandDataset` 与线上推理器 `TileReaderV2Predictor` 共同调用；线上 `mjai_events_to_sample` 直接把 MJAI 事件列表转换为与 `parse_hand_bytes()` 相同格式的字典并传入 `build_hand_sample(..., include_targets=False)`。

状态机内置以下零泄露与规则约束：
- 他家私有摸牌 `EV_TSUMO`（`actor != view_seat`）在序列化与状态机步骤之前即被剔除。
- 当 `hide_self_hand=True`（或起手含 `"?"`）时，跳过己方起手牌与摸牌，`own_hand` 与 `self_hand_present` 全为 0。
- `exact_genbutsu = own_disc | riichi_gen | temp_gen`，仅按打牌和加杠事件逐帧更新。
- 绝张判定拆分为 `pub_dead_4`（`pub_seen >= 4`，用于屏蔽不可能荣和的牌，但绝不把自家手中第 4 张置零）和 `tot_dead_4`（`pub_seen + own_hand >= 4`，仅用于 `hand_hold` 手牌持有掩码）。

## 3. 网络组件细节

### 3.1 时序因果主干（17.77M）

- `EventStreamEmbedding`：将事件类型、相对行动座次、34 牌编码、赤 5、摸切/手切、立直宣言牌、`consumed_1/2`、消费赤 5 位、相对来源家、巡目分桶的嵌入求和，叠加 `tiles_left / 70.0` 线性投影后经 `RMSNorm` 归一化。
- 10 层 `CausalTransformerBlock`：`d_model=384, nhead=6, ffn_dim=1024`，Pre-RMSNorm + RoPE + SwiGLU + `F.scaled_dot_product_attention(..., is_causal=True)`，从结构上限制第 `t` 步仅可注意 `0..=t`。

### 3.2 无拷贝花色隔离空间块（2.97M）

34 种牌按万（0..8）、筒（9..17）、索（18..26）、字牌（27..33）连续编号。常规 `Conv1d(k=3)` 会在 `9m<->1p`、`9p<->1s`、`9s<->东` 处产生跨花色串扰；此外 ROCm 7.2 下的 MIOpen 对短序列 `Conv1d + GroupNorm` 存在明显算子性能退化。

`ModernSuitLinear3` 以纯 GEMM 实现与花色隔离 `Conv1d(k=3, p=1) + Honor Linear(k=1)` 数学完全等价的计算：
1. 将数牌 `(N, 27, C)` 视为 `(N, 3, 9, C)`，字牌 `(N, 7, C)` 独立通过 `honor_lin`。
2. 不使用 `torch.cat([left, suits, right], dim=-1)` 拷贝拼装，而是把 `suit_lin.weight` 沿输入通道切分为 `(w_l, w_m, w_r)` 三块：对 `0..8` 计算 `F.linear(suits, w_m)`，并对左右邻居切片原位累加至 `1..8` 与 `0..7`。

权重命名与 shape 保持不变（支持既有断点 `strict=True` 加载），`fp64` 下前向/反向最大误差 `< 1e-12`，CPU 单核跑完整半庄（650 步）耗时降至 `0.87s`。

### 3.3 对手 Query 与贝叶斯融合（4.95M + 1.38M）

经 `h_steps + global_proj(step_global)` 的 FiLM 调制和 1 层 `TileSelfAttnBlock` 后，3 个对手 Query（下家、对家、上家）除加注 `opp_ctx_proj(ctx)` 外，还直接输入 16 维个体特征向量（`riichi`, `nmeld/4`, `nmeld_oh(4)`, `score_rel`, `is_oya`, `wind_oh(4)`, `vis_fuuro_dora/4`, `n_disc/18`, `n_tedashi/18`, `tedashi_ratio`），再经 2 层 `TileCrossQueryBlock`。

桌面联合放铳危险度按独立概率补集融合：

$$p_{\text{opp\_risk}}(r, t) = p_{\text{tenpai}}(r) \cdot \bigl(1 - p_{\text{furiten}}(r)\bigr) \cdot p_{\text{ron\_wait}}(r, t) \cdot \mathbb{I}[\text{valid\_ron}(r, t)]$$

$$p_{\text{table\_risk}}(t) = 1 - \prod_{r=0}^{2} \bigl(1 - p_{\text{opp\_risk}}(r, t)\bigr)$$

已立直者在 `probs_from_out` 中硬置 `p_tenpai = 1.0` 与 `p_shanten[..., 0] = 1.0`。

## 4. 条件掩码多任务损失

`compute_v2_loss` 在 `float32` 下按各任务条件分母规范化计算：

| 损失项 | 权重 | 有效掩码条件 |
|---|---:|---|
| `shanten` (4-CE) | `0.8` | 非立直对手 (`~opp_riichi`) |
| `tenpai` (BCE) | `1.0` | 非立直对手 (`~opp_riichi`) |
| `furiten` (BCE) | `0.4` | 真值听牌对手 |
| `shape` (7-BCE) | `0.6` | 真值听牌对手 |
| `hand_waits` (34-BCE) | `1.2` | 真值听牌对手 |
| `ron_waits` (34-BCE) | `2.5` | 听牌且非振听，且仅计 `(~exact_gen) & (~pub_dead_4)` 生牌 |
| `han` (4-CE) | `0.6` | 听牌且真值存在有效有役可荣牌 |
| `yaku` (12-BCE) | `0.6` | 听牌且真值存在有效有役可荣牌 |
| `hand_hold` (34-BCE) | `1.0` | 全时刻且仅计 `~tot_dead_4` |

## 5. `TR2V0001` 二进制格式

`rust_builder` 并行重演 MJAI 日志并将每一局写入连续三段结构（配合 `.idx` 的小端 `uint64` 偏移实现 `os.pread` O(1) 随机读取）：

1. `HandHeader`（固定 92 字节）：`game_hash (u64)`, `year (u16)`, `kyoku_idx`, `bakaze`, `kyoku_num`, `honba`, `kyotaku`, `oya`, `init_dora_ind`, `init_dora_aka`, `n_events (u16)`, `n_snaps (u16)`, `hdr_flags (u16)`, `scores[4] (i32)`, `init_tehais[4][13] (u8)`。
2. `EventRec[]`（每条 8 字节）：`ev_type, actor, tile_37, flags, consumed_1, consumed_2, turn, tiles_left`。
3. `TruthSnap[]`（每条 16 字节）：仅在向听、听牌型、役种或待牌发生变化时写入差分快照，`hand_waits` 与 `ron_waits` 压缩打包进 `u32` 与 `yaku_and_hi` 高位。

全量 `1,573,453` 局（`16,665,069` 手）训练数据共占 `18.79 GB`。
