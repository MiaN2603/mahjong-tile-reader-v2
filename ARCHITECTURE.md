# 技术架构与实现笔记

这里记录 `TileReaderNetV2` 的网络结构、状态机约束、几处针对 ROCm/CPU 的工程取舍，以及配套的二进制数据格式 `TR2V0001`。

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
                                                                                    9 Heads + table_risk 贝叶斯合成
```

注：`B` 为 batch 内手牌数，`N_sup` 为这一批中实际被抽样监督或需要评测的决策步总数。把监督步压平打包成 `(N_sup, ...)` 再送进空间/Query 解码器，可以保证 padding token 不占解码计算。

## 2. 为什么坚持训练与推理共用 `ExactReadingStateMachine`

以前 v1 离线建特征和在线读 MJAI 各自维护一套状态转移，时间一长容易出现隐蔽口径漂移：
- 吃碰杠的 `consumed` 牌以及赤 5 标记不一致
- 立直宣言那一打之后，同巡各家弃牌的现物归属和 `temp_gen` 清空时机不一致（尤其是加杠的抢杠现物）

v2 的做法是：离线 Python DataLoader 和线上 `TileReaderV2Predictor` 都只调 `tilereader/data.py` 里的 `ExactReadingStateMachine` 和 `build_hand_sample`。线上把 MJAI 字典流转成和 `parse_hand_bytes()` 同结构的字典直接喂给 `build_hand_sample(..., include_targets=False)`。

规则硬约束如下：
- 绝不将 `actor != view_seat` 的 `tsumo` 写入 `seq_tokens` 或状态机。
- 当 `hide_self_hand=True`（或起手牌带 `?`）时，同样跳过 `view_seat` 自己的配牌与摸牌，`own_hand` 和 `self_hand_present` 保持全 0。
- `exact_genbutsu = own_disc | riichi_gen | temp_gen`，仅按事件即时更新，不再按河牌长度反推。
- 死牌判断拆成两个平面：`pub_seen_cnt >= 4` 生成 `pub_dead_4`（只靠公开可见张数拦截点炮，绝不因自家手里攥着第 4 张就置零），`pub_seen_cnt + own_hand_cnt >= 4` 生成 `tot_dead_4`（仅用于屏蔽 `hand_hold` 预测对手持牌）。

## 3. 各模块细节

### 3.1 时序主干（17.77M）

- `EventStreamEmbedding`：把事件类型、相对行动座次、34 牌编码、赤 5、手摸切、立直宣言牌、`consumed_1/2`、消费赤 5 位、副露目标、巡目做 embedding 求和，加上 `tiles_left / 70.0` 线性投影，过一次 `RMSNorm`。
- 10 层 `CausalTransformerBlock`：`d_model=384, nhead=6, ffn_dim=1024`，Pre-RMSNorm + RoPE + SwiGLU + `F.scaled_dot_product_attention(..., is_causal=True)`。因果掩码在底层强制 `t` 只看 `0..=t`。

### 3.2 `ModernSuitLinear3` 无拷贝花色隔离空间块（2.97M）

麻将牌按万（0..8）、筒（9..17）、索（18..26）、字牌（27..33）排列。直接对 34 维做普通 1D 卷积会让 `9m` 和 `1p`、`9p` 和 `1s`、`9s` 和 `东` 互相串牌理。另外在早期测试中，ROCm 7.2 / MIOpen 对 `(N, C, 34)` 小长度 `Conv1d + GroupNorm` 退化很严重。

为此，模型把空间特征提取改成了数学上与 `SuitSplit Conv1d(k=3, p=1) + Honor Linear(k=1)` 完全等价的 `ModernSuitLinear3`：
1. 将数牌 reshape 为 `(N, 3, 9, C)`，字牌 `(N, 7, C)` 走独立的 `honor_lin`。
2. 最初版用 `torch.cat([left, suits, right], dim=-1)` 拼接再过 `Linear(3*C, out_c)`；后来改成直接把 `suit_lin.weight` 沿输入通道切分为 `w_l, w_m, w_r` 三块：
   - 对全部 `0..8` 算 `F.linear(suits, w_m)`
   - 对右移槽 `1..8` 原位累加 `F.linear(suits[:, :, :-1, :], w_l)`
   - 对左移槽 `0..7` 原位累加 `F.linear(suits[:, :, 1:, :], w_r)`

这样可以省掉大块连续张量的 `cat` 内存拷贝，权重键名和 shape 完全不变（旧 checkpoint 可直接 `strict=True` 加载），`fp64` 下前/反向误差 `< 1e-12`，纯 CPU 跑一整半庄的时间也从 ~1.9s 降到 `0.87s`。

### 3.3 个体特征直通与交互（4.95M + 1.38M）

经过 FiLM 调制和 1 层 `TileSelfAttnBlock` 后，3 个对手 Query（下家、对家、上家）除了叠加全桌上下文 `opp_ctx_proj(ctx)`，还直接拼入 16 维Per-Opponent显式特征（`riichi`, `nmeld/4`, `nmeld_oh(4)`, `score_rel`, `is_oya`, `wind_oh(4)`, `vis_fuuro_dora/4`, `n_disc/18`, `n_tedashi/18`, `tedashi_ratio`），再过 2 层 `TileCrossQueryBlock`（Cross-Attention 读取 34 牌 + Self-Attention 处理三家互斥）。

贝叶斯桌面危险度合成公式：

$$p_{\text{opp\_risk}}(r, t) = p_{\text{tenpai}}(r) \cdot \bigl(1 - p_{\text{furiten}}(r)\bigr) \cdot p_{\text{ron\_wait}}(r, t) \cdot \mathbb{I}[\text{valid\_ron}(r, t)]$$

$$p_{\text{table\_risk}}(t) = 1 - \prod_{r=0}^{2} \bigl(1 - p_{\text{opp\_risk}}(r, t)\bigr)$$

注：已立直家在 `probs_from_out` 中会将 `p_tenpai` 硬置为 `1.0`、`p_shanten[..., 0]` 置为 `1.0`。

## 4. 损失函数掩码

`compute_v2_loss` 在 `float32` 下分别按各自有效分母计算损失，避免无意义零标签拉偏：

| 损失项 | 权重 | 掩码范围 |
|---|---:|---|
| `shanten` (4-CE) | `0.8` | 非立直对手 (`~opp_riichi`) |
| `tenpai` (BCE) | `1.0` | 非立直对手 (`~opp_riichi`) |
| `furiten` (BCE) | `0.4` | 真值听牌对手 |
| `shape` (7-BCE) | `0.6` | 真值听牌对手 |
| `hand_waits` (34-BCE) | `1.2` | 真值听牌对手 |
| `ron_waits` (34-BCE) | `2.5` | 听牌且非振听，且仅计 `(~exact_gen) & (~pub_dead_4)` 的牌 |
| `han` (4-CE) | `0.6` | 听牌且真值存在有效有役可荣牌 |
| `yaku` (12-BCE) | `0.6` | 听牌且真值存在有效有役可荣牌 |
| `hand_hold` (34-BCE) | `1.0` | 全部决策步，仅计 `~tot_dead_4` |

## 5. `TR2V0001` 二进制存储格式

为了避免直接训练文本日志带来的 CPU 解析瓶颈，也摆脱 v1 每个采样行复制一遍状态矩阵导致的体积膨胀，`rust_builder` 把每小局存为紧邻的三段二进制（配合 `.idx` 的小端 `uint64` 偏移数组实现按手牌 `os.pread` O(1) 随机读）：

1. `HandHeader`（固定 92 字节）：包含 `game_hash (u64)`, `year (u16)`, `kyoku_idx`, `bakaze`, `kyoku_num`, `honba`, `kyotaku`, `oya`, `init_dora_ind`, `init_dora_aka`, `n_events (u16)`, `n_snaps (u16)`, `hdr_flags (u16)`, `scores[4] (i32)`, `init_tehais[4][13] (u8)`。
2. `EventRec[]`（每条 8 字节）：`ev_type, actor, tile_37, flags, consumed_1, consumed_2, turn, tiles_left`。
3. `TruthSnap[]`（每条 16 字节）：仅在任意一家向听、听牌型、役种、待牌发生变化时发射差分快照，按 bitmask 紧凑存储 `hand_waits` 与 `ron_waits`（34 位跨入 `u32` 与 `yaku_and_hi` 高位）。

这套格式让全量 `1,573,453` 局（`16,665,069` 手）的磁盘总占用压在 `18.79 GB`。
