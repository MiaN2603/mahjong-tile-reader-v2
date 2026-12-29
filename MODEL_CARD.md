# Model Card: TileReaderNetV2 (`v2.0.0`)

**English** | [日本語](MODEL_CARD.ja.md) | [简体中文](MODEL_CARD.zh-CN.md)

## Model Overview

- Architecture: `TileReaderNetV2`
- Total parameters: `27,062,819` (`other = 0`)
  - Temporal causal backbone (`EventStreamEmbedding` + 10 `CausalTransformerBlock` layers): `17.77M`
  - 34-tile spatial decoder (`ModernSuitStem` + 2 `ModernSuitResBlock` layers + FiLM + `TileSelfAttnBlock`): `2.97M`
  - Opponent query module (16-dim per-opponent projection + 2 `TileCrossQueryBlock` layers): `4.95M`
  - Multi-head outputs (6 classification heads + 3 bilinear 34-tile heads): `1.38M`
- Maximum input sequence length: `192` (maximum observed length across all 17.0M hands is `165`)
- License: MIT

## Dataset Partition

All logs are drawn from screened four-player Tenhou Houou (hanchan, akadora enabled) matches played between 2018 and 2026. Partitioning is strictly disjoint at the `game_id` level (`overlap = 0`):

- Training split (`train_full`): `1,573,453` games / `16,665,069` hands (`18.79 GB` as `TR2V0001` shards; `7,117,716` hands or `42.7%` are from 2023–2026).
- Validation split (`val_full`): `32,358` games / `342,697` hands (`372 MB`, containing `17,270,320` supervised public action steps).

## Training Schedule

Training follows a three-stage schedule:

1. **Stage 1 — Full-Corpus Dual-View Training (2 Epochs)**:
   - Deterministic perspective rotation across epochs via `(base_seat + epoch - 1) % 4` with `self_hand_dropout = 0.10`.
   - `K = 8` supervised steps per hand using `mid_late` sampling (early turns `< 4` without riichi/melds weighted `0.25`, remaining non-active turns `1.0`, post-riichi/post-meld turns `1.5`), grouped within a `4,096`-hand local length-bucketing window with global batch shuffling.
   - `batch_size = 192`, `lr = 7.5e-4` with cosine decay to `5%`, `bf16` mixed precision, `AdamW(fused=True)` + `torch.compile`, executed on an AMD RX 7800 XT (ROCm 7.2).
   - Validation subset loss (`25,000` hands, `val_sup_steps = 0`) decreased from `3.1156` (Epoch 1) to `3.0885` (Epoch 2).

2. **Stage 2 — 2023–2026 Uniform Annealing (0.6 Epoch, `22,243` steps)**:
   - Restricted to `year >= 2023` hands (`lr = 1.2e-4` decaying to `6.0e-6`, `seed = 2029`) to align with modern Houou meld and push/fold frequencies.
   - Reverted strictly to `K = 16` with `uniform` step sampling to remove any turn-sampling bias and maintain well-calibrated probabilities (ECE).
   - Validation subset loss improved further to `3.0870`.

3. **Stage 3 — Unsubsampled Dual-View Evaluation**:
   - Evaluated on all `342,697` validation hands (`val_sup_steps = 0`) under both egocentric and public-only configurations.

## Full-Validation Metrics (`342,697` Hands)

Raw evaluation outputs are archived in [benchmarks/eval_final_ego.json](benchmarks/eval_final_ego.json) and [benchmarks/eval_final_public.json](benchmarks/eval_final_public.json).

### Overall and Meld-Stratified Breakdown

| Metric | Egocentric | Public-Only |
|---|---:|---:|
| `val_loss.total` | `3.087032` | `3.113797` |
| `head1_shanten` (`acc` / `macro_f1`) | `0.5909` / `0.5977` | `0.5897` / `0.5963` |
| `head1_shanten` per-class F1 (`sh0` / `sh1` / `sh2` / `sh3+`) | `0.6215` / `0.5756` / `0.4975` / `0.6962` | `0.6190` / `0.5745` / `0.4970` / `0.6948` |
| `head2_tenpai` non-riichi (`roc_auc` / `pr_auc` / `ece`) | `0.9429` / `0.6974` / `0.00446` | `0.9424` / `0.6952` / `0.00416` |
| `meld0` (`roc_auc` / `pr_auc` / `ece`) | `0.9014` / `0.2935` / `0.00136` | `0.9003` / `0.2892` / `0.00131` |
| `meld1` (`roc_auc` / `pr_auc` / `ece`) | `0.8596` / `0.6731` / `0.01602` | `0.8581` / `0.6699` / `0.01482` |
| `meld2` (`roc_auc` / `pr_auc` / `ece`) | `0.8373` / `0.8272` / `0.01906` | `0.8360` / `0.8257` / `0.01771` |
| `meld3+` (`roc_auc` / `pr_auc` / `ece`) | `0.9003` / `0.9677` / `0.01122` | `0.8996` / `0.9675` / `0.01138` |
| `head3_furiten` (`roc_auc` / `pr_auc` / `ece`) | `0.8248` / `0.1746` / `0.00666` | `0.8217` / `0.1691` / `0.00651` |
| `head5_hand_waits` (`roc_auc` / `pr_auc` / `ece`) | `0.8348` / `0.1890` / `0.00043` | `0.8297` / `0.1806` / `0.00055` |
| `head6_ron_waits` (`roc_auc` / `pr_auc` / `ece`) | `0.7571` / `0.1948` / `0.00080` | `0.7491` / `0.1858` / `0.00097` |
| `head6_table_danger` (`roc_auc` / `pr_auc` / `logloss` / `ece`) | `0.9325` / `0.2140` / `0.06380` / `0.00054` | `0.9308` / `0.2059` / `0.06431` / `0.00056` |
| `head7_han` (`acc` / `macro_f1`) | `0.5413` / `0.4173` | `0.5334` / `0.4028` |
| `head7_han` per-tier F1 (`1-2` / `3` / `4-5` / `6+`) | `0.6871` / `0.2990` / `0.4258` / `0.2571` | `0.6805` / `0.2882` / `0.4020` / `0.2404` |
| `head9_hand_hold` (`roc_auc` / `pr_auc` / `ece`) | `0.7597` / `0.5489` / `0.00078` | `0.7486` / `0.5264` / `0.00100` |

### `head4_shape` and `head8_yaku` (Egocentric View)

- Wait shapes (Macro-ROC `0.7141`, Macro-PR `0.3239`, Macro-Best-F1 `0.3691`):
  - `ryanmen`: ROC `0.6735`, PR `0.6348`, F1@0.5 `0.6180`, Best-F1 `0.6698`
  - `kanchan`: ROC `0.6405`, PR `0.3930`, F1@0.5 `0.0588`, Best-F1 `0.4694`
  - `penchan`: ROC `0.7058`, PR `0.1532`, F1@0.5 `0.0007`, Best-F1 `0.2155`
  - `shanpon`: ROC `0.6948`, PR `0.3540`, F1@0.5 `0.1666`, Best-F1 `0.3696`
  - `tanki`: ROC `0.6926`, PR `0.2663`, F1@0.5 `0.0593`, Best-F1 `0.3053`
  - `chiitoi`: ROC `0.9145`, PR `0.3657`, F1@0.5 `0.2338`, Best-F1 `0.3924`
  - `multi_3plus`: ROC `0.6767`, PR `0.1004`, F1@0.5 `0.0000`, Best-F1 `0.1615`
- Core yaku (Macro-ROC `0.9077`, Macro-PR `0.5842`, Macro-Best-F1 `0.5705`):
  - `riichi`: `1.0000` | `chinitsu`: `0.9884` | `honitsu`: `0.9796` | `yakuhai`: `0.9651`
  - `toitoi`: `0.9622` | `chanta_honrou`: `0.9562` | `chiitoi`: `0.9202` | `tanyao`: `0.9118`
  - `pinfu`: `0.8444` | `ipeikou_sanankou`: `0.8101` | `mangan_plus`: `0.7879` | `sanshoku_ittsu`: `0.7663`

## Practical Deal-In & Calibration Diagnostics (`8,000`-Hand Subset)

Measured on the first `8,000` hands (`1,125,156` non-riichi opponent steps; `76,982` riichi live-tile steps with >= 10 non-genbutsu live tiles):

- **Riichi live-tile risk separation**: baseline blind live-tile deal-in rate is `8.47%`; the model's bottom-5 safest live tiles deal in `2.30%`, while its top-3 warning tiles deal in `17.41%` (`7.56x` ratio). The true wait appears inside top-5 / top-10 ranked live tiles in `59.17%` / `83.19%` of cases.
- **Table-wide tenpai risk separation**: when at least one opponent holds a valid ron wait, bottom-5 vs. top-3 live-tile deal-in rates are `0.07%` vs. `21.13%`.
- **Non-riichi tenpai precision & safe-band accuracy**: when `p_tenpai >= 0.50`, `72.91%` (`n = 71,359`) are genuinely tenpai; when `p_tenpai < 0.05`, `99.15%` (`n = 806,431`) are genuinely not tenpai.
- **Shanten tolerance**: exact `0/1/2/3+` match is `58.97%` (`59.09%` on full `342,697` hands), and within-1-shanten accuracy is `96.74%`.

## Quantitative Comparison vs. `v1` Baseline

Compared against the `v1` checkpoint (`5.56M` params, 48k games × 3 epochs):

| Metric | `v1` Baseline | `v2` (Egocentric) | Notes |
|---|---:|---:|---|
| `table_danger` ROC-AUC | `0.9088` | `0.9325` | `+0.0237` |
| `table_danger` LogLoss / ECE | `0.07553` / `0.00109` | `0.06380` / `0.00054` | `-15.5%` LogLoss, `0.50x` ECE |
| `tenpai` ROC-AUC (`meld3+` AUC) | `0.9393` (`0.8540`) | `0.9429` (`0.9003`) | `+0.0463` on 3+ melds |
| `shape` Macro-F1@0.5 (`chiitoi` F1@0.5) | `0.1317` (`0.1476`) | `0.1625` (`0.2338`) | `+0.0862` on `chiitoi` |
| `han` Macro-F1 (`3han` / `4-5han`) | `0.4003` (`0.1860` / `0.3372`) | `0.4173` (`0.2990` / `0.4258`) | Higher accuracy under exact labels |

## Limitations

- Trained solely under four-player Tenhou Houou hanchan rules with akadora; three-player mahjong (sanma) and no-aka variants are out of distribution.
- For early closed hands with minimal discard cues, mahjong's partial observability limits wait-shape identifiability, so outputs reflect calibrated posterior probabilities rather than deterministic predictions.
- `TileReaderV2Predictor.from_checkpoint` promotes loaded `fp16` parameters to `float32` on CPU (or optional `bf16` autocast on CUDA) to guarantee numerical stability across hardware.
