# mahjong-tile-reader-v2

**English** | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

`TileReaderNetV2` is a hand-level causal Transformer (`27.06M` parameters) for opponent hand reading and discard risk estimation in four-player Riichi Mahjong. Given the full public event sequence of a hand (optionally conditioned on the observer's own hand), the model predicts nine joint targets across all three opponents in a single forward pass: shanten distribution, tenpai probability, furiten probability, wait-shape classification, theoretical waits, yaku-verified ron waits, expected han tier, yaku multi-labels, and tile-holding probabilities.

The model is trained on `1,573,453` screened games (`16,665,069` hands) from Tenhou Houou tables (2018–2026) and evaluated without subsampling on `32,358` held-out games (`342,697` hands / `17,270,320` public decision boundaries).

## Background and Motivations over v1

Building on our earlier `5.56M`-parameter `v1` baseline, `TileReaderNetV2` resolves five structural and modeling issues observed during empirical analysis:

1. **Event-level genbutsu tracking**: Comparing discard rivers heuristically (`kawa_rec`) misclassified live tiles discarded just before a riichi declaration as safe (genbutsu). We unify dataset extraction and inference through `ExactReadingStateMachine`, updating `own_disc`, `riichi_gen`, and `temp_gen` (including kakan) strictly per event.
2. **Separation of public-dead vs. hand-held tiles**: Zeroing out risk whenever `tiles_seen >= 4` (including the observer's private hand) falsely assigned zero deal-in probability to the fourth copy held by the observer. Only tiles with `pub_seen >= 4` are masked for ron risk; private fourth copies remain valid waits.
3. **Un-truncated hand context (`L <= 192`)**: Extending the context limit from `L = 64` to `L = 192` covers `100%` of hands in the corpus (maximum observed sequence length is `165`), while incorporating aka-dora flags, called meld `consumed` tiles, and meld sources.
4. **Global hand shuffling and length bucketing**: Reading shards sequentially induced short-horizon correlation across consecutive turns within the same hand. Training samples are shuffled globally across all `16.66M` hands with local length bucketing and perspective rotation across epochs.
5. **Exact decomposition for han and yaku ground truth**: Heuristic point estimation systematically undercounted pinfu, sanshoku, ittsu, shanpon yakuhai, tanki toitoi, and wait dora. The Rust corpus builder performs exact hand decomposition at every state transition to verify legal yaku and han tiers.

By applying `10%` self-hand modality dropout during training, a single checkpoint supports both egocentric play and public-only spectator analysis.

## Evaluation Results

Full-corpus evaluation on `342,697` unseen hands (`17,270,320` public steps, `val_sup_steps = 0`):

| Metric | Egocentric View | Public-Only View |
|---|---:|---:|
| `val_loss.total` | `3.0870` | `3.1138` |
| `table_danger` ROC-AUC / PR-AUC / ECE | `0.9325` / `0.2140` / `0.00054` | `0.9308` / `0.2059` / `0.00056` |
| `tenpai` ROC-AUC / PR-AUC / ECE | `0.9429` / `0.6974` / `0.00446` | `0.9424` / `0.6952` / `0.00416` |
| `tenpai` by melds (`0` / `1` / `2` / `3+` AUC) | `0.9014` / `0.8596` / `0.8373` / `0.9003` | `0.9003` / `0.8581` / `0.8360` / `0.8996` |
| `ron_waits` ROC-AUC / PR-AUC / ECE | `0.7571` / `0.1948` / `0.00080` | `0.7491` / `0.1858` / `0.00097` |
| `hand_waits` ROC-AUC / PR-AUC / ECE | `0.8348` / `0.1890` / `0.00043` | `0.8297` / `0.1806` / `0.00055` |
| `shanten` Acc / Macro-F1 | `59.09%` / `0.5977` | `58.97%` / `0.5963` |
| `furiten` ROC-AUC | `0.8248` | `0.8217` |
| `shape` Macro-AUC / Macro-F1@0.5 / Best-F1 | `0.7141` / `0.1625` / `0.3691` | `0.7089` / `0.1563` / `0.3646` |
| `han` Acc / Macro-F1 | `54.13%` / `0.4173` | `53.34%` / `0.4028` |
| `yaku` Macro-AUC | `0.9077` | `0.9034` |
| `hand_hold` ROC-AUC / PR-AUC / ECE | `0.7597` / `0.5489` / `0.00078` | `0.7486` / `0.5264` / `0.00100` |

Comparison with the `v1` baseline (`5.56M`, 48k games × 3 epochs):

| Metric | `v1` Baseline | `v2` (Egocentric) | Delta / Notes |
|---|---:|---:|---|
| `table_danger` ROC-AUC | `0.9088` | `0.9325` | `+0.0237` |
| `table_danger` LogLoss / ECE | `0.07553` / `0.00109` | `0.06380` / `0.00054` | `-15.5%` LogLoss, `0.50x` ECE |
| `tenpai` ROC-AUC (`meld3+` AUC) | `0.9393` (`0.8540`) | `0.9429` (`0.9003`) | `+0.0463` on 3+ melds |
| `shape` Macro-F1@0.5 (`chiitoi` F1@0.5) | `0.1317` (`0.1476`) | `0.1625` (`0.2338`) | `+0.0862` on `chiitoi` |
| `han` Macro-F1 (`3han` / `4-5han`) | `0.4003` (`0.1860` / `0.3372`) | `0.4173` (`0.2990` / `0.4258`) | Higher accuracy under exact labels |

On a single CPU thread/process, full-hanchan evaluation (10 hands, 650 supervised steps) completes in `0.87s`.

## Pretrained Weights

Inference-only checkpoints (optimizer states stripped) are hosted on [GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0):

| Artifact | Precision | Size | SHA-256 | Notes |
|---|---|---:|---|---|
| `tilereader_v2_anneal_fp32.pt` | FP32 | `103.29 MB` | `1518e7219cf4067d0d11df5d2d0b57c88bd37f42e85a30606d30a693ddc7276f` | Recommended final model (after 2023–2026 uniform annealing), `0.0` diff vs. training ckpt |
| `tilereader_v2_anneal_fp16.pt` | FP16 | `51.67 MB` | `07ad2b0157bfc7f0cdc3529f9204bb04042675a4e596c4e755b38a89a77e39d3` | Half-size final model, max probability diff `2.82e-4` |
| `tilereader_v2_stage1_fp16.pt` | FP16 | `51.67 MB` | `ee753901567508a268fc516c51046814f86b628ddf475ecc0ef14588707fac4f` | Stage 1 model trained on full 2018–2026 period without modern annealing |

## Installation and Usage

```bash
pip install -r requirements.txt
# or install in editable mode
pip install -e .
```

Download a checkpoint from `v2.0.0` into `release_assets/` and run the MJAI CLI example:

```bash
python -u examples/infer_mjai.py \
  --ckpt release_assets/tilereader_v2_anneal_fp16.pt \
  --mjai examples/sample_hand.jsonl \
  --view-seat 0
```

Add `--public-only` to run without observer private tiles:

```bash
python -u examples/infer_mjai.py \
  --ckpt release_assets/tilereader_v2_anneal_fp16.pt \
  --mjai examples/sample_hand.jsonl \
  --view-seat 0 \
  --public-only
```

Python API:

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

## Corpus Construction and Reproducing Training

Compile and test the Rust corpus builder (`rust_builder`):

```bash
cargo build --release --manifest-path rust_builder/Cargo.toml
cargo test --manifest-path rust_builder/Cargo.toml
```

Convert MJAI logs listed in `manifest.tsv` (`game_id<TAB>path`) into `TR2V0001` binary shards:

```bash
./rust_builder/target/release/tr2_builder \
  --manifest /path/to/train_manifest.tsv \
  --out-dir ./data/train_full \
  --num-shards 256 \
  --workers 10
```

Run the three-stage training and evaluation pipeline (`Stage 1` main training, `Stage 2` 2023–2026 uniform annealing, `Stage 3` dual-view evaluation):

```bash
DATA_DIR=./data OUT_DIR=./outputs bash scripts/run_plan_b.sh
```

Note that `TR2HandDataset` reads shards via `os.pread` rather than `mmap` to avoid page-cache memory pressure and `SIGBUS` failures across multi-worker DataLoaders under WSL2.

## Tests and Documentation

Run standalone unit tests (no external corpus required):

```bash
python -u tests/test_tilereader_v2.py
```

Detailed references:
- Architecture & state-machine specification: [English](ARCHITECTURE.md) | [日本語](ARCHITECTURE.ja.md) | [简体中文](ARCHITECTURE.zh-CN.md)
- Model Card & full metrics breakdown: [English](MODEL_CARD.md) | [日本語](MODEL_CARD.ja.md) | [简体中文](MODEL_CARD.zh-CN.md)
- Release & upload notes: [RELEASE_GUIDE.md](RELEASE_GUIDE.md)

## Citation

```bibtex
@misc{mian2026tilereaderv2,
  author       = {MiaN2603},
  title        = {TileReaderNetV2: Hand-Level Causal Modeling for Opponent Hand Reading in Riichi Mahjong},
  year         = {2026},
  howpublished = {\url{https://github.com/MiaN2603/mahjong-tile-reader-v2}}
}
```

## License

MIT License. See [LICENSE](LICENSE).
