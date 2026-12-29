# TileReaderNetV2

**English** | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

Opponent hand-reading and deal-in risk model for four-player Riichi Mahjong (`27.06M` parameters, trained on `1,573,453` screened Tenhou Houou games from 2018–2026). Conditioned solely on public table events (and optionally the observer's own hand), it predicts shanten, tenpai, furiten, waits, yaku, han tier, and 34-tile deal-in probabilities across all three opponents in a single forward pass.

## Performance

Measured on `342,697` unseen Houou hands (`17,270,320` steps) and an `8,000`-hand live-tile subset:

| Capability | Measured Result |
|---|---|
| Deal-in probability calibration | **`99.94%`** (`0.054%` avg error across 587M predictions) |
| Table-wide danger separation | **`93.3%`** (`93.1%` in public-only spectator mode) |
| Riichi live-tile safety | Safest 5 live tiles **`2.3%`** vs. top-3 danger **`17.4%`** (`7.6x`) |
| Riichi true-wait recall | Actual wait in top-5 danger **`59.2%`**, top-10 **`83.2%`** |
| Non-riichi tenpai discrimination | **`94.3%`** (`99.2%` true-negative rate in the `< 5%` band) |
| Shanten estimation | **`96.7%`** within 1 shanten (**`59.1%`** exact match) |
| Yaku recognition | Chinitsu **`98.8%`** · Honitsu **`98.0%`** · Yakuhai **`96.5%`** · Toitoi **`96.2%`** · Chiitoi **`92.0%`** |
| Inference speed | **`0.87s`** per full hanchan (~650 steps) on CPU |

Full ML metrics (`ROC-AUC`, `PR-AUC`, `LogLoss`, `ECE`) and `v1` baseline comparisons are in [MODEL_CARD.md](MODEL_CARD.md).

## Sample Output

Running [examples/infer_mjai.py](examples/infer_mjai.py) on [examples/sample_hand.jsonl](examples/sample_hand.jsonl) (East 1, turn 4: Shimocha riichi on `7s`, Toimen ponned `3p` and discarded `8p`, Kamicha discarded terminals/honors):

```text
[Shimocha (+1) | seat 1 [RIICHI]]  tenpai=1.000  top_danger: 5s:13.51%, 6m:13.24%, 4m:10.92%  genbutsu: 3p,7p,8p,7s,9s,S
[Toimen   (+2) | seat 2]           tenpai=0.193  shanten=1 (0.56)  top_yaku: tanyao=0.94
[Kamicha  (+3) | seat 3]           tenpai=0.001  shanten=3+ (0.76)

[Table Danger]  Top-5 danger: 5s:15.55%, 6m:15.21%, 4m:12.56%, 5m:11.97%, 8s:10.36%
                Safest:       8p:0.00%, 9s:0.00%, S:0.03%, 3p:0.23%, E:0.49%
```

## Weights & Usage

Download checkpoints from [GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0) into `release_assets/`:

| File | Size | Recommendation |
|---|---:|---|
| `tilereader_v2_anneal_fp16.pt` | `51.7 MB` | Default for inference (matches FP32 within `0.0003`) |
| `tilereader_v2_anneal_fp32.pt` | `103.3 MB` | Full-precision final checkpoint (2023–2026 calibrated) |
| `tilereader_v2_stage1_fp16.pt` | `51.7 MB` | Pre-annealing Stage 1 checkpoint (uniform 2018–2026) |

```bash
pip install -r requirements.txt
python -u examples/infer_mjai.py --ckpt release_assets/tilereader_v2_anneal_fp16.pt --view-seat 0
# add --public-only for spectator mode
```

```python
import json
from tilereader import TILE34_NAMES, TileReaderV2Predictor

pred = TileReaderV2Predictor.from_checkpoint("release_assets/tilereader_v2_anneal_fp16.pt")
events = [json.loads(line) for line in open("examples/sample_hand.jsonl", encoding="utf-8") if line.strip()]
last = pred.predict_mjai_hand(events, view_seat=0)[-1]
top5 = sorted(zip(TILE34_NAMES, last["table_risk"]), key=lambda x: -x[1])[:5]
```

## Documentation

- Metrics, training recipe & `v1` comparison: [MODEL_CARD.md](MODEL_CARD.md) ([日本語](MODEL_CARD.ja.md) / [简体中文](MODEL_CARD.zh-CN.md))
- Architecture, single-source state machine & binary format: [ARCHITECTURE.md](ARCHITECTURE.md) ([日本語](ARCHITECTURE.ja.md) / [简体中文](ARCHITECTURE.zh-CN.md))
- Checksums & release notes: [RELEASE_GUIDE.md](RELEASE_GUIDE.md)
- Tests: `python -u tests/test_tilereader_v2.py` and `cargo test --manifest-path rust_builder/Cargo.toml`

## Citation & License

```bibtex
@misc{mian2026tilereaderv2,
  author       = {MiaN2603},
  title        = {TileReaderNetV2: Hand-Level Causal Modeling for Opponent Hand Reading in Riichi Mahjong},
  year         = {2026},
  howpublished = {\url{https://github.com/MiaN2603/mahjong-tile-reader-v2}}
}
```

MIT License ([LICENSE](LICENSE)).
