# TileReaderNetV2

**English** | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

`TileReaderNetV2` is a hand-level causal Transformer (27.06M parameters) for opponent hand reading and discard risk estimation in four-player Riichi Mahjong. Trained on 1,573,453 screened games from Tenhou Houou tables (2018–2026), it maps public table events—and optionally the observer's own hand—to shanten, tenpai, furiten, waits, yaku, han tier, and 34-tile deal-in probabilities across all three opponents in a single forward pass.

## Evaluation Summary

Evaluated on 342,697 held-out Houou hands (17,270,320 public decision steps) and an 8,000-hand live-tile subset:

| Task | Result |
|---|---|
| Deal-in probability accuracy | **99.94%** (0.054% mean calibration error over 587M predictions) |
| Discard risk accuracy | **93.3%** (**93.1%** in public-only spectator mode) |
| Riichi live-tile safety | Safest 5 live tiles **2.3%** vs. top 3 danger **17.4%** (7.6×) |
| Riichi wait reading accuracy | True wait in top 5 danger **59.2%**, top 10 **83.2%** |
| Non-riichi tenpai reading | **94.3%** (99.2% non-tenpai when predicted < 5%) |
| Shanten reading accuracy | **96.7%** within 1 shanten (**59.1%** exact) |
| Yaku recognition accuracy | Chinitsu **98.8%** · Honitsu **98.0%** · Yakuhai **96.5%** · Toitoi **96.2%** · Chiitoi **92.0%** |
| Inference latency | **0.87 s** per hanchan (~650 steps) on CPU |

Full statistical metrics (`ROC-AUC`, `PR-AUC`, `LogLoss`, `ECE`), ablations, and `v1` baseline comparisons are reported in [MODEL_CARD.md](MODEL_CARD.md).

## Example Output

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

## Checkpoints & Usage

Pretrained checkpoints (optimizer states removed) are hosted under [GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0):

| Checkpoint | Size | Notes |
|---|---:|---|
| `tilereader_v2_anneal_fp16.pt` | 51.7 MB | Default inference checkpoint (max probability diff < 0.0003 vs. FP32) |
| `tilereader_v2_anneal_fp32.pt` | 103.3 MB | Full-precision final checkpoint (calibrated on 2023–2026 Houou games) |
| `tilereader_v2_stage1_fp16.pt` | 51.7 MB | Stage 1 checkpoint trained uniformly over 2018–2026 |

```bash
pip install -e .
python -u examples/infer_mjai.py --ckpt release_assets/tilereader_v2_anneal_fp16.pt --view-seat 0
# pass --public-only to mask the observer's private hand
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

## Documentation

- Evaluation metrics, training setup & `v1` comparison: [MODEL_CARD.md](MODEL_CARD.md) ([日本語](MODEL_CARD.ja.md) / [简体中文](MODEL_CARD.zh-CN.md))
- Network architecture, state machine & `TR2V0001` format: [ARCHITECTURE.md](ARCHITECTURE.md) ([日本語](ARCHITECTURE.ja.md) / [简体中文](ARCHITECTURE.zh-CN.md))
- Release verification & checksums: [RELEASE_GUIDE.md](RELEASE_GUIDE.md)
- Unit tests: `python -u tests/test_tilereader_v2.py` and `cargo test --manifest-path rust_builder/Cargo.toml`
- Training reproduction script: [scripts/run_plan_b.sh](scripts/run_plan_b.sh)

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
