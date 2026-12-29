# mahjong-tile-reader-v2

**English** | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

`TileReaderNetV2` is an opponent hand-reading model for four-player Riichi Mahjong. Without ever looking at opponents' hidden hands, it reads the discard rivers, melds, riichi calls, dora indicators, and optionally your own hand to estimate what all three opponents are holding and which tiles are dangerous right now.

It is trained on `1,573,453` screened high-rank games (`16,665,069` hands) from Tenhou Houou tables (2018–2026) and tested on `342,697` unseen hands.

## How Accurate Is It?

Rather than listing only machine-learning metrics, here is what the numbers mean at a real mahjong table:

| Question at the table | Measured performance on unseen Houou hands |
|---|---|
| **When an opponent declares riichi, can it tell dangerous live tiles from safe ones?** | On non-genbutsu live tiles (`76,982` steps), discarding blindly deals in **`8.47%`** of the time. The 5 safest live tiles chosen by the model deal in only **`2.30%`**, whereas its top-3 warning tiles deal in **`17.41%`** (**`7.56x`** risk separation). In **`59.2%`** of hands the opponent's actual wait is already inside the model's top-5 danger tiles (**`83.2%`** in top-10). |
| **When someone is tenpai, how reliable are its safest choices?** | Across live tiles when an opponent holds a legal ron wait, the bottom-5 tiles ranked by the model deal in **`0.07%`** vs. **`21.13%`** for the top-3 danger tiles. |
| **Are its predicted deal-in percentages trustworthy?** | Yes. Across `587M` tile evaluations on `342,697` hands, the average gap between predicted deal-in probability and true empirical deal-in frequency is under **`0.06%`** (`ECE = 0.00054`). |
| **Can it spot silent (dama) or open-hand tenpai before riichi?** | If you randomly pair a tenpai non-riichi player with a non-tenpai player, the model scores the tenpai player higher **`94.3%`** of the time. When it flags `< 5%` tenpai chance, the player is genuinely not tenpai **`99.2%`** of the time; when it warns `>= 50%`, **`72.9%`** are already tenpai. Even against 3+ open melds, tenpai ranking stays above **`90.0%`**. |
| **How well does it estimate opponents' shanten?** | Exact shanten match (`0 / 1 / 2 / 3+`) is **`59.1%`**, and **`96.7%`** of estimates fall within 1 shanten of the truth (`1,125,156` opponent snapshots). |
| **Can it read likely yaku from discards and melds?** | Discrimination reaches **`98.8%`** for chinitsu, **`98.0%`** for honitsu, **`96.5%`** for yakuhai, **`96.2%`** for toitoi, **`95.6%`** for chanta/honrou, **`92.0%`** for chiitoi, and **`91.2%`** for tanyao. |
| **Does it work when spectating without seeing anyone's hand?** | Yes. Trained with `10%` self-hand dropout, a single model works both in-game (using your own 13 tiles for 4-card counting) and in pure public spectator mode (almost identical tenpai ranking at **`94.2%`** and table risk ranking at **`93.1%`** vs. **`93.3%`** with self hand). |
| **How fast is it?** | Evaluating an entire hanchan (10 hands, ~650 steps) takes **`0.87s`** on a plain CPU. |

*Note on evaluation scope: Overall calibration, tenpai ranking, and yaku figures are measured across all `342,697` unseen hands; the live-tile deal-in splits and shanten tolerances are measured on an `8,000`-hand held-out subset. Full statistical metrics (`ROC-AUC`, `PR-AUC`, `LogLoss`, `ECE`, and comparisons against `v1`) are documented in [MODEL_CARD.md](MODEL_CARD.md).*

## Example Output on a Real Hand

Below is an actual CLI output from running [examples/sample_hand.jsonl](examples/sample_hand.jsonl) (East 1, turn 4: Shimocha declared riichi on `7s`; Toimen ponned `3p` and discarded `8p`; Kamicha discarded terminals and honors):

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

It immediately reads Toimen's `3p` pon + `8p` discard as `94%` tanyao at 1-shanten (`19.3%` tenpai), treats Kamicha as far from tenpai (`0.1%`), and ranks `5s / 6m / 4m` as the main danger tiles against the riichi while keeping genbutsu at `0%`.

## What Changed from v1

- **Fixes false genbutsu around riichi**: Tracks every discard, temp genbutsu, and kakan event directly instead of scanning discard river arrays.
- **Fixes the "4th copy in my hand" bug**: Only masks out tiles when 4 copies are publicly visible on the table; holding the 4th copy yourself no longer falsely marks it `0%` safe.
- **Reads the whole hand without truncation**: Context increased from `64` to `192` events (covering 100% of hands) with akadora and exact meld tiles (`consumed`).
- **Exact yaku/han training targets**: Replaced heuristic point estimates with full hand decomposition in Rust so pinfu, sanshoku, ittsu, and dora waits are scored accurately.
- **Expanded from 4 to 9 reading heads**: Adds shanten, furiten, yaku-verified ron waits, 12 yaku tags, and tile-holding probabilities in both egocentric and spectator modes.

## Pretrained Weights & Quick Start

Download any checkpoint from [GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0) into `release_assets/` (SHA-256 checksums are in `SHA256SUMS.txt` on the release page and in [RELEASE_GUIDE.md](RELEASE_GUIDE.md)):

| File | Size | Which one to pick |
|---|---:|---|
| `tilereader_v2_anneal_fp16.pt` | `51.67 MB` | **Default choice** for inference (half the file size; predictions match FP32 within `0.0003`) |
| `tilereader_v2_anneal_fp32.pt` | `103.29 MB` | Full-precision final model (calibrated on 2023–2026 Houou play) |
| `tilereader_v2_stage1_fp16.pt` | `51.67 MB` | Stage 1 checkpoint trained uniformly across 2018–2026 without modern annealing |

Install dependencies and run the included MJAI example:

```bash
pip install -r requirements.txt
python -u examples/infer_mjai.py \
  --ckpt release_assets/tilereader_v2_anneal_fp16.pt \
  --mjai examples/sample_hand.jsonl \
  --view-seat 0
```

Add `--public-only` to test spectator mode (hiding seat 0's private hand). For Python integration:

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

## Documentation & Reproducibility

- Full metrics, `v1` comparison & training recipe: [MODEL_CARD.md](MODEL_CARD.md) ([日本語](MODEL_CARD.ja.md) / [简体中文](MODEL_CARD.zh-CN.md))
- Neural architecture, zero-leakage state machine & `TR2V0001` format: [ARCHITECTURE.md](ARCHITECTURE.md) ([日本語](ARCHITECTURE.ja.md) / [简体中文](ARCHITECTURE.zh-CN.md))
- Release asset checksums & upload notes: [RELEASE_GUIDE.md](RELEASE_GUIDE.md)
- Standalone tests (`python -u tests/test_tilereader_v2.py`) and Rust corpus builder tests (`cargo test --manifest-path rust_builder/Cargo.toml`) run without external datasets. Training from scratch is configured in [scripts/run_plan_b.sh](scripts/run_plan_b.sh).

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
