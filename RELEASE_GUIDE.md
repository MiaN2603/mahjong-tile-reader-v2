# Release Notes (`v2.0.0`)

Repository: `https://github.com/MiaN2603/mahjong-tile-reader-v2`
Release: `https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0`

## Pre-Release Verification

```bash
python -u tests/test_tilereader_v2.py
cargo test --manifest-path rust_builder/Cargo.toml
python -u examples/infer_mjai.py --ckpt release_assets/tilereader_v2_anneal_fp16.pt
```

`.gitignore` excludes datasets, intermediate checkpoints, and `release_assets/*.pt`, while keeping the static lookup tables under `rust_builder/src/data/*.bin.gz` tracked in Git.

## Release Assets (`v2.0.0`)

Release weights are uploaded sequentially with `gh release upload --clobber` to avoid transient parallel upload collisions:

```bash
gh release create v2.0.0 \
  --title "TileReaderNetV2 v2.0.0" \
  --notes "TileReaderNetV2 (27.06M params) trained on 1,573,453 screened Tenhou Houou games (2018-2026); 342,697-hand val table_danger ROC-AUC = 0.9325 (ECE = 0.00054)."

for f in \
  release_assets/SHA256SUMS.txt \
  release_assets/tilereader_v2_anneal_fp16.pt \
  release_assets/tilereader_v2_stage1_fp16.pt \
  release_assets/tilereader_v2_anneal_fp32.pt; do
  gh release upload v2.0.0 "$f" --clobber
done
```

Verified checksums in `release_assets/SHA256SUMS.txt`:

| File | Size | SHA-256 |
|---|---:|---|
| `tilereader_v2_anneal_fp32.pt` | 103.29 MB | `1518e7219cf4067d0d11df5d2d0b57c88bd37f42e85a30606d30a693ddc7276f` |
| `tilereader_v2_anneal_fp16.pt` | 51.67 MB | `07ad2b0157bfc7f0cdc3529f9204bb04042675a4e596c4e755b38a89a77e39d3` |
| `tilereader_v2_stage1_fp16.pt` | 51.67 MB | `ee753901567508a268fc516c51046814f86b628ddf475ecc0ef14588707fac4f` |
| `SHA256SUMS.txt` | 285 B | Checksum manifest |
