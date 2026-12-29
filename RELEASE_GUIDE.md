# 发布备忘

本仓库已通过 `.gitignore` 屏蔽数据集、中间断点及 `release_assets/` 下的 `.pt` 文件。代码与文档可直接进 Git 仓库，模型权重通过 GitHub Releases 分发。

## 1. 推送前测试验证

```bash
python -u tests/test_tilereader_v2.py
cargo test --manifest-path rust_builder/Cargo.toml
python -u examples/infer_mjai.py --ckpt release_assets/tilereader_v2_anneal_fp16.pt
```

## 2. 初始化并推送 Git 仓库

确认 `git status` 输出里不包含 `*.pt`、`*.pth`、`*.bin`（`rust_builder/src/data/*.bin.gz` 为静态查表文件，正常纳入跟踪）或其他大体积产物后执行：

```bash
git init
git status
git add .
git commit -m "TileReaderNetV2 v2.0.0"
git branch -M main
git remote add origin https://github.com/<USER>/<REPO>.git
git push -u origin main
```

## 3. 创建 Release 并上传权重

使用 GitHub CLI 创建 `v2.0.0`：

```bash
gh release create v2.0.0 \
  release_assets/tilereader_v2_anneal_fp32.pt \
  release_assets/tilereader_v2_anneal_fp16.pt \
  release_assets/tilereader_v2_stage1_fp16.pt \
  release_assets/SHA256SUMS.txt \
  --title "TileReaderNetV2 v2.0.0" \
  --notes "TileReaderNetV2 (27.06M params) trained on 1,573,453 screened Tenhou Houou games (2018-2026); 342,697-hand val table_danger ROC-AUC = 0.9325 (ECE = 0.00054)."
```

上传前可在本地核对 `release_assets/` 中的文件校验和：

| 文件名 | 大小 | SHA-256 |
|---|---:|---|
| `tilereader_v2_anneal_fp32.pt` | `103.29 MB` | `1518e7219cf4067d0d11df5d2d0b57c88bd37f42e85a30606d30a693ddc7276f` |
| `tilereader_v2_anneal_fp16.pt` | `51.67 MB` | `07ad2b0157bfc7f0cdc3529f9204bb04042675a4e596c4e755b38a89a77e39d3` |
| `tilereader_v2_stage1_fp16.pt` | `51.67 MB` | `ee753901567508a268fc516c51046814f86b628ddf475ecc0ef14588707fac4f` |
| `SHA256SUMS.txt` | `285 B` | 校验清单 |
