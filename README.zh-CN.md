# mahjong-tile-reader-v2

[English](README.md) | [日本語](README.ja.md) | **简体中文**

`TileReaderNetV2` 是一个面向四人立直麻将的对手读牌模型。它不偷看任何对手暗牌，只根据牌桌上的公开弃牌、吃碰杠副露、立直宣言、宝牌指示牌（以及可选的自家手牌），实时推断另外三家手里有什么牌、离听牌有多近、打哪张牌容易点炮。

模型使用 2018–2026 年天凤凤凰卓筛选后的 `1,573,453` 局（`16,665,069` 手）真实高段位对局训练，并在从未见过的 `342,697` 手对局上完成了验证。

## 它到底有多准？

直接把模型能力翻译成打麻将能直观感受到的数字：

| 牌桌上的实际问题 | 在未见过的凤凰卓对局上的实测表现 |
|---|---|
| **对手立直后，剔除现物和绝张，能不能挑出安全生牌？** | 在全是“活着的生牌”里（`76,982` 个决策步），闭眼随机切一张的平均放铳率是 **`8.47%`**。模型选出的**最安全 5 张生牌**实际放铳率只有 **`2.30%`**（不到随机的 1/3）；而它预警**最危险的前 3 张牌**实际放铳率高达 **`17.41%`**，安全牌和危险牌的放铳率拉开 **`7.56 倍`**。有 **`59.2%`** 的对局对手真待牌就在模型预警的前 5 张牌里，**`83.2%`** 在前 10 张里。 |
| **只要桌上有人真听牌，避铳效果如何？** | 当桌上至少有一家存在可荣待牌时，模型最看好的安全 5 张牌实际放铳率仅 **`0.07%`**，最危险的 3 张牌则达 **`21.13%`**。 |
| **模型报出来的“点炮概率 %”准不准？** | 非常准。在 `342,697` 手共 5.87 亿次牌张评估中，模型预测的点炮概率和实际统计出的放铳频率平均只差不到 **`0.06%`**（`ECE = 0.00054`）。 |
| **没立直之前（默听 / 副露），能抓出已经听牌的人吗？** | 任意挑一个已听牌的非立直对手和未听牌的对手，模型有 **`94.3%`** 的把握给听牌者打更高分。当模型认为某家听牌概率 `< 5%` 时，此人 **`99.2%`** 确实没听；当模型发出 `>= 50%` 听牌警报时，**`72.9%`** 确实已经听牌。就算面对 3 副露以上的极端副露局，听牌判断准确度仍稳在 **`90.0%`** 以上。 |
| **能猜准对手离听牌还差几张（向听数）吗？** | 精准猜中 `0 / 1 / 2 / 3+` 向听数的比例为 **`59.1%`**，而**误差在 1 向听以内的比例高达 `96.7%`**（`1,125,156` 个对手局面）。 |
| **能看出对手在做什么役种吗？** | 常见大役与特征役种的识别准确度：清一色 **`98.8%`**、混一色 **`98.0%`**、役牌 **`96.5%`**、对对和 **`96.2%`**、混全/老头 **`95.6%`**、七对子 **`92.0%`**、断幺九 **`91.2%`**。 |
| **只看直播/OB 观战（不知道任何人手牌）还能用吗？** | 可以。训练时随机屏蔽过 10% 的自家手牌，同一套模型同时支持“自家视角”和“纯公开观战视角”。不看自家手牌时，听牌区分度依然有 **`94.2%`**，桌面放铳风险判断仍有 **`93.1%`**（带自家手牌为 `93.3%`）。 |
| **跑得快吗？不需要显卡也能复盘吗？** | 普通 CPU 就能跑，算完一整场半庄（10 局、约 650 步决策）只需要 **`0.87 秒`**。 |

*口径说明：总体校准、听牌排序与役种识别均测自全量 `342,697` 手未见验证集；立直生牌避铳分层与向听容错率测自其中 `8,000` 手样本。完整的学术评估指标（`ROC-AUC`、`PR-AUC`、`LogLoss`、`ECE` 以及与旧版 `v1` 的逐项对比）见 [MODEL_CARD.zh-CN.md](MODEL_CARD.zh-CN.md)。*

## 真实牌局推理输出长什么样

以下是直接运行仓库自带测试局 [examples/sample_hand.jsonl](examples/sample_hand.jsonl) 的输出节选（东 1 局第 4 巡：下家切 `7s` 立直；对家碰 `3p` 后切 `8p`；上家连续切出各种字牌和幺九边牌）：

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

模型一眼看出：对家碰 `3p` 切 `8p` 极可能是断幺九（`94%`），目前一向听（听牌率 `19.3%`）；上家还远没听牌（`0.1%`）；同时死死咬住立直现物放铳率为 `0%`，把主要火力集中在 `5s / 6m / 4m` 上。

## 相比早期版本 v1 修掉了哪些大坑

- **修掉立直前后的现物误判**：不再靠近似对比河牌，改为事件级精确跟踪自家弃牌、同巡振听现物与加杠抢杠现物。
- **修掉“自家手里捏第 4 张牌却显示 0% 安全”的致命 bug**：只有桌面上公开可见满 4 张牌才视为绝张清零，自己手里攥着第 4 张时照样正常提示点炮风险。
- **从头看到尾不截断**：输入长度从 64 步扩到 192 步，覆盖 100% 完整一局，并完整录入赤 5、吃碰杠消耗牌与副露方向。
- **精确拆面子重算打点**：用 Rust 重新精确验证和牌面子与有役条件，不再漏算平和、三色、一通和待牌宝牌。
- **从 4 项预测扩到 9 项，支持纯观战模式**：新增向听、振听、严格有役可荣点炮牌、12 种役种和对手手牌分布。

## 下载权重与 3 步跑起来

前往 [GitHub Releases (`v2.0.0`)](https://github.com/MiaN2603/mahjong-tile-reader-v2/releases/tag/v2.0.0) 下载权重放到 `release_assets/` 目录（如需核对文件 SHA-256 校验值，请看 Release 页面里的 `SHA256SUMS.txt` 或 [RELEASE_GUIDE.md](RELEASE_GUIDE.md)）：

| 权重文件 | 大小 | 怎么选 |
|---|---:|---|
| `tilereader_v2_anneal_fp16.pt` | `51.67 MB` | **日常使用推荐版**（体积减半，预测结果与 FP32 误差不到 `0.0003`） |
| `tilereader_v2_anneal_fp32.pt` | `103.29 MB` | 全精度终版（已在 2023–2026 近四年凤凰卓打法上完成校准） |
| `tilereader_v2_stage1_fp16.pt` | `51.67 MB` | Stage 1 权重（2018–2026 全年代均匀分布，未做近四年微调） |

安装依赖并运行示例局：

```bash
pip install -r requirements.txt
python -u examples/infer_mjai.py \
  --ckpt release_assets/tilereader_v2_anneal_fp16.pt \
  --mjai examples/sample_hand.jsonl \
  --view-seat 0
```

加上 `--public-only` 即可体验纯公开观战视角。在 Python 代码中调用也非常简单：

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

## 深入技术细节与复现

- 完整学术指标表、与 `v1` 对比及训练超参：[MODEL_CARD.zh-CN.md](MODEL_CARD.zh-CN.md)（[English](MODEL_CARD.md) / [日本語](MODEL_CARD.ja.md)）
- 网络结构、状态机零泄露原理与二进制格式：[ARCHITECTURE.zh-CN.md](ARCHITECTURE.zh-CN.md)（[English](ARCHITECTURE.md) / [日本語](ARCHITECTURE.ja.md)）
- 权重校验和与发布命令：[RELEASE_GUIDE.md](RELEASE_GUIDE.md)
- 代码测试（`python -u tests/test_tilereader_v2.py` 与 `cargo test --manifest-path rust_builder/Cargo.toml`）均不依赖私有数据集；从头训练模板见 [scripts/run_plan_b.sh](scripts/run_plan_b.sh)。

## 引用 (Citation)

```bibtex
@misc{mian2026tilereaderv2,
  author       = {MiaN2603},
  title        = {TileReaderNetV2: Hand-Level Causal Modeling for Opponent Hand Reading in Riichi Mahjong},
  year         = {2026},
  howpublished = {\url{https://github.com/MiaN2603/mahjong-tile-reader-v2}}
}
```

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
