<div align="center">

# ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ OCR · Mongolia-OCR

**面向传统蒙古文（胡都木蒙文）古籍、书刊与历史报刊的高精度开源 OCR 系统**

严格输出 **国标 `GB/T 25914-2023` / Unicode 14.0+** 标准编码（含精准 `NNBSP U+202F`、`MVS U+180E`、`FVS1–FVS4`），并支持无损一键切换 **传统 MW 民委 / 蒙科立（`U+180E`）** 出版编码。

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Standard](https://img.shields.io/badge/Encoding-GB%2FT%2025914--2023%20%7C%20Unicode%2014.0%2B-0d9488.svg)](docs/TECHNICAL_ARCHITECTURE.md)
[![Model](https://img.shields.io/badge/v3_ONNX_INT8-66MB_CPU_Fast-f59e0b.svg)](MODEL_CARD.md)

[简体中文](README.md) · [English](README_EN.md) · [深度技术架构说明](docs/TECHNICAL_ARCHITECTURE.md) · [模型卡片 (Model Card)](MODEL_CARD.md) · [参与贡献](CONTRIBUTING.md)

</div>

---

## 一、 为什么做 Mongolia-OCR？

传统蒙古文（胡都木蒙古文）是 OCR 领域最具挑战性的文字之一：

1. **竖排且列从左到右**：字从上到下连写，列严格从左向右排列（与汉文古籍方向相反），通用横排 OCR 引擎难以直接处理；
2. **高度“同形异码”**：如 `ᠣ/ᠤ (o/u)`、`ᠥ/ᠦ (ö/ü)`、`ᠲ/ᠳ (t/d)`、`ᠠ/ᠡ (a/e)` 视觉字形完全相同，纯视觉模型无法区分，必须结合**元音和谐律**与蒙古语语法语境；
3. **不可见控制符决定字形对错**：`NNBSP (U+202F)` 格助词窄空格、`MVS (U+180E)` 元音分隔符、`FVS1–FVS4` 变体选择符一旦缺失或错位，标准字体下就会直接显示为错别字甚至 `[FVS1]` 方框；
4. **出版字体历史标准分裂**：国际 Unicode / `GB/T 25914-2023` 使用 `U+202F` 触发格助词塑形，而国内广泛使用的蒙科立 `8200` / `GLT` / `Oyun` 等 128 款书报字体底层 OpenType `GSUB` 表使用 `U+180E` 触发。

**Mongolia-OCR** 从数据合成、字体审计、模型架构、真实古籍自训练到 Web 竖排校对台，全链路原生为传统蒙古文设计——仅用 **~29M 轻量参数 + 66 MB INT8 量化模型**，即可在普通 CPU 上实现 **毫秒级流式识别** 与 **出版级严格标准编码输出**。

---

## 二、 核心特性

- **严格双标准无损输出**
  - 默认严格遵守 **国标 `GB/T 25914-2023` / Unicode 14.0+**（零 PUA、零西里尔混入、位置感知 `FVS1–4` 合法性清洗、纯正蒙文标点 `᠂ ᠃ ᠄ ᠁` 规范化、小数/时间 `2.1 / 12:30` 自动保护）；
  - 内置无损双向转换器，支持在 Web 界面与 API 一键切换 **`GB/T 25914-2023 (202F)` ↔ `传统 MW 民委 / 蒙科立 (180E)`**；
  - 自动修复反书名号后格助词（如 `《...》 ᠲᠦ`）及**跨列折行行首格助词**（如换列顶端的 ` ᠢ /  ᠤᠨ /  ᠪᠠᠨ`）的 `NNBSP` 塑形。
- **v3 `64px + 2×` 防吞牙架构 + 660 本真实古籍自训练**
  - 各向异性 CNN 主干（竖向压平 `64→1`，水平仅 `2×` 总下采样）+ 4 层 Transformer Encoder + 辅助 CTC 头 + 4 层自回归 Transformer Decoder，水平齿距解析力较传统 48px/4× 架构提升 **2.67×**，彻底根治连续多牙长词（如 `ᠤᠯᠠᠭᠠᠨᠮᠥ᠋ᠴᠢᠷ`）“吞牙”问题；
  - 结合 **20 万条高保真古籍退化合成长列** + 从 **660 本真实胡都木蒙文出版书籍**中经三道门控提炼的 **9,629 条黄金实书切片**（自动剔除非胡都木/托忒文/西里尔书刊）。
- **零权重古籍版面检测与抗干扰管线**
  - 无需训练额外检测模型，自带光照均衡、自动纠偏、**实心线 + 循环链条/回纹花边边框自动擦除**、**薄纸背面透墨抑制**、**大块插图/印章拦截**、**底部独立横排页码过滤**及真实左→右竖排阅读排序；
  - 尺度不变边缘归一化（`pad_vertical_crop_to_training_margin`），无缝适配任意 DPI 扫描书页与手机翻拍图。
- **5-gram 去数字偏置语言模型 + 视觉近形词两级安全复核**
  - `SimpleCharNGramLM` 内置数字类掩码（绝不把 `2200` 脑补成 `2010`），结合两级视觉双胞胎局部复核（自动救回如 `ᠡᠷᠦᠨ → ᠡᠷᠲᠡ`、`2200 ᠬᠠᠷᠤᠶ → 2200 ᠭᠠᠷᠤᠶ`、`ᠣᠷᠣᠢᠳᠠᠵᠤ → ᠣᠷᠣᠢᠲᠠᠵᠤ`，同时严格保护 `MVS` 词与外来专名）。
- **开箱即用的竖排 Web 校对工作台（FastAPI）**
  - 支持图片与**整本多页 PDF 书籍**拖放上传、**SSE 逐列流式实时渲染**、毫秒级阶段耗时计时；
  - **原版排版还原开关**（真实复现书页段落缩进、居中标题与留白，复制/导出仍为纯净标准 Unicode）；
  - 原生 `writing-mode: vertical-lr` 竖排校对与编辑、字号无极缩放、多款本地蒙文字体热切换、低置信度标黄一键替换候选、以及 **`存为微调样本`**（无损裁图 + JSONL 积累用户专属微调集）。

---

## 三、 模型迭代与实测成绩（v1 → v2 → v3）

### 1. 验证集指标演进（纯裸模贪心解码，尚未叠加 5-gram LM）

| 版本 | 输入规格 & 水平步幅 | 训练数据构成 | 严格标准准确率 (`1 - StrictCER`) | 视觉等价准确率 (`1 - VisCER`) | 极速 CTC 准确率 (`1 - CTC_CER`) | `NNBSP` F1 | `MVS` F1 | `FVS` F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1** | `48px · 4×` | 6.5 万条合成退化行 | `99.10%` | `99.57%` | `99.00%` | `0.997` | `1.000` | `0.970` |
| **v2** | `48px · 4×` | 20 万条 135 字长列 + 均匀数字增强 | `99.53%` | `99.81%` | `99.52%` | `0.999` | `1.000` | `0.981` |
| **v3 (推荐)** | **`64px · 2×`** | **20 万条 64px 合成 + 660 本真书 9,629 条黄金切片 (3×)** | **`99.33%`** | **`99.70%`** | **`99.32%`** | **`0.999`** | **`1.000`** | **`0.975`** |

> 💡 **为什么推荐 v3？** 虽然 v2 在纯合成验证集上分数略高 0.2%，但在**真实扫描出版古籍**上，v3 凭借 **2.67× 水平分辨率 + 660 本真书自训练** 实现大幅领先！

### 2. 真实出版蒙古文书页盲测对比（纯 Mac CPU · ONNX INT8）

| 真实书页测试场景 | v2 INT8 (`48px · 4×`) | **v3 INT8 (`64px · 2×` + 660 本真书)** |
| :--- | :--- | :--- |
| **散文集密集多牙长词** | `ᠤᠯᠠᠭᠠᠮᠦ᠋ᠴᠢᠷ ᠦᠨ`（漏掉 `ᠨ` 牙） | **`ᠤᠯᠠᠭᠠᠨᠮᠥ᠋ᠴᠢᠷ ᠦᠨ`**（✅ 100% 精准补牙 + 修正元音） |
| **32 列历史长文 · 书名号句** | `《ᠲᠥᠷᠥ》 《 ᠭᠡᠳᠡᠭ 》`（丢失 `《ᠮᠠᠰᠢᠨ᠎ᠠ》`） | **`《ᠲᠥᠷᠥ》 ᠭᠡᠳᠡᠭ 《ᠮᠠᠰᠢᠨ᠎ᠠ》`**（✅ 完整还原） |
| **蒙古族姓氏首字母缩写** | `ᠪᠠ ᠰᠧᠵᠤᠷᠸᠰᠺ᠄` / `ᠤᠷᠬᠢᠯ ... ᠰ᠃ᠥᠰᠬᠦᠪᠡᠶᠡᠷ` | **`ᠪᠠ·ᠰᠸᠵᠤᠷᠸᠰᠺ᠄`** / **`ᠣᠷᠭᠢᠯ ... ᠰ· ᠥᠰᠬᠦᠪᠡᠶᠡᠷ`**（✅ 精准识别中点） |
| **29 列完整小说整页压力测试** | Decoder+LM: `26.15s` \| 告警词 `15/353` | **Decoder+LM**: `43.57s` \| 告警词仅 **`11/354` (3.1%)**<br>**Hybrid Fast+LM**: **`6.00s` 扫完整页 29 列** \| 平均置信度 **`97.53%`** |

### 3. ONNX INT8 选择性量化收益（纯 CPU 零精度损失）
- 模型体积：`best.pt (330 MB)` → ONNX FP32 (`113 MB`) → **ONNX INT8 (`66 MB`, 缩小 5×)**；
- 仅量化线性层（保持卷积与 LayerNorm 浮点），实现 **Strict Acc 零精度下降**，配合 `hybrid_fast` 混合解码在纯 CPU 上可达 **6 秒/整页（29 列高清古籍）**。

---

## 四、 快速上手（Quick Start）

### 1. 环境安装（推荐 Python 3.12 + `uv`）

```bash
git clone https://github.com/gaoq91-sys/Mongolia-OCR.git
cd Mongolia-OCR

uv venv --python 3.12
uv pip install -e ".[web,train,dev]"
# 如需在本地生成合成数据集（Chromium + HarfBuzz 渲染），额外安装 synth 依赖：
# uv pip install -e ".[synth]" && .venv/bin/playwright install chromium

# 运行全套单元测试（29/29）
.venv/bin/pytest -v
```

### 2. 下载预训练权重（v3 ONNX INT8 + 5-gram LM）

从本仓库的 **[GitHub Releases](https://github.com/gaoq91-sys/Mongolia-OCR/releases)** 下载 v3 模型包，并按如下目录放置（Web 服务启动时会自动优先识别 `outputs/onnx_v3/` 与 `checkpoints/lm_5gram_v3.json.gz`）：

```text
Mongolia-OCR/
├── outputs/
│   └── onnx_v3/
│       ├── encoder_int8.onnx     # 55 MB
│       ├── decoder_int8.onnx     # 11 MB
│       └── model_meta.json       # img_height=64, horiz_downsample=2
└── checkpoints/
    └── lm_5gram_v3.json.gz       # 1.5 MB (217,193 条去数字偏置 5-gram)
```

> 详细权重规格与下载说明见 [MODEL_CARD.md](MODEL_CARD.md)。

### 3. 一键启动竖排 Web 校对服务

```bash
.venv/bin/uvicorn web.app:app --host 0.0.0.0 --port 8000
```

打开浏览器访问 **`http://127.0.0.1:8000`**，即可拖入蒙古文扫描图片或整本 PDF 体验流式竖排识别！

*也可通过环境变量显式指定模型与解码模式：*
```bash
MONGOLIA_OCR_ONNX_DIR=outputs/onnx_v3 \
MONGOLIA_OCR_DECODE_MODE=hybrid_fast \
MONGOLIA_OCR_LM=checkpoints/lm_5gram_v3.json.gz \
.venv/bin/uvicorn web.app:app --host 0.0.0.0 --port 8000
```

### 4. Python SDK 调用示例

```python
from PIL import Image
from mongolia_ocr.pipeline import MongoliaOCRPipeline
from mongolia_ocr.unicode_utils import convert_mongolian_standard

pipe = MongoliaOCRPipeline(
    onnx_dir="outputs/onnx_v3",
    lm_path="checkpoints/lm_5gram_v3.json.gz",
    use_int8=True,
    decode_mode="hybrid_fast",  # 可选: "hybrid_fast" | "decoder" | "ctc"
)

img = Image.open("book_page.jpg").convert("RGB")
deskewed_img, page_result = pipe.process_image(img)

# 默认输出严格 GB/T 25914-2023 (Unicode 14.0+, U+202F)
print(page_result.full_text)

# 一键无损转换为传统 MW 民委 / 蒙科立兼容编码 (U+180E)
mw_text = convert_mongolian_standard(page_result.full_text, target="mw_gb26226")
```

---

## 五、 从零复现训练（数据合成 + 真书自训练 + Colab GPU）

本项目提供完全可复现的端到端训练工具链与 Colab Notebook：

1. **审计本地蒙古文字体**（自动区分 `202F` 与 `180E` 塑形体系，剔除不兼容字体）：
   ```bash
   .venv/bin/python scripts/verify_fonts.py --json-out outputs/verified_fonts.json
   ```
2. **获取并严格清洗开源传统蒙古文语料**（对接 HuggingFace `CMLI-NLP/Mongolian-pretrain-dataset`，内置零西里尔/零 PUA 校验与均匀数字/姓氏缩写增强）：
   ```bash
   .venv/bin/python scripts/fetch_corpus.py --source hf \
       --hf-dataset CMLI-NLP/Mongolian-pretrain-dataset \
       --output data/corpus/mongolian_clean.txt --max-lines 200000
   ```
3. **生成旧书报物理退化 WebDataset `.tar` 分片**（支持泛黄纸纹、背面透墨、铅字晕墨断笔、书脊阴影与光学散焦）：
   ```bash
   .venv/bin/python scripts/generate_dataset.py \
       --config configs/synth_book_v3.yaml \
       --corpus data/corpus/mongolian_clean.txt \
       --fonts-json outputs/verified_fonts.json \
       --output-dir data/shards_v3/train
   ```
4. **（可选）真实扫描 PDF 自训练挖矿**（三道门控自动筛选高置信度胡都木蒙文切片）：
   ```bash
   .venv/bin/python scripts/mine_real_books.py \
       --input-dir /path/to/your/mongolian_pdfs \
       --output-dir data/mined_real_books \
       --max-books 800 --target-samples 10000 --min-conf 0.95
   ```
5. **在 Google Colab L4 / A100 或本地 GPU 训练 v3 + 训练 LM + 导出 INT8 ONNX**：
   - 直接打开 [notebooks/colab_train_v3.ipynb](notebooks/colab_train_v3.ipynb) 一键运行（支持断点续训 `--resume auto` 与从 v2 热启动）；
   - 本地/云端命令行等价执行：
   ```bash
   python scripts/train_rec.py --config configs/train_rec_hybrid_v3.yaml --resume auto
   python scripts/train_lm.py --corpus data/corpus/mongolian_clean.txt --output checkpoints/lm_5gram_v3.json.gz
   python scripts/export_onnx.py --checkpoint checkpoints/rec_hybrid_v3/best.pt --output-dir outputs/onnx_v3 --quantize
   ```

---

## 六、 项目目录结构

```text
Mongolia-OCR/
├── configs/                    # 171 字符集定义、v1/v2/v3 合成与训练配置
├── docs/                       # 深度技术架构白皮书
│   └── TECHNICAL_ARCHITECTURE.md
├── mongolia_ocr/
│   ├── unicode_utils/          # GB/T 25914-2023 规范化、校验、MW 双向转换、跨列格助词修复
│   ├── synth/                  # 双标准字体渲染器、古籍物理退化管线、WebDataset 打包
│   ├── data/                   # 64px 动态宽预处理与流式数据集加载
│   ├── models/                 # 各向异性 Hybrid CTC-Attention 模型 & ONNX INT8 推理引擎
│   ├── eval/                   # StrictCER / BaseCER / VisCER 与控制符 F1 诊断评测
│   ├── pipeline/               # 零权重竖排检测（去花边/去透墨/去插图/去页码）& 整页引擎
│   └── postprocess/            # 去数字偏置 5-gram LM 重打分 & 视觉近形词两级复核
├── notebooks/                  # Colab v1 / v2 / v3 一键训练 Notebook
├── scripts/                    # 字体审计、语料清洗、合成、真书挖矿、训练、LM、ONNX 导出
├── tests/                      # 29 项单元测试与 Web/SSE/ONNX 集成测试
└── web/                        # FastAPI 后端 + 原生 vertical-lr 竖排校对/编辑前端
```

---

## 七、 开源协议与版权声明

- **代码与文档协议**：本项目源代码采用 **[Apache License 2.0](LICENSE)** 开源协议，允许免费学习、研究、修改及商业使用（需保留版权与许可声明）；
- **字体与书籍数据免责声明**：本仓库**不包含**任何第三方版权字体文件（`.ttf/.otf`）或受版权保护的扫描书籍原文件。用户需自行合法获取本地字体与待识别文档；如使用开源公开语料（如 `CMLI-NLP/Mongolian-pretrain-dataset`），请遵循其原始数据许可。

---

## 八、 路线图（Roadmap）

- [x] **v1**：严格 Unicode 编码内核、古籍退化合成管线、28.7M Hybrid CTC-Attention、ONNX INT8 量化、Web 竖排校对台
- [x] **v2**：135 字超长列突破、均匀数字增强与去数字偏置 LM（根治阿拉伯数字年份幻觉）
- [x] **v3**：`64px + 2×` 防吞牙架构、660 本真实出版书三门控自训练、花边/透墨/插图/页码抗干扰检测、LM 视觉近形词两级复核、原版排版还原与 `GB/T 25914-2023 ↔ MW` 双标无损切换
- [ ] **v4（规划中）**：基于用户校对微调样本的古籍木刻/手写体专项增强 + 基于 OCR 标准语料的**传统蒙古文古籍知识库 RAG 与问答大模型**

欢迎提 Issue、提交 PR，或点击右上角 ⭐ **Star** 支持传统蒙古文开源生态！
