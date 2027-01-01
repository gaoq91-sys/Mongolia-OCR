# 参与贡献 (Contributing to Mongolia-OCR)

感谢你对 **Mongolia-OCR** 传统蒙古文开源 OCR 项目的关注！欢迎通过提交 Issue、反馈真实书页边界案例、完善编码/排版规则或提交 PR 来共同推进传统蒙古文开源生态。

---

## 一、 贡献方向

- **编码与语法规则（`mongolia_ocr/unicode_utils/`）**：补充 `GB/T 25914-2023` / `MW` 边界场景、特殊标点或跨列折行格助词规则；
- **版面检测（`mongolia_ocr/pipeline/detector.py`）**：增强对多栏旧报刊、双语混排、复杂花边、古籍木刻版式的兼容性；
- **后处理与语言模型（`mongolia_ocr/postprocess/`）**：扩展高质量开源标准蒙文语料、优化视觉近形词复核与词典支持；
- **Web 校对体验（`web/`）**：批量多文件队列、快捷键、导出 Word/EPUB/双语对照等；
- **Bug 反馈**：欢迎在 Issue 中附上**脱敏截图 + 期望标准编码文本 + 当前识别结果**（请勿上传受版权保护的完整商业图书）。

---

## 二、 开发环境与代码规范

```bash
uv venv --python 3.12
uv pip install -e ".[web,train,dev]"
```

提交 PR 前请确保通过全部单元测试与代码风格检查：

```bash
.venv/bin/pytest -v
.venv/bin/ruff check mongolia_ocr web scripts tests
```

---

## 三、 严格禁止提交到仓库的文件

为保持仓库轻量与版权合规，请**切勿**将以下文件提交至 Git（已在 `.gitignore` 中配置）：
- 任何第三方版权字体文件（`.ttf` / `.otf`）
- 原始扫描书籍 PDF、受版权保护的书页图像或挖矿分片（`data/`）
- 模型权重与大体积二进制文件（`checkpoints/`、`outputs/`、`*.pt`、`*.onnx`、`*.tar`）

---

## 四、 Commit 规范建议

推荐使用清晰的 Conventional Commits 前缀：
- `feat(...)`: 新功能
- `fix(...)`: 缺陷修复
- `docs(...)`: 文档与技术说明
- `test(...)`: 单元测试与集成测试
- `refactor(...)`: 代码重构
