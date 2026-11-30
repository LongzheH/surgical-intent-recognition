# Contributing / 贡献指南

欢迎提交 Issue 与 Pull Request。

## 开发环境

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # 或对应 CUDA 版本
pip install -r requirements.txt
python -m pytest -q
```

## 约定

* **评估纪律**：新方案只能根据验证集选择（开发 run 设置 `eval_test=false`），选定后再在测试折上评估一次；请在 PR 中附上 `scripts/search_summary.py` 的输出。
* 新模型通过 `surgintent.models.REGISTRY` 注册，接口为 `[B, W, 6] -> (reg [B, 6], logits [B, 7])`。
* 任何会影响在线推理的改动，都需要通过 `tests/test_streaming_consistency.py`（离线与在线输出逐位一致）。
* 代码风格：PEP 8，行宽 120；数字结果必须能用 `scripts/` 中的命令复现。
