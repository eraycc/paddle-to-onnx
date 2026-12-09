# paddle-to-onnx

把 PaddlePaddle 推理模型（`*_infer.tar`，含 `inference.json` + `inference.pdiparams`）批量转换为 **ONNX** 并用 **onnxslim** 优化，产物发布到 **GitHub Releases**。

适用于 PP-DocLayout-S / PP-DocLayout-M 等 PaddlePaddle 检测模型 → ONNX Runtime CPU 推理的转换场景。

## 目录结构

```
.
├── Paddle2ONNX/                # 原始模型目录（放入 *_infer.tar）
│   ├── PP-DocLayout-M_infer.tar
│   └── PP-DocLayout-S_infer.tar
├── scripts/
│   └── convert_to_onnx.py      # 转换 + 优化 + 校验脚本
├── .github/workflows/
│   └── convert-onnx.yml        # GitHub Actions：装依赖→转换→发 release
└── requirements.txt            # 转换依赖
```

## 工作原理

对 `Paddle2ONNX/` 下每个 `*_infer.tar`：

1. 解包到 `dist/extracted/<name>/`，定位 `inference.json` 所在目录；
2. `paddle2onnx`（Paddle 3.x PIR 程序格式）导出 ONNX，opset 默认 15，启用 onnxoptimizer；
3. `onnx.checker.check_model(full_check=True)` 校验图结构；
4. `onnxslim <model>.onnx <model>_slim.onnx` 优化（算子融合、常量折叠、去冗余）；
5. 再次校验 slim 模型，并尽量用 onnxruntime 做 dummy-inference 冒烟测试
   （部分检测模型输入维度为动态/需要特定预处理，冒烟失败仅作诊断，不阻断发布）；
6. 记录每个模型的 sha256、大小、opset、输入输出张量到 `dist/conversion-report.json` / `.md`。

## 使用方式（GitHub Actions）

模型文件（`Paddle2ONNX/` 内的 tar 包）提交/推送到仓库后：

- 推送触发：`push` 到默认分支且 `Paddle2ONNX/**` 有变更时自动运行；
- 或手动触发：Actions → `Paddle2ONNX Convert & Release` → Run workflow。

成功后自动创建 Release（tag：`onnx-<UTC时间戳>-<commit短sha>`），资产包括：

| 资产 | 说明 |
| --- | --- |
| `dist/<name>/<name>.onnx` | 转换后 ONNX（paddle2onnx + onnxoptimizer） |
| `dist/<name>/<name>_slim.onnx` | onnxslim 优化后 ONNX |
| `dist/<name>/inference.yml` | 源模型配置（类名、输入预处理等） |
| `dist/conversion-report.json` / `.md` | 哈希、opset、张量形状、工具版本 |
| `dist.tar.gz` | 全部产物的 tar.gz 压缩包 |

## 本地运行（可选）

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt   # Windows
# .venv/bin/pip install -r requirements.txt     # Linux/macOS

.venv\Scripts\python scripts\convert_to_onnx.py --model-source Paddle2ONNX --output-dir dist --opset 15
```

## 依赖版本说明

| 包 | 版本 | 说明 |
| --- | --- | --- |
| paddlepaddle | 3.0.0 | Paddle2ONNX 2.1.0 官方要求 |
| paddle2onnx | 2.1.0 | 支持 Paddle 3.x PIR 程序格式 |
| onnx | ≥1.16 | 校验与元数据读取 |
| onnxslim | ≥0.1.99 | ONNX 优化（算子更少、精度不变、速度更快） |
| onnxruntime | ≥1.17 | 校验/冒烟测试 |

> **若 `paddle2onnx` 报 `pir::Program` / 版本不匹配错误**：说明 tar 内模型由旧版 Paddle（2.x）构建，
> 需要在本地用旧版 Paddle 重新导出部署模型后再上传。转换脚本已在失败信息中给出提示。

## 许可

模型权重沿用其原始许可（PaddlePaddle 官方模型，见各自模型卡）；本仓库脚本代码为工具链，Apache-2.0（Paddle2ONNX）。
