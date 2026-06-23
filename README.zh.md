# 用 `winml-cli` 为 Windows ML（NPU/QNN）构建 Qwen3-0.6B

本文记录了在 Snapdragon X Elite（ARM64）设备上使用 [`winml-cli`](https://microsoft.github.io/winml-cli/)
的完整流程：安装工具、浏览模型目录、检查模型、为 NPU 构建 **Qwen3-0.6B**，并与 CPU 进行性能对比。
仓库中还提供了一个完整的端到端 **示例应用**，可与构建好的模型对话，位于
[`app/`](./app/README.zh.md) —— 见下文第 10 节。

> English version: [README.md](./README.md)

---

## 1. 前置条件

| 组件     | 要求                                          |
| -------- | --------------------------------------------- |
| Windows  | Windows 11 24H2 或更高（NPU 支持必需）        |
| 硬件     | 具备 CPU、GPU 或 NPU 的设备                   |
| Python   | 3.11                                          |
| 包管理器 | [`uv`](https://github.com/astral-sh/uv)       |
| 版本控制 | `git`                                         |
| .NET（示例） | .NET 10 SDK 及 WinUI 工作负载 —— 仅用于 `app/` 中的演示应用 |

本文使用的参考设备：

- **NPU**：Qualcomm Hexagon NPU（Snapdragon X Elite – X1E80100）→ `QNNExecutionProvider`
- **GPU**：Qualcomm Adreno X1-85 → `DmlExecutionProvider`
- **CPU**：Snapdragon X 12-core X1E80100 @ 3.40 GHz → `CPUExecutionProvider`

---

## 2. 安装

官方文档将其安装到 `uv` 托管的环境中。如果你的机器上 `uv pip install` 报错
*"No virtual environment found"*，请先显式创建一个虚拟环境。

```powershell
# 安装并固定项目所需的精确 Python 版本
uv python install 3.11

# 创建 Python 3.11 虚拟环境
uv venv --python 3.11 winml-env

# 激活环境
.\winml-env\Scripts\activate

# 从 PyPI 安装 winml-cli
uv pip install winml-cli

# 验证 CLI 已在 PATH 中
winml --version
```

预期输出：`winml, version 0.1.0`

> **注意：** 每开一个新终端，运行 `winml` 之前都要先用
> `.\winml-env\Scripts\activate` 重新激活环境。

### 验证安装

```powershell
winml sys
```

示例输出（节选）：

```
ML Libraries
  torch           2.12.1                             OK
  transformers    4.57.6                             OK
  onnx            1.18.0                             OK
  onnxruntime     1.24.5 (windowsml)                 OK

Available Devices (priority order)
  #1  NPU   Snapdragon(R) X Elite - X1E80100 - Qualcomm(R) Hexagon(TM) NPU
  #2  GPU   Qualcomm(R) Adreno(TM) X1-85 GPU
  #3  CPU   Snapdragon(R) X 12-core X1E80100 @ 3.40 GHz

Available Execution Providers
  QNNExecutionProvider           -> NPU/GPU
  DmlExecutionProvider           -> GPU
  CPUExecutionProvider           -> CPU
```

---

## 3. 发现模型

### 浏览内置目录

```powershell
winml catalog
```

列出 **57 个已验证模型**（已完成 导出 → 量化 → 设备端运行，并确认精度）。

### 筛选目录

两个筛选标志**含义不同**：

| 标志                 | 按什么筛选     | 示例值                                  |
| -------------------- | -------------- | --------------------------------------- |
| `-t, --model-type`   | 模型架构       | `bert`、`roberta`、`vit`                |
| `-k, --task`         | HuggingFace 任务 | `text-classification`、`token-classification` |

```powershell
# 按任务（NLP 示例）
winml catalog -k text-classification     # 4 个模型
winml catalog -k token-classification    # 4 个模型

# 按架构
winml catalog -t roberta
```

> **坑点：** `-t NLP` 或 `-t text-generation` 会返回 *"No models match the given filters"* ——
> `-t` 需要的是**架构**，不是任务或大类。不存在 "NLP" 这种分组。

### 文本生成与 Qwen3（composite）

目录中没有生成式 LLM，但
[supported-models 参考文档](https://microsoft.github.io/winml-cli/latest/reference/supported-models/)
将 `text-generation` 列为 **Qwen3 (composite)**。"composite" 表示该模型被导出为多个
ONNX 组件。可通过 `winml build` 针对具体的 Qwen3 模型 ID 进行构建。

---

## 4. 检查模型

```powershell
winml inspect -m Qwen/Qwen3-0.6B
```

`Qwen/Qwen3-0.6B` 的关键结果：

- **任务**：`text-generation` → WinML 类 `WinMLModelForCausalLM`（composite）
- **架构**：`Qwen3ForCausalLM`，28 层，hidden size 1024，词表 151,936
- **Opset**：17
- **输入**：`input_ids`、`attention_mask`、`position_ids` —— 均为 `int32 [B, 1024]`
- **输出**：`logits`
- **缓存**：无缓存产物（export / optimize / quantize / compile 均未缓存）

---

## 5. 为 NPU（QNN）构建 Qwen3-0.6B

```powershell
winml build -m Qwen/Qwen3-0.6B -o output\qwen3-0.6b --ep qnn --device npu --compile -v
```

构建分四个阶段。参考设备上的实测耗时：

| 阶段         | 耗时     | 产物                                     |
| ------------ | -------- | ---------------------------------------- |
| **Export**   | 133.2 s  | `export.onnx` (2.9 GB)                    |
| **Optimize** | 157.6 s  | `optimized.onnx` (2.9 GB)                 |
| **Quantize** | 227.6 s  | `quantized.onnx` (868 MB)，uint8 权重 / uint16 激活 |
| **Compile**  | 437.8 s  | QNN HTP EPContext（`compiled_qnn.bin`，913 MB） |
| **合计**     | **1191.5 s（约 20 分钟）** | `model.onnx` + `winml_build_config.json` |

构建细节要点：

- 导出使用 **HTP（Hierarchical Tracing and Projection）**：4165 个 ONNX 节点，层级标签 100% 覆盖。
- 量化时因 `text-generation` 不在内置校准任务列表中，回退到 **RandomDataset** 进行校准
  （此警告是预期的，对延迟基准无影响）。
- 编译产生 **composite** 图（EPContext ×2 + Slice）。

### 输出目录（`output\qwen3-0.6b\`）

**最终可部署产物：**

| 文件                          | 说明                                  |
| ----------------------------- | ------------------------------------- |
| `model.onnx`                  | composite 入口图（EPContext）         |
| `compiled_qnn.bin` / `quantized_npu_ctx_qnn.bin` | QNN HTP 上下文二进制（913 MB） |
| `winml_build_config.json`     | 构建配置                              |

**中间产物（约 9 GB，可删除以回收空间）：**
`export.onnx.data` (2.9 GB)、`optimized.onnx.data` (2.9 GB)、`quantized.onnx.data` (866 MB)
以及各 `onnx__MatMul_*` 权重分片。

---

## 6. 基准测试

### NPU（QNN）

让 `winml perf` **直接指向编译后的 `model.onnx`**，并显式传入 `--task`：

```powershell
winml perf -m output\qwen3-0.6b\model.onnx --task text-generation --ep qnn --device npu --iterations 100 --warmup 10
```

### CPU

编译后的 `model.onnx` 是 QNN EPContext 图，**无法在 CPU 上运行**。改为对编译前的
`quantized.onnx`（QDQ）进行基准测试：

```powershell
winml perf -m output\qwen3-0.6b\quantized.onnx --task text-generation --ep cpu --device cpu --iterations 50 --warmup 5
```

---

## 7. 结果与对比

Qwen3-0.6B，prefill，序列长度 1024：

| 设备     | EP   | 精度      | 平均延迟      | P50      | 吞吐         | 标准差   |
| -------- | ---- | --------- | ------------- | -------- | ------------ | -------- |
| **NPU**  | QNN  | w16a16    | **960.8 ms**  | 960.2 ms | 1.04 样本/s | 3.4 ms   |
| **CPU**  | CPU  | w8a16     | **5793.3 ms** | 5771.9 ms| 0.17 样本/s | 828.3 ms |

**结论：**

- 在此工作负载下，**NPU 比 CPU 快约 6 倍**。
- NPU 也**稳定得多**（标准差 3.4 ms 对比 828 ms）。
- 上述延迟为单次完整前向（1024 token 的 prefill，输出全词表 logits）。

---

## 8. 注意事项与坑点

1. **每个新终端都要重新激活 venv**：`.\winml-env\Scripts\activate`。
2. **筛选标志不同**：`-t/--model-type` 是架构，`-k/--task` 是 HuggingFace 任务。
   不存在 "NLP" 或 "text-generation" 这样的 model-type。
3. **`winml catalog` 中没有生成式 LLM** —— 57 个已验证模型都是判别式/编码器类任务。
   Qwen3 需通过 `winml build` 按需构建。
4. **对 composite 模型做基准测试**：直接指向 `model.onnx` 文件并加 `--task text-generation`。
   若把 `-m` 指向构建*目录*，工具会尝试重新加载 HuggingFace 权重并报错
   *"no file named pytorch_model.bin / model.safetensors ..."*。
5. **CPU 与 NPU 产物**：QNN 编译的 `model.onnx` 只能在 NPU 上运行；CPU 基准要用编译前的
   `quantized.onnx`。
6. **量化校准**：`text-generation` 不在内置校准任务列表中，工具回退到 RandomDataset ——
   这是预期行为，对延迟基准无碍。
7. **算子级分析（`--op-tracing`）在 winml-cli 0.1.0 中不可用**。该选项在源码中为
   `hidden=True  # Not ready`，其可用性判定
   `"QNNExecutionProvider" in ort.get_available_providers()` 在 `onnxruntime-windowsml` 下
   恒为 `False`（QNN EP 由 WinML 运行时动态注册，不出现在静态 provider 列表中）。安装
   `onnxruntime-qnn` 也无济于事：它是一个独立的 `onnxruntime_qnn` 路径辅助模块，
   而非替代 `onnxruntime` 的实现。

---

## 9. 命令速查（快速回顾）

```powershell
# 安装
uv python install 3.11
uv venv --python 3.11 winml-env
.\winml-env\Scripts\activate
uv pip install winml-cli

# 验证
winml --version
winml sys

# 发现
winml catalog
winml catalog -k text-classification
winml catalog -k token-classification

# 检查
winml inspect -m Qwen/Qwen3-0.6B

# 构建（NPU / QNN）
winml build -m Qwen/Qwen3-0.6B -o output\qwen3-0.6b --ep qnn --device npu --compile -v

# 基准测试
winml perf -m output\qwen3-0.6b\model.onnx     --task text-generation --ep qnn --device npu --iterations 100 --warmup 10
winml perf -m output\qwen3-0.6b\quantized.onnx --task text-generation --ep cpu --device cpu --iterations 50  --warmup 5
```

---

## 10. 示例应用：WinML Qwen3 聊天

仓库还提供了一个完整的桌面 **示例**，它使用上面构建好的 NPU 模型：

- **`app/WinMLChat/`** —— WinUI 3（C# / .NET 10，MVVM）聊天界面，逐 token 流式显示回复。
- **`backend/`** —— FastAPI 服务，提供兼容 OpenAI 的流式 API，底层由
  `winml.modelkit.WinMLAutoModel` 驱动，并采用 **NPU/CPU 混合路由**（短提示词 → 量化的
  NPU 构建；长提示词 → 未量化的 CPU 回退）。


![arch](./imgs/arch.png)

winml-cli 0.1.0 开箱即用无法为 QNN 量化 Qwen3 复合解码器（其校准读取器缺少 `position_ids`
以及 28 层的 past-KV 输入）。该示例用 `backend/winml_npu_patch.py` 从根本上修复此问题：提供
真实的 KV cache 校准数据，并切换为逐通道 **w16a16** 权重且排除 `lm_head`。

完整的配置、运行与安装步骤见 [`app/README.zh.md`](./app/README.zh.md)。
