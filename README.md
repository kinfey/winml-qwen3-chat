# Building Qwen3-0.6B for Windows ML (NPU/QNN) with `winml-cli`

This guide documents an end-to-end workflow using [`winml-cli`](https://microsoft.github.io/winml-cli/) on a
Snapdragon X Elite (ARM64) device: installing the tool, browsing the model catalog, inspecting a model,
building **Qwen3-0.6B** for the NPU, and benchmarking it against the CPU. A complete end-to-end
**example app** that chats with the built model lives in [`app/`](./app/README.md) — see §10 below.

> 中文版本见 [README.zh.md](./README.zh.md)

---

## 1. Prerequisites

| Component       | Requirement                                          |
| --------------- | ---------------------------------------------------- |
| Windows         | Windows 11 24H2 or later (required for NPU support)  |
| Hardware        | Device with CPU, GPU, or NPU                         |
| Python          | 3.11                                                 |
| Package manager | [`uv`](https://github.com/astral-sh/uv)              |
| Version control | `git`                                                |
| .NET (example)  | .NET 10 SDK with the WinUI workload — only for the demo app in `app/` |

Reference device used in this guide:

- **NPU**: Qualcomm Hexagon NPU (Snapdragon X Elite – X1E80100) → `QNNExecutionProvider`
- **GPU**: Qualcomm Adreno X1-85 → `DmlExecutionProvider`
- **CPU**: Snapdragon X 12-core X1E80100 @ 3.40 GHz → `CPUExecutionProvider`

---

## 2. Installation

The official docs install into a `uv`-managed environment. On a machine where `uv pip install` reports
*"No virtual environment found"*, create an explicit virtual environment first.

```powershell
# Install and pin the exact Python version the project requires
uv python install 3.11

# Create a Python 3.11 virtual environment
uv venv --python 3.11 winml-env

# Activate it
.\winml-env\Scripts\activate

# Install winml-cli from PyPI
uv pip install winml-cli

# Verify the CLI is on PATH
winml --version
```

Expected: `winml, version 0.1.0`

> **Note:** Each new shell must re-activate the environment with
> `.\winml-env\Scripts\activate` before running `winml`.

### Verify the installation

```powershell
winml sys
```

Sample output (abbreviated):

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

## 3. Discover models

### Browse the built-in catalog

```powershell
winml catalog
```

Lists **57 validated models** (export → quantize → run on device, with confirmed accuracy).

### Filter the catalog

The two filters are **different**:

| Flag                 | Filters by    | Example values                         |
| -------------------- | ------------- | -------------------------------------- |
| `-t, --model-type`   | Architecture  | `bert`, `roberta`, `vit`               |
| `-k, --task`         | HuggingFace task | `text-classification`, `token-classification` |

```powershell
# By task (NLP examples)
winml catalog -k text-classification     # 4 models
winml catalog -k token-classification    # 4 models

# By architecture
winml catalog -t roberta
```

> **Caveat:** `-t NLP` or `-t text-generation` returns *"No models match the given filters"* —
> `-t` expects an **architecture**, not a task or a category. There is no "NLP" grouping.

### Text-generation & Qwen3 (composite)

The catalog contains no generative LLMs, but the
[supported-models reference](https://microsoft.github.io/winml-cli/latest/reference/supported-models/)
lists `text-generation` → **Qwen3 (composite)**. "Composite" means the model is exported as multiple
ONNX components. Build it via `winml build` against a concrete Qwen3 model ID.

---

## 4. Inspect a model

```powershell
winml inspect -m Qwen/Qwen3-0.6B
```

Key results for `Qwen/Qwen3-0.6B`:

- **Task**: `text-generation` → WinML class `WinMLModelForCausalLM` (composite)
- **Architecture**: `Qwen3ForCausalLM`, 28 layers, hidden size 1024, vocab 151,936
- **Opset**: 17
- **Inputs**: `input_ids`, `attention_mask`, `position_ids` — each `int32 [B, 1024]`
- **Output**: `logits`
- **Cache**: no cached artifacts (export / optimize / quantize / compile all not cached)

---

## 5. Build Qwen3-0.6B for the NPU (QNN)

```powershell
winml build -m Qwen/Qwen3-0.6B -o output\qwen3-0.6b --ep qnn --device npu --compile -v
```

The build runs four stages. Measured timings on the reference device:

| Stage        | Time     | Output artifact                          |
| ------------ | -------- | ---------------------------------------- |
| **Export**   | 133.2 s  | `export.onnx` (2.9 GB)                    |
| **Optimize** | 157.6 s  | `optimized.onnx` (2.9 GB)                 |
| **Quantize** | 227.6 s  | `quantized.onnx` (868 MB), uint8 weight / uint16 activation |
| **Compile**  | 437.8 s  | QNN HTP EPContext (`compiled_qnn.bin`, 913 MB) |
| **Total**    | **1191.5 s (~20 min)** | `model.onnx` + `winml_build_config.json` |

Notable build details:

- Export uses **HTP (Hierarchical Tracing and Projection)**: 4165 ONNX nodes, 100% hierarchy tag coverage.
- Quantization falls back to a **RandomDataset** for calibration because `text-generation`
  is not in the built-in calibration task list (warning is expected and harmless here).
- Compilation produces a **composite** graph (EPContext ×2 + Slice).

### Output directory (`output\qwen3-0.6b\`)

**Final deployable artifacts:**

| File                          | Description                                  |
| ----------------------------- | -------------------------------------------- |
| `model.onnx`                  | Composite entry graph (EPContext)            |
| `compiled_qnn.bin` / `quantized_npu_ctx_qnn.bin` | QNN HTP context binary (913 MB) |
| `winml_build_config.json`     | Build configuration                          |

**Intermediate artifacts (~9 GB, safe to delete to reclaim space):**
`export.onnx.data` (2.9 GB), `optimized.onnx.data` (2.9 GB), `quantized.onnx.data` (866 MB),
and the `onnx__MatMul_*` weight shards.

---

## 6. Benchmark

### NPU (QNN)

Point `winml perf` **directly at the compiled `model.onnx`** and pass an explicit `--task`:

```powershell
winml perf -m output\qwen3-0.6b\model.onnx --task text-generation --ep qnn --device npu --iterations 100 --warmup 10
```

### CPU

The compiled `model.onnx` is a QNN EPContext graph and **cannot run on CPU**. Benchmark the
pre-compile `quantized.onnx` (QDQ) instead:

```powershell
winml perf -m output\qwen3-0.6b\quantized.onnx --task text-generation --ep cpu --device cpu --iterations 50 --warmup 5
```

---

## 7. Results & comparison

Qwen3-0.6B, prefill, sequence length 1024:

| Device   | EP   | Precision | Avg latency | P50      | Throughput   | Std      |
| -------- | ---- | --------- | ----------- | -------- | ------------ | -------- |
| **NPU**  | QNN  | w16a16    | **960.8 ms**  | 960.2 ms | 1.04 samp/s | 3.4 ms   |
| **CPU**  | CPU  | w8a16     | **5793.3 ms** | 5771.9 ms| 0.17 samp/s | 828.3 ms |

**Takeaways:**

- The **NPU is roughly 6× faster** than the CPU for this workload.
- The NPU is also **far more consistent** (std 3.4 ms vs 828 ms).
- Latency above is a single full forward pass (prefill of 1024 tokens, full-vocab logits output).

---

## 8. Notes & caveats

1. **Re-activate the venv** in every new shell: `.\winml-env\Scripts\activate`.
2. **Filter flags differ**: `-t/--model-type` = architecture, `-k/--task` = HuggingFace task.
   There is no "NLP" or "text-generation" model-type.
3. **No generative LLMs in `winml catalog`** — the 57 validated models are discriminative/encoder
   tasks. Qwen3 is built on demand via `winml build`.
4. **Benchmarking a composite model**: target the `model.onnx` file directly and add
   `--task text-generation`. Pointing `-m` at the build *directory* makes the tool try to reload
   HuggingFace weights and fails with *"no file named pytorch_model.bin / model.safetensors ..."*.
5. **CPU vs NPU artifacts**: a QNN-compiled `model.onnx` only runs on the NPU; use the pre-compile
   `quantized.onnx` for CPU benchmarking.
6. **Quantization calibration**: `text-generation` is not in the built-in calibration task list, so
   the tool falls back to a RandomDataset — expected, and fine for a latency benchmark.
7. **Operator-level profiling (`--op-tracing`) is not available** in winml-cli 0.1.0. The option is
   `hidden=True  # Not ready` in the source, and its availability check
   `"QNNExecutionProvider" in ort.get_available_providers()` is always `False` under
   `onnxruntime-windowsml` (the QNN EP is registered dynamically by the WinML runtime and does not
   appear in the static provider list). Installing `onnxruntime-qnn` does not help: it ships as a
   separate `onnxruntime_qnn` path-helper module, not as a replacement `onnxruntime`.

---

## 9. Command reference (quick recap)

```powershell
# Install
uv python install 3.11
uv venv --python 3.11 winml-env
.\winml-env\Scripts\activate
uv pip install winml-cli

# Verify
winml --version
winml sys

# Discover
winml catalog
winml catalog -k text-classification
winml catalog -k token-classification

# Inspect
winml inspect -m Qwen/Qwen3-0.6B

# Build (NPU / QNN)
winml build -m Qwen/Qwen3-0.6B -o output\qwen3-0.6b --ep qnn --device npu --compile -v

# Benchmark
winml perf -m output\qwen3-0.6b\model.onnx     --task text-generation --ep qnn --device npu --iterations 100 --warmup 10
winml perf -m output\qwen3-0.6b\quantized.onnx --task text-generation --ep cpu --device cpu --iterations 50  --warmup 5
```

---

## 10. Example app: WinML Qwen3 Chat

The repository also ships a complete desktop **example** that consumes the NPU build produced above:

- **`app/WinMLChat/`** — a WinUI 3 (C# / .NET 10, MVVM) chat UI that streams replies token-by-token.
- **`backend/`** — a FastAPI server exposing an OpenAI-compatible streaming API, backed by
  `winml.modelkit.WinMLAutoModel` with **hybrid NPU/CPU routing** (short prompts → quantized NPU
  build; long prompts → unquantized CPU fallback).

![arch](./imgs/arch.png)

winml-cli 0.1.0 cannot quantize the Qwen3 composite decoder for QNN out of the box (its calibration
reader omits `position_ids` and the 28 layers' past-KV inputs). The example fixes this at the root
with `backend/winml_npu_patch.py`, which supplies real KV-cache calibration feeds and switches to
per-channel **w16a16** weights with `lm_head` excluded.

Full setup, run, and install steps are in [`app/README.md`](./app/README.md).
