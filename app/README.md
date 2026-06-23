# WinML Qwen3 Chat — WinUI 3 Desktop App

A local chat application for **Qwen/Qwen3-0.6B** running through the
[winml-cli Python API](https://microsoft.github.io/winml-cli/latest/reference/python-api/).

- **Frontend:** WinUI 3 (C# / .NET 10, MVVM) — native Windows desktop chat UI.
  Sends **single-turn** requests (system prompt + current question only) and
  renders the **streamed** reply token-by-token.
- **Backend:** Python FastAPI server exposing an **OpenAI-compatible** streaming API,
  backed by `winml.modelkit.WinMLAutoModel` with **hybrid NPU/CPU routing** (short
  prompts → quantized NPU build; long prompts → unquantized CPU fallback).


![arch](../imgs/arch.png)

Why two processes? winml-cli inference is **Python-only**, so the C# UI talks to a
thin local Python server instead of loading the model in-process.

---

## ✅ Runs on the NPU (QNN)

The Qwen3 **composite** decoder (prefill + generation with KV cache) builds and runs
on the **NPU** via the Windows ML **QNN** execution provider, quantized to **w16a16**
(16-bit weights + activations). Short prompts run on the fast NPU model; longer
conversations automatically fall back to an unquantized **CPU** build that stays
correct at any length (see *Hybrid NPU/CPU routing* below).

**winml-cli 0.1.0 cannot build this model on the NPU out of the box.** Its QNN
quantization calibration reader only feeds `input_ids` + `attention_mask`, while the
exported Qwen3 decoder ONNX also requires `position_ids` and all 28 layers' past-KV
inputs, so calibration fails with:

```
RuntimeError: Quantization failed: ... Required inputs
(['position_ids', 'past_0_key', 'past_0_value', ... 'past_27_value'])
are missing from input feed (['input_ids', 'attention_mask'])
```

`backend/winml_npu_patch.py` fixes this at the **root cause** without modifying
site-packages, in two parts:

1. **Real calibration feeds.** A one-time **CPU** build of the *same* float graph is
   run on a handful of prompts — **each wrapped with the exact system prompt the app
   sends** (`APP_SYSTEM_PROMPT`) and including **multi-turn conversations** — and the
   exact inputs each sub-model's ONNX session receives — including a **populated KV
   cache** — are captured and replayed as calibration data (`ensure_calibration_feeds`,
   monkeypatch of `DatasetCalibrationReader.get_next`). Feeding **zeros** for the KV
   cache instead makes the build succeed but collapses the `past_*` quantization range
   to ~`[0, 0]`, so real KV values saturate at runtime and the model emits gibberish.
   Real feeds keep the ranges representative and the output coherent. Capturing them
   **with the app's system prompt** is essential, and including **multi-turn samples**
   matters too: with a single-turn-only calibration the quantized model stays coherent
   for the first question but degenerates (`<think>` leaks, repeated `\n`) on the
   *second* one, because a prior assistant turn pushes the prefill into a longer-context
   activation range the single-turn calibration never covered. Feeds are reservoir-
   sampled straight to disk (one feed in memory at a time) so the larger multi-turn set
   doesn't exhaust RAM, and stored compressed in `backend/calib_feeds/` (KV as fp16; the
   right-aligned cache is mostly zeros, compressing ~7 GB → tens of MB).
2. **Reduced static cache.** `shape_config={"max_cache_len": 2048}` shrinks each KV
   tensor from ~168 MB to ~8 MB so calibration is tractable. This also caps the model's
   context window (prompt + generated tokens) at 2048.
3. **Per-channel, percentile-calibrated, 16-bit weights with `lm_head` excluded.**
   winml-cli's default NPU quantization uses *per-tensor* `uint8` weights with `minmax`
   calibration. On an LLM a few outlier weight channels blow up the per-tensor range and
   destroy 8-bit precision, producing repeated/garbled tokens even on CPU-correct models.
   The patch switches to **per-channel** quantization (`QUANT_PER_CHANNEL`), **percentile**
   calibration (`QUANT_CALIBRATION_METHOD`), **16-bit weights** (`QUANT_WEIGHT_TYPE =
   "int16"` → w16a16, near-lossless), and **excludes the output projection**
   (`QUANT_EXCLUDE_NODES = ["/model/lm_head/MatMul"]`) since quantizing `lm_head` distorts
   the logits enough to flip the first token to EOS/"." (empty `.` replies). Because the
   build clones the registry's quant config with `copy.deepcopy` (bypassing `__init__`),
   the patch wraps `generate_hf_build_config` and edits the *resolved* config object —
   this same object is hashed into the cache key, so changing it correctly triggers a
   requantize/recompile.

### Hybrid NPU/CPU routing

Even at w16a16 with good calibration, the quantized 0.6B degrades as context grows:
short prompts and two-turn chats are coherent on the NPU, but longer multi-turn
contexts collapse into repetition / word-salad (the **CPU** build of the same graph is
correct at every length). `backend/qwen_engine.py` therefore loads **both** builds and
routes each request by prompt length:

- prompt ≤ `NPU_PROMPT_TOKEN_LIMIT` (56 tokens) → **NPU** (fast, ~10 s),
- longer → **CPU** fallback (correct, but slower — tens of seconds).

The NPU model loads first so the API is ready quickly; the CPU build loads in a
background thread, and until it's ready long prompts transparently use the NPU model.
`/v1/health` reports `cpu_fallback_ready`. Set `device="cpu"` to run everything on the
unquantized CPU build.

A small **`min_new_tokens` floor** (default 8) is also applied: Qwen3's
`enable_thinking=False` template injects an empty `<think></think>` block, after which
this small model sometimes emits `<|im_end|>` immediately — a blank reply (reproducible
even on the full-precision CPU build). The floor guarantees a real answer instead of an
empty turn.

> **Quality note.** Qwen3-0.6B is a small model. On the NPU (w16a16) it gives coherent,
> on-topic replies for short prompts and two-turn chats; the **CPU fallback** keeps longer
> conversations correct. Even so, at 3+ turns this 0.6B can hallucinate or drift —
> that's a limit of the model itself (it happens on the full-precision CPU build too),
> not of the quantization. Sampling becomes unstable at higher temperatures on this
> model, so the default **temperature is 0.3** (with `repetition_penalty=1.1`) across the
> backend, the API, and the app — low temperature is the single biggest factor for clean
> output. Keep `max_tokens` modest for the best experience.

To run on CPU only (fp32, slower but higher fidelity at every length), set `device="cpu"`
in `QwenEngine` (`backend/qwen_engine.py` / `backend/server.py`) — this loads only the
unquantized CPU build and skips quantization entirely.

---

## Prerequisites

- The `winml-env` virtual environment with `winml-cli` installed
  (see the repository root `README.md`).
- **.NET 10 SDK** with WinUI workload (`Microsoft.WindowsAppSDK`).
- Windows 11 (ARM64 or x64).

---

## 1. Start the backend

The recommended way is the launcher script, which activates `winml-env`, installs
`fastapi` + `uvicorn` if needed, and starts the server at `http://127.0.0.1:8000`:

```powershell
cd C:\Users\<you>\Desktop\Dev\WinML\winmldev\backend
.\run.ps1
```

If you prefer to run `server.py` directly, **activate the `winml-env` virtual
environment first** — otherwise the global Python is used and the import fails with
`ModuleNotFoundError: No module named 'winml'`:

```powershell
cd C:\Users\<you>\Desktop\Dev\WinML\winmldev
.\winml-env\Scripts\activate          # prompt shows (winml-env)
cd backend
python server.py
```

> Every new shell must re-activate `winml-env` before running the backend. Verify the
> active interpreter is the venv with `python -c "import winml"` (no error = good).

The **first run builds the NPU model**. This is a one-time, multi-stage process:
a CPU capture build for calibration data (~7–10 min), then per sub-model export +
QNN quantize + compile (**~35–45 min total**). Subsequent runs load the cached QNN
context binaries in ~1–2 min. Watch readiness with:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/v1/health
# { "status": "loading", ... }  ->  { "status": "ready", "device": "npu", ... }
```

### API endpoints

| Method | Path                   | Description                              |
| ------ | ---------------------- | ---------------------------------------- |
| GET    | `/v1/health`           | Readiness + device/EP                    |
| GET    | `/v1/models`           | OpenAI-style model list                  |
| POST   | `/v1/chat/completions` | Chat completion (`"stream": true` = SSE) |

Quick test once `status` is `ready`:

```powershell
$body = '{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":16,"temperature":0}'
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/chat/completions -Method Post -Body $body -ContentType "application/json"
```

---

## 2. Build & run the WinUI app

```powershell
cd C:\Users\<you>\Desktop\Dev\WinML\winmldev\app\WinMLChat
dotnet build -c Debug -p:Platform=ARM64      # or -p:Platform=x64
dotnet run -c Debug -p:Platform=ARM64
```

The app polls `/v1/health`; the status dot turns **green** when the model is ready.
Type a message and press **Enter** to send (**Shift+Enter** for a newline). Tokens
stream into the assistant bubble; press **Stop** to cancel a generation. Each prompt
is sent as a **single-turn** request (no prior history), so questions are answered
independently.

> First-time NuGet restore of the Windows App SDK can take a long time on a slow
> connection. The build itself is fast once packages are cached.

### Install locally (optional)

To register a **Release** build as a real Start-menu app on this machine (a dev
install from loose files — no signing certificate required):

```powershell
cd C:\Users\<you>\Desktop\Dev\WinML\winmldev\app\WinMLChat
dotnet build -c Release -p:Platform=ARM64
$rel = "bin\ARM64\Release\net10.0-windows10.0.26100.0\win-arm64"
Add-AppxPackage -Register "$rel\AppxManifest.xml"
```

The app then appears in the Start menu as **WinMLChat**. Rebuild Release and re-run
`Add-AppxPackage -Register` to update the installed app in place.

> **Loopback exemption (required).** A packaged app launched from the Start menu runs
> in an **AppContainer** sandbox, which Windows blocks from connecting to `127.0.0.1`
> by default. Without an exemption the app hangs on *"Waiting for backend at
> http://127.0.0.1:8000 …"* even though the server is ready. (`dotnet run` debug builds
> work because the debugger adds the exemption automatically.) Register it once for the
> package family — re-run only if you uninstall/reinstall or the package identity changes:
>
> ```powershell
> $pfn = (Get-AppxPackage 8AC01F4E-1C74-4751-88A4-69690ECFBB4A).PackageFamilyName
> CheckNetIsolation LoopbackExempt -a -n=$pfn
> ```
>
> Restart the app afterwards so the exemption takes effect.

---

## Project layout

```
backend/
  qwen_engine.py      # QwenEngine: hybrid NPU/CPU routing, streaming generate
  winml_npu_patch.py  # NPU QNN quant fix (w16a16, multi-turn calibration, lm_head excl.)
  calib_feeds/        # captured calibration feeds (compressed .npz)
  server.py           # FastAPI OpenAI-compatible server (background model load)
  requirements.txt    # fastapi, uvicorn
  run.ps1             # activate venv + launch server

app/WinMLChat/
  Models/ChatMessage.cs            # observable chat message
  Services/ChatClient.cs           # SSE streaming client + BackendParams (lockstep)
  Selectors/MessageTemplateSelector.cs
  Converters/ValueConverters.cs    # bool->Visibility, ready->Brush
  ViewModels/MainPageViewModel.cs  # single-turn send/cancel/clear, streaming, health poll
  MainPage.xaml(.cs)               # chat UI + Enter-to-send + auto-scroll
```

---

## Notes & tips

- Short prompts run on the **NPU** (QNN EP, **w16a16**, per-channel weights, `lm_head`
  excluded); longer conversations fall back to the **CPU** build automatically (hybrid
  routing, threshold `NPU_PROMPT_TOKEN_LIMIT`). Keep `max_tokens` modest for snappy,
  readable replies (see the quality note above).
- Default sampling is **temperature 0.3 / top_p 0.8 / `repetition_penalty` 1.1 /
  max_tokens 256**, plus a **`min_new_tokens` floor** so the model never returns a
  blank turn. The app sends these parameters **explicitly** (see `BackendParams` in
  `Services/ChatClient.cs`), kept in lockstep with the backend defaults
  (`backend/server.py` + `backend/qwen_engine.py`) so the app and the API produce
  identical output. Raising the temperature on this quantized model can reintroduce
  garbled/repeated output.
- The static KV cache is capped at **2048** tokens (prompt + generation) by the NPU build.
- The composite model uses a single static KV cache, so the engine **serializes**
  requests with a lock — one generation at a time.
- `enable_thinking` is **off** by default (Qwen3 "thinking" mode adds latency).
- The backend binds to `127.0.0.1` only; it is not exposed on the network.
