# WinML Qwen3 聊天 — WinUI 3 桌面应用

一个本地聊天应用，通过
[winml-cli Python API](https://microsoft.github.io/winml-cli/latest/reference/python-api/)
运行 **Qwen/Qwen3-0.6B**。

- **前端：** WinUI 3（C# / .NET 10，MVVM）—— 原生 Windows 桌面聊天界面。发送
  **单轮** 请求（仅系统提示 + 当前问题），并将 **流式** 回复逐 token 渲染。
- **后端：** Python FastAPI 服务，提供 **兼容 OpenAI** 的流式 API，底层由
  `winml.modelkit.WinMLAutoModel` 驱动，并采用 **NPU/CPU 混合路由**（短提示词 →
  量化的 NPU 构建；长提示词 → 未量化的 CPU 回退）。


![arch](../imgs/arch.png)

为什么是两个进程？winml-cli 推理 **仅支持 Python**，因此 C# 界面通过一个轻量级的
本地 Python 服务通信，而不是在进程内直接加载模型。

---

## ✅ 运行在 NPU（QNN）上

Qwen3 **复合（composite）** 解码器（prefill + 带 KV cache 的生成）通过 Windows ML 的
**QNN** 执行提供器以 **w16a16**（16 位权重 + 激活）量化在 **NPU** 上构建并运行。
短提示词跑在快速的 NPU 模型上；较长的对话会自动回退到未量化、任意长度都正确的 **CPU**
构建（见下文 *NPU/CPU 混合路由*）。

**winml-cli 0.1.0 开箱即用无法在 NPU 上构建该模型。** 其 QNN 量化校准读取器只提供
`input_ids` + `attention_mask`，而导出的 Qwen3 解码器 ONNX 还需要 `position_ids`
以及全部 28 层的 past-KV 输入，导致校准失败：

```
RuntimeError: Quantization failed: ... Required inputs
(['position_ids', 'past_0_key', 'past_0_value', ... 'past_27_value'])
are missing from input feed (['input_ids', 'attention_mask'])
```

`backend/winml_npu_patch.py` 在 **不修改 site-packages** 的前提下从 **根本原因**
修复该问题，分三部分：

1. **真实校准数据。** 先用 **CPU** 一次性构建 *相同* 的浮点图，对若干提示词运行
   —— **每条都用 app 实际发送的同一个系统提示词包裹**（`APP_SYSTEM_PROMPT`），并且
   **包含多轮对话** —— 并捕获每个子模型 ONNX 会话实际收到的输入 —— 包括 **已填充的
   KV cache** —— 作为校准数据回放（`ensure_calibration_feeds`，对
   `DatasetCalibrationReader.get_next` 打猴子补丁）。若改为给 KV cache 喂 **全零**，
   构建虽能成功，但会把 `past_*` 的量化范围塌缩为约 `[0, 0]`，运行时真实 KV 值饱和，
   模型输出乱码。真实数据让量化范围具有代表性、输出连贯。**捕获时必须带上 app 的系统
   提示词**；**包含多轮样本同样关键**：若只用单轮校准，量化模型对第一个问题还连贯，
   但到 **第二个** 问题就会退化（泄漏 `<think>`、重复 `\n`），因为前一条 assistant
   轮会把 prefill 推进到单轮校准从未覆盖的更长上下文激活范围。校准数据用蓄水池采样
   直接写盘（内存中一次只保留一条），使更大的多轮数据集不会耗尽内存；压缩存放于
   `backend/calib_feeds/`（KV 用 fp16；右对齐的 cache 大部分为零，约 7 GB → 数十 MB）。
2. **缩小静态 cache。** `shape_config={"max_cache_len": 2048}` 把每个 KV 张量从
   ~168 MB 缩到 ~8 MB，使校准可行。这也将模型上下文窗口（提示词 + 生成 token）
   上限设为 2048。
3. **逐通道、percentile 校准的 16 位权重，并排除 `lm_head`。** winml-cli 默认的 NPU
   量化对权重使用 *逐张量（per-tensor）* `uint8` + `minmax` 校准。在 LLM 上，少数离群
   权重通道会撑爆逐张量范围、摧毁 8 位精度，即使模型在 CPU 上正确也会输出重复/乱码。
   补丁切换为 **逐通道（per-channel）** 量化（`QUANT_PER_CHANNEL`）、**percentile**
   校准（`QUANT_CALIBRATION_METHOD`）、**16 位权重**（`QUANT_WEIGHT_TYPE = "int16"` →
   w16a16，近乎无损），并 **排除输出投影**（`QUANT_EXCLUDE_NODES =
   ["/model/lm_head/MatMul"]`）—— 量化 `lm_head` 会扭曲 logits，足以把首个 token 翻成
   EOS/"."（出现空的 `.` 回复）。由于构建会用 `copy.deepcopy` 克隆注册表里的量化配置
   （绕过 `__init__`），补丁改为包装 `generate_hf_build_config` 并修改 *已解析* 的配置
   对象 —— 这个对象同时用于计算缓存键，所以修改它会正确触发重新量化/重新编译。

### NPU/CPU 混合路由

即便用了 w16a16 与良好校准，量化后的 0.6B 仍会随上下文增长而退化：短提示词与两轮对话
在 NPU 上连贯，但更长的多轮上下文会塌缩为重复/语无伦次（同一张图的 **CPU** 构建在任意
长度都正确）。因此 `backend/qwen_engine.py` 同时加载 **两个** 构建，并按提示词长度路由：

- 提示词 ≤ `NPU_PROMPT_TOKEN_LIMIT`（56 token）→ **NPU**（快，约 10 秒）；
- 更长 → **CPU** 回退（正确，但较慢 —— 数十秒）。

NPU 模型先加载，让 API 快速就绪；CPU 构建在后台线程加载，在其就绪前，长提示词会透明地
使用 NPU 模型。`/v1/health` 会报告 `cpu_fallback_ready`。把 `device` 设为 `"cpu"` 可让
全部请求都在未量化的 CPU 构建上运行。

此外还应用了一个小的 **`min_new_tokens` 下限**（默认 8）：Qwen3 的
`enable_thinking=False` 模板会注入一个空的 `<think></think>` 块，之后这个小模型有时会
立即输出 `<|im_end|>` —— 即空回复（在全精度 CPU 构建上也能复现）。该下限保证给出真实
答案，而不是空白轮次。

> **质量说明。** Qwen3-0.6B 是小模型。在 NPU 上（w16a16）对短提示词与两轮对话能给出
> 连贯、切题的回复；**CPU 回退** 让更长的对话保持正确。即便如此，到 3 轮以上时这个
> 0.6B 仍可能产生幻觉或漂移 —— 这是 **模型本身** 的限制（在全精度 CPU 构建上也会发生），
> 并非量化所致。该模型在较高温度下采样会变得不稳定，因此后端、API 与 app 的默认
> **温度均为 0.3**（配合 `repetition_penalty=1.1`）—— 低温度是获得干净输出的最关键
> 因素。建议把 `max_tokens` 设得适中以获得最佳体验。

若想只在 CPU 上运行（fp32，更慢但任意长度保真度更高），把 `QwenEngine`
（`backend/qwen_engine.py` / `backend/server.py`）的 `device` 改为 `"cpu"` ——
这只会加载未量化的 CPU 构建并完全跳过量化。

---

## 前置条件

- 已安装 `winml-cli` 的 `winml-env` 虚拟环境
  （见仓库根目录 `README.md`）。
- **.NET 10 SDK** 及 WinUI 工作负载（`Microsoft.WindowsAppSDK`）。
- Windows 11（ARM64 或 x64）。

---

## 1. 启动后端

推荐使用启动脚本，它会激活 `winml-env`，按需安装 `fastapi` + `uvicorn`，并在
`http://127.0.0.1:8000` 启动服务：

```powershell
cd C:\Users\<你>\Desktop\Dev\WinML\winmldev\backend
.\run.ps1
```

如果你想直接运行 `server.py`，**请先激活 `winml-env` 虚拟环境** —— 否则会使用全局
Python，导入时报错 `ModuleNotFoundError: No module named 'winml'`：

```powershell
cd C:\Users\<你>\Desktop\Dev\WinML\winmldev
.\winml-env\Scripts\activate          # 提示符显示 (winml-env)
cd backend
python server.py
```

> 每个新开的终端都必须先重新激活 `winml-env` 再启动后端。可用
> `python -c "import winml"` 验证当前解释器是该虚拟环境（无报错即正确）。

**首次运行会构建 NPU 模型**。这是一次性的多阶段过程：先做一次 CPU 校准数据捕获
构建（约 7–10 分钟），再对每个子模型做导出 + QNN 量化 + 编译（**总计约 35–45 分钟**）。
之后运行会从缓存的 QNN 上下文二进制加载（约 1–2 分钟）。用以下命令观察就绪状态：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/v1/health
# { "status": "loading", ... }  ->  { "status": "ready", "device": "npu", ... }
```

### API 端点

| 方法 | 路径                   | 说明                                   |
| ---- | ---------------------- | -------------------------------------- |
| GET  | `/v1/health`           | 就绪状态 + 设备/EP                     |
| GET  | `/v1/models`           | OpenAI 风格的模型列表                  |
| POST | `/v1/chat/completions` | 聊天补全（`"stream": true` = SSE）     |

当 `status` 为 `ready` 后快速测试：

```powershell
$body = '{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":16,"temperature":0}'
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/chat/completions -Method Post -Body $body -ContentType "application/json"
```

---

## 2. 构建并运行 WinUI 应用

```powershell
cd C:\Users\<你>\Desktop\Dev\WinML\winmldev\app\WinMLChat
dotnet build -c Debug -p:Platform=ARM64      # 或 -p:Platform=x64
dotnet run -c Debug -p:Platform=ARM64
```

应用会轮询 `/v1/health`；当模型就绪时状态圆点变为 **绿色**。
输入消息并按 **Enter** 发送（**Shift+Enter** 换行）。token 会流式
显示在助手气泡中；按 **Stop** 可取消生成。每条提问都以 **单轮** 请求发送
（不带历史上下文），因此各问题相互独立作答。

> 在网络较慢时，首次还原 Windows App SDK 的 NuGet 包可能耗时较长。
> 包缓存后，构建本身很快。

### 安装到本机（可选）

把 **Release** 构建注册为本机开始菜单中的真实应用（从松散文件做开发安装 —— 无需签名
证书）：

```powershell
cd C:\Users\<你>\Desktop\Dev\WinML\winmldev\app\WinMLChat
dotnet build -c Release -p:Platform=ARM64
$rel = "bin\ARM64\Release\net10.0-windows10.0.26100.0\win-arm64"
Add-AppxPackage -Register "$rel\AppxManifest.xml"
```

之后应用会以 **WinMLChat** 出现在开始菜单中。重新构建 Release 并再次运行
`Add-AppxPackage -Register` 即可就地更新已安装的应用。

> **回环豁免（必需）。** 从开始菜单启动的打包应用运行在 **AppContainer** 沙箱里，
> Windows 默认禁止其连接 `127.0.0.1`。没有豁免时，即使后端已就绪，应用也会卡在
> *"Waiting for backend at http://127.0.0.1:8000 …"*。（`dotnet run` 调试版能工作，
> 是因为调试器会自动添加豁免。）为该包标识注册一次即可 —— 仅在卸载重装或包标识改变
> 时才需重新执行：
>
> ```powershell
> $pfn = (Get-AppxPackage 8AC01F4E-1C74-4751-88A4-69690ECFBB4A).PackageFamilyName
> CheckNetIsolation LoopbackExempt -a -n=$pfn
> ```
>
> 之后请重启应用以使豁免生效。

---

## 项目结构

```
backend/
  qwen_engine.py      # QwenEngine：NPU/CPU 混合路由，流式 generate
  winml_npu_patch.py  # NPU QNN 量化修复（w16a16、多轮校准、排除 lm_head）
  calib_feeds/        # 捕获的校准数据（压缩 .npz）
  server.py           # FastAPI 兼容 OpenAI 的服务（后台加载模型）
  requirements.txt    # fastapi, uvicorn
  run.ps1             # 激活虚拟环境 + 启动服务

app/WinMLChat/
  Models/ChatMessage.cs            # 可观察的聊天消息
  Services/ChatClient.cs           # SSE 流式客户端 + BackendParams（参数对齐）
  Selectors/MessageTemplateSelector.cs
  Converters/ValueConverters.cs    # bool->Visibility、ready->Brush
  ViewModels/MainPageViewModel.cs  # 单轮发送/取消/清除、流式、健康轮询
  MainPage.xaml(.cs)               # 聊天界面 + Enter 发送 + 自动滚动
```

---

## 注意事项与提示

- 短提示词运行在 **NPU**（QNN EP，**w16a16**，逐通道权重，排除 `lm_head`）；较长的
  对话会自动回退到 **CPU** 构建（混合路由，阈值 `NPU_PROMPT_TOKEN_LIMIT`）。把
  `max_tokens` 设得适中可获得更快、更可读的回复（见上文质量说明）。
- 默认采样为 **温度 0.3 / top_p 0.8 / `repetition_penalty` 1.1 / max_tokens 256**，
  并带一个 **`min_new_tokens` 下限**，使模型不会返回空白轮次。app 会 **显式发送** 这些
  参数（见 `Services/ChatClient.cs` 中的 `BackendParams`），与后端默认值
  （`backend/server.py` + `backend/qwen_engine.py`）保持一致，从而让 app 与 API 产生
  相同的输出。在该量化模型上调高温度可能重新引入乱码/重复输出。
- 静态 KV cache 上限为 **2048** token（提示词 + 生成），由 NPU 构建决定。
- 复合模型使用单一静态 KV cache，因此引擎用锁 **串行化** 请求 —— 同一时刻
  只进行一次生成。
- `enable_thinking` 默认 **关闭**（Qwen3 的"思考"模式会增加延迟）。
- 后端仅绑定 `127.0.0.1`，不会暴露到网络。
