"""Runtime fix for the winml-cli 0.1.0 NPU/QNN composite quantization bug.

Background
----------
Building the Qwen3 *composite* decoder on the NPU requires QNN quantization,
which runs an ONNX Runtime calibration pass over a small dataset. winml-cli's
``DatasetCalibrationReader`` only emits the inputs a tokenizer naturally
produces (``input_ids`` + ``attention_mask``). The exported Qwen3 decoder
ONNX, however, also requires ``position_ids`` and the full KV cache
(``past_<i>_key`` / ``past_<i>_value`` for all 28 layers), and expects
``attention_mask`` to span the *cache* length, not the prompt length.

Because those inputs are never synthesized, calibration ``session.run`` fails::

    Required inputs (['position_ids', 'past_0_key', ... ]) are missing from
    input feed (['input_ids', 'attention_mask']).

and the whole ``device="npu"`` build aborts.

Fix
---
We monkeypatch ``DatasetCalibrationReader.get_next`` so each calibration sample
is a **real, in-distribution feed** for the sub-model being quantized.

Naive synthesis (zeros for the KV cache) makes the build *succeed* but produces
gibberish: the generation sub-model's ``past_*`` inputs get a quantization range
derived entirely from zeros, so at runtime the real (non-zero) KV values
saturate and are destroyed. To avoid this we pre-capture genuine feeds from a
**CPU** build of the very same graph (``ensure_calibration_feeds``) — the CPU
path is unquantized, fast, and numerically identical to the float export — and
replay those captured feeds (which contain populated KV at realistic
magnitudes) during NPU calibration.

Captured feeds are stored compressed next to this module (KV as fp16; the cache
is right-aligned and mostly zero, so it compresses from ~7 GB down to tens of
MB). If captures are unavailable we fall back to shape-correct synthetic inputs
(right-aligned attention mask, zero KV) so the build still completes.

The patch only touches in-memory classes; site-packages are never modified.
"""

from __future__ import annotations

import logging
import os
import glob
import random

import numpy as np

logger = logging.getLogger(__name__)

_PATCHED = False
_QUANT_PATCHED = False

# Per-channel weight quantization for the NPU (QNN) build.
#
# winml-cli's default quant config uses *per-tensor* uint8 weights. For a
# decoder-only LLM a few outlier channels per weight matrix blow up the
# per-tensor min/max range, so every other channel is quantized with a coarse
# step and the 8-bit weights are effectively destroyed -- at runtime the model
# emits duplicated / repeated tokens ("Okay,, ... I I can can't't ..."). Moving
# to *per-channel* (per output-channel) weight quantization keeps each channel's
# own range, which restores generation quality while leaving the (already 16-bit)
# activation and KV-cache calibration untouched.
QUANT_PER_CHANNEL = True

# Calibration method for activation/KV ranges. ``minmax`` lets a few outlier
# activations stretch the (16-bit) range, leaving the tail of generation noisy;
# ``percentile`` clips those outliers (ORT default 99.999th percentile),
# stabilising single-turn output. Calibration METHOD alone is not enough,
# though: the ranges are only valid for the activation distribution they were
# calibrated on. The bigger lever is the calibration *distribution* — see
# ``ensure_calibration_feeds`` below, which now includes multi-turn
# conversations so the longer-context (second-question) ranges are covered too.
QUANT_CALIBRATION_METHOD = "percentile"

# Weight quantization precision for the NPU build. winml-cli's NPU auto-precision
# picks w8a16 (uint8 weights / uint16 activations). On this 0.6B model the 8-bit
# weights -- even per-channel with lm_head excluded -- still accumulate enough
# error across 28 layers that, for some prompts (e.g. "what is your name?"), the
# greedy argmax flips to the EOS / "." token and the model returns an empty ".".
# Switching weights to 16-bit (w16a16) is near-lossless and fixes these prompt-
# specific collapses; the README perf table confirms QNN HTP runs w16a16 on this
# NPU. "int16" is winml-cli's 16-bit weight type (activations stay "uint16").
QUANT_WEIGHT_TYPE = "int16"

# Keep the output projection (lm_head) in full precision. lm_head is the most
# sensitivity-critical layer: quantizing its weights to int8 distorts the logits
# just enough that, for many prompts, the very first sampled/greedy token becomes
# the EOS (or a degenerate ".") token -- the model "answers" with an empty "."
# while still working for a few lucky prompts like "hi". Excluding this single
# MatMul from quantization restores correct token selection across prompts at a
# negligible size/latency cost (one [1024 x 151936] matmul stays fp). The node is
# named "/model/lm_head/MatMul" in both the prefill (feat_) and gen (txt2txt_)
# sub-models of the Qwen3 composite export.
QUANT_EXCLUDE_NODES = ["/model/lm_head/MatMul"]

CALIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_feeds")

# System prompt the WinMLChat app always prepends to every conversation
# (see app/WinMLChat/ViewModels/MainPageViewModel.cs: SystemPrompt). Calibration
# feeds MUST be captured with this same prefix: the quantized ranges are only
# valid for the activation distribution they were calibrated on, and a model
# calibrated on bare user prompts degenerates (think-tag leaks, "and and and"
# repetition) the moment the app sends a system-prefixed chat.
APP_SYSTEM_PROMPT = "You are a helpful assistant running locally on a Windows ML NPU."

# Loaded-and-cached pools of captured feeds, keyed by sub-model kind.
_POOLS: dict[str, list[dict[str, np.ndarray]]] = {}


# --------------------------------------------------------------------------- #
# Shape / synthetic helpers
# --------------------------------------------------------------------------- #
def _concrete_shape(shape) -> list[int]:
    """Turn an io_config shape (may contain dynamic dims) into concrete ints."""
    return [d if isinstance(d, int) and d > 0 else 1 for d in shape]


def _num_new_tokens(io_config: dict) -> int:
    spec = io_config.get("input_ids") if io_config else None
    if spec is not None:
        shape = _concrete_shape(spec.get("shape", []))
        if shape:
            return shape[-1]
    return 1


def _synthesize(name: str, shape: list[int], dtype, num_new_tokens: int) -> np.ndarray:
    """Shape-correct fallback input mirroring WinMLSlidingWindowCache semantics."""
    if name == "position_ids":
        arr = np.arange(shape[-1], dtype=np.int64).reshape(shape)
    elif name == "attention_mask":
        cache_len = shape[-1]
        arr = np.zeros(shape, dtype=np.int64)
        n = max(1, min(num_new_tokens, cache_len))
        arr[..., cache_len - n:] = 1
    elif name == "input_ids":
        arr = np.zeros(shape, dtype=np.int64)
    else:
        arr = np.zeros(shape, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=dtype)


def _complete_feed_synthetic(result, io_config) -> dict:
    """Fill an existing sample's missing/mis-shaped inputs (no captures)."""
    num_new = _num_new_tokens(io_config)
    completed: dict[str, np.ndarray] = {}
    for name, spec in io_config.items():
        shape = _concrete_shape(spec.get("shape", []))
        dtype = spec.get("dtype")
        existing = result.get(name) if result else None
        if existing is not None and name != "attention_mask" and list(existing.shape) == shape:
            if dtype is not None and existing.dtype != dtype:
                existing = np.ascontiguousarray(existing, dtype=dtype)
            completed[name] = existing
            continue
        if name == "input_ids" and existing is not None and existing.size > 0:
            flat = np.asarray(existing).reshape(-1)
            target = int(np.prod(shape))
            flat = flat[:target] if flat.size >= target else np.pad(flat, (0, target - flat.size))
            completed[name] = np.ascontiguousarray(flat.reshape(shape), dtype=dtype or flat.dtype)
            continue
        completed[name] = _synthesize(name, shape, dtype, num_new)
    return completed


# --------------------------------------------------------------------------- #
# Captured-feed replay
# --------------------------------------------------------------------------- #
def _load_pool(kind: str) -> list[dict[str, np.ndarray]]:
    """Load captured feeds (``prefill`` or ``gen``) from disk, cached."""
    if kind in _POOLS:
        return _POOLS[kind]
    pool: list[dict[str, np.ndarray]] = []
    for path in sorted(glob.glob(os.path.join(CALIB_DIR, f"{kind}_*.npz"))):
        data = np.load(path)
        feed = {}
        for name in data.files:
            arr = data[name]
            if arr.dtype == np.float16:  # KV stored as fp16 -> back to fp32
                arr = arr.astype(np.float32)
            feed[name] = arr
        pool.append(feed)
    _POOLS[kind] = pool
    if pool:
        logger.info("Loaded %d captured '%s' calibration feeds.", len(pool), kind)
    return pool


def _kind_for(io_config: dict) -> str:
    """Sub-model kind from io_config: prefill (seq>1) vs gen (seq==1)."""
    spec = io_config.get("input_ids") if io_config else None
    if spec is not None:
        shape = spec.get("shape", [])
        if shape and isinstance(shape[-1], int) and shape[-1] > 1:
            return "prefill"
    return "gen"


def _cast_to_io(feed: dict, io_config: dict) -> dict[str, np.ndarray]:
    """Align a captured feed to the graph's expected names/shapes/dtypes."""
    out: dict[str, np.ndarray] = {}
    num_new = _num_new_tokens(io_config)
    for name, spec in io_config.items():
        shape = _concrete_shape(spec.get("shape", []))
        dtype = spec.get("dtype")
        arr = feed.get(name)
        if arr is None or list(arr.shape) != shape:
            out[name] = _synthesize(name, shape, dtype, num_new)
            continue
        out[name] = np.ascontiguousarray(arr, dtype=dtype or arr.dtype)
    return out


# --------------------------------------------------------------------------- #
# Capture (one-time, from a CPU build of the same graph)
# --------------------------------------------------------------------------- #
def ensure_calibration_feeds(model_id: str, max_cache_len: int, task: str = "text-generation") -> None:
    """Capture real per-sub-model feeds from a CPU build if not already present.

    Builds the unquantized CPU model at the same ``max_cache_len`` (numerically
    identical float graph), runs a few prompts, and records the exact feeds each
    ONNX session receives — including populated KV cache. Stored compressed
    (fp16 KV) under :data:`CALIB_DIR`.
    """
    if glob.glob(os.path.join(CALIB_DIR, "gen_*.npz")):
        return  # already captured

    os.makedirs(CALIB_DIR, exist_ok=True)
    logger.info("Capturing calibration feeds from a CPU build (one-time)...")

    from transformers import AutoTokenizer
    from winml.modelkit import WinMLAutoModel
    from winml.modelkit.models.winml import base as winml_base

    # Reservoir-sample captured feeds straight to disk. Each gen-step feed
    # carries the full static KV cache (~470 MB fp32 for a 2048 cache), so
    # accumulating hundreds of them in a list OOMs. Instead we keep a bounded
    # reservoir of npz files on disk and never hold more than one feed in
    # memory, downcasting fp32 → fp16 as we go.
    PREFILL_LIMIT, GEN_LIMIT = 16, 24
    limits = {"prefill": PREFILL_LIMIT, "gen": GEN_LIMIT}
    seen = {"prefill": 0, "gen": 0}
    saved = {"prefill": 0, "gen": 0}
    original = winml_base.WinMLPreTrainedModel._run_inference

    def _reservoir_save(kind: str, inputs) -> None:
        seen[kind] += 1
        limit = limits[kind]
        if saved[kind] < limit:
            slot = saved[kind]
            saved[kind] += 1
        else:
            # Standard reservoir sampling: keep this item with prob limit/seen.
            j = random.randint(0, seen[kind] - 1)
            if j >= limit:
                return
            slot = j
        feed = {
            k: (v.astype(np.float16) if v.dtype == np.float32 else v)
            for k, v in ((k, np.asarray(v)) for k, v in inputs.items())
        }
        np.savez_compressed(os.path.join(CALIB_DIR, f"{kind}_{slot:03d}.npz"), **feed)

    def _capture(self, inputs):
        iid = inputs.get("input_ids")
        kind = "prefill" if (iid is not None and np.asarray(iid).shape[-1] > 1) else "gen"
        _reservoir_save(kind, inputs)
        return original(self, inputs)

    winml_base.WinMLPreTrainedModel._run_inference = _capture
    try:
        model = WinMLAutoModel.from_pretrained(
            model_id, task=task, device="cpu", shape_config={"max_cache_len": max_cache_len}
        )
        tok = AutoTokenizer.from_pretrained(model_id)
        # Calibration conversations. Each entry is a full chat history (already
        # prefixed with APP_SYSTEM_PROMPT below). The set MUST cover the same
        # activation distribution the app actually produces — crucially the
        # *multi-turn* case: when a prior assistant turn sits in the context the
        # prefill spans 40-90+ tokens and the activations (and KV ranges) at
        # those later positions differ from a single-turn prompt. Calibrating on
        # single-turn prompts only leaves those longer-context ranges clipped, so
        # the quantized model stays coherent for the first question and then
        # degenerates ("<think>?", repeated "\n", "and and and") on the second.
        ASSIST = "Hello! I'm here to help. What can I do for you today?"
        conversations = [
            # Short single turns — the first thing the app hits ("hi").
            [{"role": "user", "content": "hi"}],
            [{"role": "user", "content": "hello there"}],
            [{"role": "user", "content": "thanks!"}],
            [{"role": "user", "content": "who are you?"}],
            [{"role": "user", "content": "what is your name?"}],
            # Longer instruction-style single turns for broader coverage.
            [{"role": "user", "content": "Explain how photosynthesis works in plants, step by step."}],
            [{"role": "user", "content": "Write a short story about a robot who learns to paint."}],
            [{"role": "user", "content": "What are the main differences between Python and Rust?"}],
            [{"role": "user", "content": "Give me three tips for staying productive while working from home."}],
            # Multi-turn conversations — the failing distribution. A prior
            # assistant turn in context pushes the prefill past the single-turn
            # length and exercises later-position activations / KV ranges.
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": ASSIST},
                {"role": "user", "content": "what is your name?"},
            ],
            [
                {"role": "user", "content": "who are you?"},
                {"role": "assistant", "content": ASSIST},
                {"role": "user", "content": "what can you do for me?"},
            ],
            [
                {"role": "user", "content": "Tell me a fun fact about space."},
                {"role": "assistant", "content": "Sure! A day on Venus is longer than its year."},
                {"role": "user", "content": "That's surprising — can you explain why?"},
            ],
            [
                {"role": "user", "content": "What are the main differences between Python and Rust?"},
                {"role": "assistant", "content": "Python is dynamically typed and interpreted; Rust is statically typed, compiled, and memory-safe without a garbage collector."},
                {"role": "user", "content": "Which one should I learn first as a beginner?"},
            ],
        ]
        for convo in conversations:
            text = tok.apply_chat_template(
                [{"role": "system", "content": APP_SYSTEM_PROMPT}, *convo],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            inputs = tok(text, return_tensors="pt")
            # Generate enough tokens that the captured gen-step feeds fill the KV
            # cache well past the prefill, covering the positions reached during
            # a real multi-turn reply.
            model.generate(**inputs, max_new_tokens=48, do_sample=False)
    finally:
        winml_base.WinMLPreTrainedModel._run_inference = original

    logger.info("Captured calibration feeds: prefill=%d, gen=%d.", saved["prefill"], saved["gen"])


# --------------------------------------------------------------------------- #
# Patch
# --------------------------------------------------------------------------- #
def apply_patch() -> None:
    """Patch DatasetCalibrationReader.get_next to replay/complete calibration feeds."""
    global _PATCHED
    if _PATCHED:
        return

    from winml.modelkit.datasets import DatasetCalibrationReader

    original_get_next = DatasetCalibrationReader.get_next

    def patched_get_next(self):
        result = original_get_next(self)
        if result is None:
            return None
        io_config = getattr(self, "_io_config", None)
        if not io_config:
            return result

        pool = _load_pool(_kind_for(io_config))
        if pool:
            idx = getattr(self, "_replay_idx", 0)
            self._replay_idx = idx + 1
            return _cast_to_io(pool[idx % len(pool)], io_config)

        return _complete_feed_synthetic(result, io_config)

    DatasetCalibrationReader.get_next = patched_get_next
    _PATCHED = True
    logger.info("Applied winml NPU calibration patch (DatasetCalibrationReader.get_next).")

    apply_quant_quality_patch()


def apply_quant_quality_patch() -> None:
    """Improve NPU quantization quality (per-channel weights + percentile calib).

    The registry stores a default quant config (``per_channel=False``,
    ``calibration_method="minmax"``) that the build clones with ``copy.deepcopy``
    — which bypasses ``__init__`` — so patching the dataclass constructor is not
    enough. Instead we wrap ``generate_hf_build_config`` and tune the *resolved*
    config it returns. That config object is the same one the build later hashes
    for its cache key and feeds to ``quantize_onnx``, so the change both
    invalidates the stale cache and actually drives quantization.
    """
    global _QUANT_PATCHED
    if _QUANT_PATCHED or not (
        QUANT_PER_CHANNEL
        or QUANT_CALIBRATION_METHOD
        or QUANT_EXCLUDE_NODES
        or QUANT_WEIGHT_TYPE
    ):
        return

    from winml.modelkit import config as config_mod

    original = config_mod.generate_hf_build_config

    def _tune_quant(cfg):
        quant = getattr(cfg, "quant", None)
        if quant is not None:
            if QUANT_WEIGHT_TYPE:
                quant.weight_type = QUANT_WEIGHT_TYPE
            if QUANT_PER_CHANNEL:
                quant.per_channel = True
            if QUANT_CALIBRATION_METHOD:
                quant.calibration_method = QUANT_CALIBRATION_METHOD
            if QUANT_EXCLUDE_NODES:
                existing = list(quant.nodes_to_exclude or [])
                for node in QUANT_EXCLUDE_NODES:
                    if node not in existing:
                        existing.append(node)
                quant.nodes_to_exclude = existing
        return cfg

    def patched_generate_hf_build_config(*args, **kwargs):
        result = original(*args, **kwargs)
        if isinstance(result, list):
            return [_tune_quant(c) for c in result]
        return _tune_quant(result)

    config_mod.generate_hf_build_config = patched_generate_hf_build_config
    _QUANT_PATCHED = True
    logger.info(
        "Applied winml NPU quant patch (weight_type=%s, per_channel=%s, "
        "calibration_method=%s, nodes_to_exclude=%s).",
        QUANT_WEIGHT_TYPE,
        QUANT_PER_CHANNEL,
        QUANT_CALIBRATION_METHOD,
        QUANT_EXCLUDE_NODES,
    )
