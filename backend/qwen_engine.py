"""Qwen3-0.6B inference engine backed by the winml-cli Python API.

Loads the tokenizer and a WinML composite decoder-only model (prefill + gen with
KV cache) and exposes a simple chat-generation interface.

Hybrid NPU/CPU routing
----------------------
The NPU build is *quantized* (w16a16). On this 0.6B model that quantization is
near-lossless for short prompts but accumulates enough error on longer contexts
that generation collapses into repetition / word-salad once the prompt (and the
KV cache it fills) grows past a few dozen tokens. The **CPU** build is the same
graph *unquantized*, so it stays correct at any length -- it is only somewhat
slower.

To get the best of both, this engine loads both builds and routes each request
by prompt length: short prompts run on the fast NPU model, longer prompts fall
back to the always-correct CPU model. The CPU build is loaded lazily in a
background thread so the NPU path is ready quickly; until it finishes, long
prompts transparently fall back to the NPU model.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field

from transformers import AutoTokenizer, TextIteratorStreamer

from winml.modelkit import WinMLAutoModel

from winml_npu_patch import apply_patch as apply_npu_patch
from winml_npu_patch import ensure_calibration_feeds

logger = logging.getLogger(__name__)

MODEL_ID = "Qwen/Qwen3-0.6B"

# Static KV-cache length for the NPU build. Smaller = tractable QNN calibration
# (KV tensors are a few MB instead of ~168 MB each) and caps the total context
# window (prompt + generated tokens) for the exported model.
NPU_MAX_CACHE_LEN = 2048

# Prompt-length routing threshold (in tokens). At or below this length the
# quantized NPU model stays coherent; above it the quantized 0.6B degrades, so
# the request is routed to the unquantized CPU build instead. Tuned from
# observed behaviour: short single turns / two-turn chats (~30-56 tokens) are
# reliable on the NPU, while longer multi-turn contexts collapse. Lower this if
# you see NPU degradation on shorter prompts; raise it to favour NPU speed.
NPU_PROMPT_TOKEN_LIMIT = 56


@dataclass
class GenerationSettings:
    max_new_tokens: int = 256
    # Force at least this many new tokens before EOS is allowed. Qwen3's
    # enable_thinking=False template injects an empty "<think></think>" block,
    # after which this small model sometimes emits <|im_end|> immediately -> an
    # empty reply (reproducible even on the full-precision CPU build). A small
    # floor guarantees a real answer instead of a blank turn.
    min_new_tokens: int = 8
    temperature: float = 0.3
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    enable_thinking: bool = False


@dataclass
class QwenEngine:
    """Wraps WinML Qwen3 models + tokenizer for chat generation (hybrid NPU/CPU)."""

    model_id: str = MODEL_ID
    # Primary device. "npu" enables the hybrid path (NPU primary + CPU fallback).
    # Set to "cpu" to run everything on the unquantized CPU build.
    device: str = "npu"
    _tokenizer: object = field(default=None, init=False, repr=False)
    _npu_model: object = field(default=None, init=False, repr=False)
    _cpu_model: object = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _cpu_thread: threading.Thread = field(default=None, init=False, repr=False)

    @property
    def _primary_model(self):
        """The model that must be loaded for the engine to be considered ready."""
        return self._cpu_model if self.device == "cpu" else self._npu_model

    @property
    def ready(self) -> bool:
        return self._tokenizer is not None and self._primary_model is not None

    @property
    def cpu_ready(self) -> bool:
        return self._cpu_model is not None

    @property
    def ep_name(self) -> str | None:
        model = self._primary_model
        return getattr(model, "ep_name", None) if model else None

    def load(self) -> None:
        """Build (first run) and load the model(s) + tokenizer. Blocking, slow first time."""
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        if self.device == "cpu":
            # CPU-only mode: nothing to quantize, just load the float build.
            self._cpu_model = self._build_cpu_model()
            return

        # Hybrid mode. Load the NPU model first so the engine is ready quickly,
        # then load the CPU fallback in the background.
        # Fix winml-cli 0.1.0's composite QNN calibration (missing position_ids +
        # KV inputs). Capture real calibration feeds from a CPU build (one-time)
        # so the quantized KV ranges are realistic, then shrink the static cache
        # so calibration stays tractable.
        ensure_calibration_feeds(self.model_id, NPU_MAX_CACHE_LEN)
        apply_npu_patch()
        self._npu_model = WinMLAutoModel.from_pretrained(
            self.model_id, task="text-generation", device="npu",
            shape_config={"max_cache_len": NPU_MAX_CACHE_LEN},
        )

        self._cpu_thread = threading.Thread(target=self._load_cpu_background, daemon=True)
        self._cpu_thread.start()

    def _build_cpu_model(self):
        return WinMLAutoModel.from_pretrained(
            self.model_id, task="text-generation", device="cpu",
            shape_config={"max_cache_len": NPU_MAX_CACHE_LEN},
        )

    def _load_cpu_background(self) -> None:
        try:
            logger.info("Loading CPU fallback build (for long-context requests)...")
            model = self._build_cpu_model()
            self._cpu_model = model
            logger.info("CPU fallback build ready.")
        except Exception:  # noqa: BLE001
            logger.exception("Failed to load CPU fallback build; long prompts will use the NPU model.")

    def _select_model(self, prompt_len: int):
        """Pick the NPU (fast) or CPU (correct on long context) model for a prompt.

        Long prompts are routed to the CPU build when it is available; until the
        background CPU load finishes (or in CPU-only mode) we use whatever model
        is loaded.
        """
        if self.device == "cpu":
            return self._cpu_model, "cpu"
        if prompt_len > NPU_PROMPT_TOKEN_LIMIT and self._cpu_model is not None:
            return self._cpu_model, "cpu"
        return self._npu_model, "npu"

    def _build_inputs(self, messages: list[dict], settings: GenerationSettings):
        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=settings.enable_thinking,
        )
        return self._tokenizer(prompt, return_tensors="pt")

    def stream(
        self, messages: list[dict], settings: GenerationSettings
    ) -> Iterator[str]:
        """Yield generated text incrementally as it is produced."""
        if not self.ready:
            raise RuntimeError("Engine not loaded yet")

        # The WinML composite models use a single static KV cache each; serialize calls.
        with self._lock:
            inputs = self._build_inputs(messages, settings)
            prompt_len = int(inputs["input_ids"].shape[-1])
            model, route = self._select_model(prompt_len)
            logger.info("Routing prompt (%d tokens) to %s.", prompt_len, route.upper())

            streamer = TextIteratorStreamer(
                self._tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=settings.max_new_tokens,
                min_new_tokens=settings.min_new_tokens,
                do_sample=settings.temperature > 0,
                temperature=max(settings.temperature, 1e-5),
                # top_k = settings.top_k,
                top_p=settings.top_p,
                repetition_penalty=settings.repetition_penalty,
            )

            thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
            thread.start()
            try:
                for piece in streamer:
                    if piece:
                        yield piece
            finally:
                thread.join()

    def generate(self, messages: list[dict], settings: GenerationSettings) -> str:
        """Non-streaming convenience wrapper."""
        return "".join(self.stream(messages, settings))
