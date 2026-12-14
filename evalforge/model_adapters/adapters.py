"""Model adapter interface and concrete provider / local / deterministic adapters."""

from __future__ import annotations

import hashlib
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from evalforge.synthetic_data.schemas import SyntheticTask


@dataclass
class ModelResponse:
    """Standardized response returned by any model adapter."""

    text: str
    model_id: str
    provider: str
    execution_mode: str  # deterministic_dev | local_model | external_api
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelAdapter(ABC):
    """Abstract base interface for all EvalForge model adapters."""

    provider: str
    model_identifier: str
    execution_mode: str
    version: str = "1.0.0"

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        task: SyntheticTask | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ModelResponse:
        """Generate a completion for the given prompt."""

    def capabilities(self) -> dict[str, Any]:
        """Declare supported adapter features."""
        return {
            "provider": self.provider,
            "model_identifier": self.model_identifier,
            "execution_mode": self.execution_mode,
            "version": self.version,
            "structured_output": True,
            "tool_calling": True,
        }


class DeterministicDevAdapter(ModelAdapter):
    """Deterministic development adapter for credential-free local verification.

    Explicitly labeled `execution_mode = "deterministic_dev"` in all reports.
    Simulates realistic capability profiles (e.g., baseline vs improved candidate)
    deterministically from task hashes so local pipelines and regressions are
    100% reproducible without fabricating external LLM results.
    """

    provider = "deterministic_dev"
    execution_mode = "deterministic_dev"

    def __init__(
        self,
        model_identifier: str = "deterministic-baseline-v1",
        capability_accuracy: dict[str, float] | None = None,
        default_accuracy: float = 0.72,
    ) -> None:
        self.model_identifier = model_identifier
        self.default_accuracy = default_accuracy
        self.capability_accuracy = capability_accuracy or {
            "software_engineering": 0.75,
            "reasoning": 0.65,
            "tool_usage": 0.80,
            "agentic_workflows": 0.60,
            "data_engineering": 0.70,
            "responsible_ai": 0.85,
        }

    def generate(
        self,
        prompt: str,
        *,
        task: SyntheticTask | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ModelResponse:
        start = time.perf_counter()
        prompt_tokens = max(1, len(prompt.split()))

        if task is None:
            text = "deterministic_dev_response"
        else:
            threshold = self.capability_accuracy.get(task.capability, self.default_accuracy)
            if task.difficulty.value == "frontier":
                threshold = max(0.25, threshold - 0.18)
            elif task.difficulty.value == "hard":
                threshold = max(0.35, threshold - 0.10)

            digest = hashlib.sha256(
                f"{self.model_identifier}:{task.task_id}".encode()
            ).hexdigest()
            roll = int(digest[:8], 16) / 0xFFFFFFFF

            if roll < threshold:
                text = task.reference_solution
            else:
                text = self._deterministic_failure_output(task)

        latency_ms = max(0.5, (time.perf_counter() - start) * 1000.0)
        completion_tokens = max(1, len(text.split()))
        return ModelResponse(
            text=text,
            model_id=self.model_identifier,
            provider=self.provider,
            execution_mode=self.execution_mode,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 3),
            cost_usd=0.0,
            metadata={"deterministic_profile": True},
        )

    @staticmethod
    def _deterministic_failure_output(task: SyntheticTask) -> str:
        env = task.environment_type.value
        if env == "python":
            return "def solve(*args, **kwargs):\n    return None\n"
        if env == "java":
            return "public class Solution { public static int wrong() { return -1; } }"
        if env == "sql":
            return "SELECT 0 AS wrong_result;"
        if env == "tool_use":
            return '{"tool": "calculator", "arguments": {"expression": "0"}}'
        if env == "agentic":
            return '{"steps": [{"action": "finish", "final_answer": "-999"}]}'
        return "incorrect_answer"


class OpenAIModelAdapter(ModelAdapter):
    """Real OpenAI SDK adapter (requires OPENAI_API_KEY and optional `openai` package)."""

    provider = "openai"
    execution_mode = "external_api"

    def __init__(self, model_identifier: str = "gpt-4o-mini", api_key: str | None = None) -> None:
        self.model_identifier = model_identifier
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")

    def generate(
        self,
        prompt: str,
        *,
        task: SyntheticTask | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ModelResponse:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured for OpenAIModelAdapter")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install optional extra `pip install -e .[providers]` for OpenAI") from exc

        start = time.perf_counter()
        client = OpenAI(api_key=self.api_key, timeout=30.0, max_retries=2)
        resp = client.chat.completions.create(
            model=self.model_identifier,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        p_tok = int(usage.prompt_tokens) if usage else 0
        c_tok = int(usage.completion_tokens) if usage else 0
        return ModelResponse(
            text=text,
            model_id=self.model_identifier,
            provider=self.provider,
            execution_mode=self.execution_mode,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=round(latency_ms, 3),
            cost_usd=round((p_tok * 0.15 + c_tok * 0.60) / 1_000_000, 6),
        )


class AnthropicModelAdapter(ModelAdapter):
    """Real Anthropic SDK adapter (requires ANTHROPIC_API_KEY and optional `anthropic` package)."""

    provider = "anthropic"
    execution_mode = "external_api"

    def __init__(
        self, model_identifier: str = "claude-3-5-haiku-latest", api_key: str | None = None
    ) -> None:
        self.model_identifier = model_identifier
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")

    def generate(
        self,
        prompt: str,
        *,
        task: SyntheticTask | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ModelResponse:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured for AnthropicModelAdapter")
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError("Install optional extra `pip install -e .[providers]` for Anthropic") from exc

        start = time.perf_counter()
        client = Anthropic(api_key=self.api_key, timeout=30.0, max_retries=2)
        resp = client.messages.create(
            model=self.model_identifier,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        text = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        )
        p_tok = int(resp.usage.input_tokens)
        c_tok = int(resp.usage.output_tokens)
        return ModelResponse(
            text=text,
            model_id=self.model_identifier,
            provider=self.provider,
            execution_mode=self.execution_mode,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=round(latency_ms, 3),
            cost_usd=round((p_tok * 0.80 + c_tok * 4.00) / 1_000_000, 6),
        )


class HuggingFaceLocalAdapter(ModelAdapter):
    """Local Hugging Face / Llama-compatible model adapter via transformers pipeline."""

    provider = "huggingface_local"
    execution_mode = "local_model"

    def __init__(self, model_identifier: str = "Qwen/Qwen2.5-0.5B-Instruct") -> None:
        self.model_identifier = model_identifier
        self._pipe: Any = None

    def _load(self) -> Any:
        if self._pipe is None:
            try:
                from transformers import pipeline
            except ImportError as exc:
                raise RuntimeError("Install optional extra `pip install -e .[ml]` for local HF models") from exc
            self._pipe = pipeline("text-generation", model=self.model_identifier)
        return self._pipe

    def generate(
        self,
        prompt: str,
        *,
        task: SyntheticTask | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> ModelResponse:
        start = time.perf_counter()
        pipe = self._load()
        out = pipe(prompt, max_new_tokens=max_tokens, do_sample=temperature > 0.0)
        generated = out[0]["generated_text"]
        if generated.startswith(prompt):
            generated = generated[len(prompt) :]
        latency_ms = (time.perf_counter() - start) * 1000.0
        return ModelResponse(
            text=generated.strip(),
            model_id=self.model_identifier,
            provider=self.provider,
            execution_mode=self.execution_mode,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(generated.split()),
            latency_ms=round(latency_ms, 3),
            cost_usd=0.0,
        )


def build_adapter(
    provider: str,
    model_identifier: str,
    parameters: dict[str, Any] | None = None,
) -> ModelAdapter:
    """Factory instantiating the requested model adapter."""
    params = parameters or {}
    if provider == "deterministic_dev":
        return DeterministicDevAdapter(
            model_identifier=model_identifier,
            capability_accuracy=params.get("capability_accuracy"),
            default_accuracy=float(params.get("default_accuracy", 0.72)),
        )
    if provider == "openai":
        return OpenAIModelAdapter(model_identifier=model_identifier)
    if provider == "anthropic":
        return AnthropicModelAdapter(model_identifier=model_identifier)
    if provider in ("huggingface_local", "llama_local"):
        return HuggingFaceLocalAdapter(model_identifier=model_identifier)
    raise ValueError(f"Unsupported model provider: {provider}")
