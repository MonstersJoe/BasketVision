"""StatsAgent coordinator class uniting deterministic presets, context analytics, HTML reports, and chat."""

from __future__ import annotations

import time
from typing import Any

from ..engine import StatsEngine
from .agent_context import _StatsAgentContextMixin
from .agent_html import _StatsAgentHtmlMixin
from .agent_presets import _StatsAgentPresetsMixin
from .presets import (
    DeferredPreviewBackend,
    InferenceBackend,
    ModelConfig,
    load_model_ui_config,
)


class StatsAgent(
    _StatsAgentPresetsMixin,
    _StatsAgentContextMixin,
    _StatsAgentHtmlMixin,
):
    """High-level coordinator uniting deterministic presets and pluggable LLM backend."""

    def __init__(
        self,
        engine: StatsEngine,
        config: ModelConfig | None = None,
        backend: InferenceBackend | None = None,
    ) -> None:
        self.engine: StatsEngine = engine
        self.config: ModelConfig = config if config is not None else load_model_ui_config(engine.repo_root)
        self.backend: InferenceBackend = backend if backend is not None else DeferredPreviewBackend()

    def _trace_tool(
        self,
        trace: list[dict[str, Any]],
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        args = dict(arguments or {})
        t0 = time.perf_counter()
        res = self.engine.call_tool(tool_name, args)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace.append({
            "tool": tool_name,
            "arguments": args,
            "ok": bool(res.get("ok", True)),
            "elapsedMs": elapsed_ms,
            "result": res,
        })
        return res

    def handle_chat(
        self,
        clip_id: str | None,
        message: str,
        model_config: ModelConfig | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Handle free-form chat using the configured backend (DEFERRED UI preview in Phase 1)."""
        if model_config is None:
            active_cfg = self.config
        elif isinstance(model_config, ModelConfig):
            active_cfg = model_config
        else:
            active_cfg = ModelConfig.from_dict(model_config)
        return self.backend.handle_chat(self.engine, clip_id, message, active_cfg)
