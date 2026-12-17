"""Model configuration catalog, preset definitions, and deferred preview backend."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from ..engine import (
    StatsEngine,
    TOOL_SCHEMAS,
    _atomic_write_text,
    _safe_float,
    _safe_int,
)

TOOLS_DIR = Path(__file__).resolve().parents[2]
PROJECT = Path(__file__).resolve().parents[3]

# ---------------------------------------------------------------------------
# Recommended local models & runtime presets (UI configuration catalog)
# ---------------------------------------------------------------------------

RECOMMENDED_MODELS: list[dict[str, Any]] = [
    {
        "id": "qwen3:4b",
        "label": "qwen3:4b (2.8 GB VRAM)",
        "vram_gb": 2.8,
        "vram_label": "2.8 GB VRAM",
        "speed_tier": "Fast (~70-120 tok/s)",
        "tool_calling_tier": "Good",
        "pros": [
            "Fits easily alongside MiniProject.exe GPU rendering (<3 GB VRAM)",
            "Fast first-token latency for interactive tactical Q&A",
            "Strong bilingual Chinese/English support",
        ],
        "cons": [
            "May need simpler single-step prompts on multi-condition comparisons",
        ],
    },
    {
        "id": "qwen2.5:7b",
        "label": "qwen2.5:7b (5.0 GB VRAM)",
        "vram_gb": 5.0,
        "vram_label": "5.0 GB VRAM",
        "speed_tier": "Balanced (~45-80 tok/s)",
        "tool_calling_tier": "Very Good",
        "pros": [
            "Battle-tested JSON function-calling stability on structured schemas",
            "Accurate numerical table summarization without hallucinations",
        ],
        "cons": [
            "Higher VRAM footprint (~5 GB Q4_K_M); tight on 6 GB GPUs",
        ],
    },
    {
        "id": "qwen3:8b",
        "label": "qwen3:8b (5.4 GB VRAM)",
        "vram_gb": 5.4,
        "vram_label": "5.4 GB VRAM",
        "speed_tier": "Medium (~35-65 tok/s)",
        "tool_calling_tier": "Excellent",
        "pros": [
            "Best tactical reasoning & multi-tool synthesis among <=8B models",
            "Strong bilingual ZH/EN basketball terminology",
        ],
        "cons": [
            "Requires >=8 GB VRAM for smooth GPU offload alongside OpenGL UI",
        ],
    },
]

MODEL_RUNTIME_PRESETS: dict[str, dict[str, Any]] = {
    "ollama": {
        "id": "ollama",
        "label": "Ollama",
        "default_base_url": "http://127.0.0.1:11434/v1",
        "api_style": "openai_compatible",
        "description": "Zero-config local model runner with OpenAI-compatible /v1 API and one-command model pull.",
        "description_zh": "零配置本地模型运行器，内置 OpenAI 兼容 /v1 接口，一行命令拉取量化模型。",
        "pros": [
            "Easiest Windows setup (`ollama pull qwen3:4b`) with automatic VRAM offload",
            "Built-in OpenAI-compatible tool-calling endpoint at 127.0.0.1:11434/v1",
        ],
        "cons": [
            "Background service stays resident; less granular GGUF flag control than llama-server",
        ],
        "recommended_models": [dict(m) for m in RECOMMENDED_MODELS],
    },
    "lmstudio": {
        "id": "lmstudio",
        "label": "LM Studio",
        "default_base_url": "http://127.0.0.1:1234/v1",
        "api_style": "openai_compatible",
        "description": "Desktop GUI local inference server with visual model browser and OpenAI-compatible /v1 API.",
        "description_zh": "带桌面图形界面的本地推理服务，可视化管理量化模型并提供 /v1 接口。",
        "pros": [
            "Visual GPU offload slider, live token/s monitor, and prompt inspector",
            "Clean OpenAI-compatible server at 127.0.0.1:1234/v1",
        ],
        "cons": [
            "Heavier desktop GUI footprint; local server must be toggled on manually",
        ],
        "recommended_models": [dict(m) for m in RECOMMENDED_MODELS],
    },
    "llamacpp": {
        "id": "llamacpp",
        "label": "llama.cpp (llama-server)",
        "default_base_url": "http://127.0.0.1:8080/v1",
        "api_style": "openai_compatible",
        "description": "Lightweight C++ llama-server binary for direct GGUF execution with minimal RAM/VRAM overhead.",
        "description_zh": "轻量级 C++ llama-server，直接加载 GGUF 权重，内存和显存开销最低。",
        "pros": [
            "Lowest overhead, deterministic CLI flags (`--ctx-size`, `--jinja`, `--n-gpu-layers`)",
            "Portable single-binary deployment matching BasketVision's C++ stack",
        ],
        "cons": [
            "Requires downloading GGUF model files manually and configuring server flags",
        ],
        "recommended_models": [dict(m) for m in RECOMMENDED_MODELS],
    },
}

# ---------------------------------------------------------------------------
# ModelConfig dataclass & persistent UI config (atomic JSON)
# ---------------------------------------------------------------------------

_BASE_URL_RE = re.compile(r"^https?://[^\s\x00-\x1f]{1,250}$", re.IGNORECASE)


@dataclass
class ModelConfig:
    """Persisted local-model UI configuration (inference explicitly deferred in Phase 1)."""

    runtime: str = "ollama"
    model: str = "qwen3:4b"
    base_url: str = "http://127.0.0.1:11434/v1"
    temperature: float = 0.2
    max_tool_steps: int = 5
    max_tokens: int = 1024
    language: str = "zh"
    backend_status: str = "deferred_ui_preview"
    inference_enabled: bool = False

    def __post_init__(self) -> None:
        rt = str(self.runtime or "ollama").strip().lower()
        if rt not in MODEL_RUNTIME_PRESETS:
            raise ValueError(
                f"Unsupported runtime {self.runtime!r}; allowed: {sorted(MODEL_RUNTIME_PRESETS.keys())}"
            )
        self.runtime = rt

        mdl = str(self.model or "qwen3:4b").strip()
        if not mdl or len(mdl) > 128 or any(ord(c) < 32 for c in mdl):
            raise ValueError(f"Invalid model identifier: {self.model!r}")
        self.model = mdl

        url = str(self.base_url or MODEL_RUNTIME_PRESETS[rt]["default_base_url"]).strip()
        if not _BASE_URL_RE.match(url):
            raise ValueError(f"Invalid base_url (expected http:// or https://): {self.base_url!r}")
        self.base_url = url

        temp = _safe_float(self.temperature, 0.2)
        self.temperature = round(max(0.0, min(2.0, temp)), 3)

        steps = _safe_int(self.max_tool_steps, 5)
        self.max_tool_steps = max(1, min(12, steps))

        tokens = _safe_int(self.max_tokens, 1024)
        self.max_tokens = max(128, min(8192, tokens))

        lang = str(self.language or "zh").strip().lower()
        self.language = lang if lang in ("zh", "en", "bilingual") else "zh"

        # Phase 1 invariant: live local inference remains explicitly deferred
        self.backend_status = "deferred_ui_preview"
        self.inference_enabled = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "runtime": self.runtime,
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_tool_steps": self.max_tool_steps,
            "max_tokens": self.max_tokens,
            "language": self.language,
            "backend_status": self.backend_status,
            "inference_enabled": self.inference_enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ModelConfig":
        """Construct a validated ModelConfig from an optional dict payload."""
        if not isinstance(data, dict):
            return cls()
        rt_raw = data.get("runtime", "ollama")
        rt_norm = str(rt_raw or "ollama").strip().lower()
        default_url = (
            MODEL_RUNTIME_PRESETS[rt_norm]["default_base_url"]
            if rt_norm in MODEL_RUNTIME_PRESETS
            else MODEL_RUNTIME_PRESETS["ollama"]["default_base_url"]
        )
        return cls(
            runtime=rt_raw,
            model=data.get("model", "qwen3:4b"),
            base_url=data.get("base_url") or data.get("baseUrl") or default_url,
            temperature=data.get("temperature", 0.2),
            max_tool_steps=data.get("max_tool_steps", data.get("maxToolSteps", 5)),
            max_tokens=data.get("max_tokens", data.get("maxTokens", 1024)),
            language=data.get("language", "zh"),
            backend_status="deferred_ui_preview",
            inference_enabled=False,
        )


def _model_config_path(repo_root: str | Path | None = None) -> Path:
    """Resolve ``<repo_root>/bin/data/cache/_agent_bridge/model_ui_config.json``."""
    root = Path(repo_root).resolve() if repo_root is not None else PROJECT
    return root / "bin" / "data" / "cache" / "_agent_bridge" / "model_ui_config.json"


def load_model_ui_config(repo_root: str | Path | None = None) -> ModelConfig:
    """Load persisted model UI config from ``_agent_bridge/model_ui_config.json``."""
    cfg_path = _model_config_path(repo_root)
    if not cfg_path.is_file():
        return ModelConfig()
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return ModelConfig.from_dict(raw)
    except (OSError, json.JSONDecodeError, ValueError):
        return ModelConfig()


def save_model_ui_config(
    repo_root: str | Path | None,
    cfg: ModelConfig | dict[str, Any],
) -> ModelConfig:
    """Validate and atomically save model UI config to ``_agent_bridge/model_ui_config.json``."""
    model_cfg = cfg if isinstance(cfg, ModelConfig) else ModelConfig.from_dict(cfg)
    cfg_path = _model_config_path(repo_root)
    payload = json.dumps(model_cfg.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _atomic_write_text(cfg_path, payload)
    return model_cfg


# ---------------------------------------------------------------------------
# Deterministic Analytics Preset Catalog (100% Real)
# ---------------------------------------------------------------------------

PRESET_CATALOG: list[dict[str, Any]] = [
    {
        "id": "match_summary",
        "title": "Match Tactical Summary",
        "title_zh": "整场战术总览",
        "category": "overview",
        "description": "Team A vs Team B spacing, width/depth, open-look %, quality metrics, top players, and longest possessions.",
        "description_zh": "双队空间/宽深/空位率、数据质量指标、核心球员榜单与关键回合。",
        "requires_clip": True,
        "params_schema": {},
    },
    {
        "id": "player_leaderboard",
        "title": "Player Workload & Spacing Leaderboard",
        "title_zh": "球员跑动与空间榜单",
        "category": "players",
        "description": "Rank players by distance, speed, sprints, ball-carry duration, or open-look % with roster name enrichment.",
        "description_zh": "按跑动距离、速度、冲刺次数、持球时长或空位率排序，并自动关联名单姓名。",
        "requires_clip": True,
        "params_schema": {
            "team": "Optional 'A', 'B', or team code",
            "sort_by": "distanceM | activeSec | speedMps | sprintCount | ballCarrySec | openLookPct",
            "limit": "Max rows (default 15)",
        },
    },
    {
        "id": "player_on_off",
        "title": "Player On/Off Impact Split",
        "title_zh": "球员在场/不在场 (On/Off) 影响",
        "category": "splits",
        "description": "Compare team spacing, paint/3PT density, and open-look % when a specific player is ON vs OFF court.",
        "description_zh": "对比指定球员在场与不在场时球队空间间距、内线/三分人数与空位率差值。",
        "requires_clip": True,
        "params_schema": {
            "player": "Player selector ('DAL #31', jersey, name, or selectionId)",
            "team": "Optional team disambiguator ('A', 'B', or code)",
            "side": "'offense' (default) or 'defense'",
        },
    },
    {
        "id": "matchups",
        "title": "Top Defender Matchups",
        "title_zh": "核心攻防对位分析",
        "category": "matchups",
        "description": "Longest offense-vs-defender pairings with mean/min separation, open looks allowed, screens, and paint entries.",
        "description_zh": "按共享时长列出主要攻防对位、平均/最小防守距离、空位放空率与掩护次数。",
        "requires_clip": True,
        "params_schema": {
            "offense_jersey": "Optional offense jersey filter",
            "defender_jersey": "Optional defender jersey filter",
            "min_sec": "Minimum shared seconds (default 3.0)",
            "limit": "Max rows (default 15)",
        },
    },
    {
        "id": "top_possessions",
        "title": "Top Tactical Possessions",
        "title_zh": "关键回合排行",
        "category": "possessions",
        "description": "Rank live possessions by duration, spacing, or open-look %, with clickable desktop jump & 1600x900 card citations.",
        "description_zh": "按时长、空间或空位率排行关键回合，支持一键跳转桌面帧与渲染 1600x900 战术证据图。",
        "requires_clip": True,
        "params_schema": {
            "offense_team": "Optional 'A', 'B', or team code",
            "kind": "Optional Possession | Transition | SecondChance | FreeThrow",
            "sort_by": "durationSec | spacingM | openLookPct | openLookFrames",
            "limit": "Max rows (default 10)",
        },
    },
    {
        "id": "cross_match",
        "title": "Cross-Match Comparison",
        "title_zh": "跨场比赛横向对比",
        "category": "cross_match",
        "description": "Compare team spacing, width, open-look %, or offense volume across all exported cached matches.",
        "description_zh": "横向对比全部已导出比赛中的球队空间间距、宽深或空位率分布。",
        "requires_clip": False,
        "params_schema": {
            "team_code": "Optional 3-letter NBA team code filter",
            "metric": "meanSpacingM | meanWidthM | openLookFramePct | meanNearestDefM | offenseSec",
        },
    },
    {
        "id": "export_csv",
        "title": "Export Stats Table (CSV)",
        "title_zh": "导出 CSV 统计表",
        "category": "export",
        "description": "Write grounded match/player/possession/matchup stats to bin/data/exports/stats/*.csv.",
        "description_zh": "将可验证统计表导出为 CSV 文件供 Excel / Python 复核。",
        "requires_clip": True,
        "params_schema": {
            "query_type": "match_summary | player_stats | possessions | matchups | splits | cross_match",
        },
    },
    {
        "id": "export_md",
        "title": "Export Stats Report (Markdown)",
        "title_zh": "导出 Markdown 报告表",
        "category": "export",
        "description": "Write grounded GitHub-Flavored Markdown table to bin/data/exports/stats/*.md.",
        "description_zh": "将可验证统计表导出为 Markdown 表格文件，可直接嵌入项目报告。",
        "requires_clip": True,
        "params_schema": {
            "query_type": "match_summary | player_stats | possessions | matchups | splits | cross_match",
        },
    },
]

_PRESET_IDS = frozenset(p["id"] for p in PRESET_CATALOG)

# ---------------------------------------------------------------------------
# Pluggable LLM Inference Backend Interface (Deferred UI Preview in Phase 1)
# ---------------------------------------------------------------------------


class InferenceBackend:
    """Clean pluggable interface for local OpenAI-compatible tool-calling backends."""

    mode: str = "base"

    def handle_chat(
        self,
        engine: StatsEngine,
        clip_id: str | None,
        message: str,
        config: ModelConfig,
    ) -> dict[str, Any]:
        """Handle a free-form chat query against ``engine`` using ``config``."""
        raise NotImplementedError


def _plan_tools_for_message(
    clip_id: str | None,
    message: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Deterministic keyword-based tool-call planner for UI preview (zero network)."""
    text = str(message or "").strip()
    low = text.lower()
    cid = clip_id or "<selected_clip>"
    planned: list[dict[str, Any]] = []
    rec_presets: list[str] = []

    def _add(tool: str, arguments: dict[str, Any], reason: str) -> None:
        planned.append({"tool": tool, "arguments": arguments, "reason": reason})

    def _add_preset(pid: str) -> None:
        if pid not in rec_presets:
            rec_presets.append(pid)

    # Extract explicit jersey tokens like "#31" or "31号"
    jerseys_clean = [
        (m.group(1) or m.group(2))
        for m in re.finditer(r"(?:#(00|\d{1,2})\b|\b(00|\d{1,2})\s*号)", text)
        if (m.group(1) or m.group(2))
    ]

    if any(k in low for k in ("on/off", "on off", "在场", "不在场", "上下场", "影响")):
        filt_a = f"#{jerseys_clean[0]}" if jerseys_clean else None
        _add(
            "compare_splits",
            {"clip_id": cid, "split_by": "player_on_off", "filter_a": filt_a},
            "Compare team spacing & open-look metrics when player is ON vs OFF court",
        )
        _add_preset("player_on_off")

    if any(k in low for k in ("matchup", "defender", "guard", "对位", "防守", "盯防", "掩护")):
        args: dict[str, Any] = {"clip_id": cid, "min_sec": 3.0, "limit": 10}
        if len(jerseys_clean) >= 1:
            args["offense_jersey"] = jerseys_clean[0]
        if len(jerseys_clean) >= 2:
            args["defender_jersey"] = jerseys_clean[1]
        _add("query_matchups", args, "Query offense-vs-defender separation and open-look rates")
        _add_preset("matchups")

    if any(k in low for k in ("player", "distance", "sprint", "speed", "carry", "球员", "跑动", "冲刺", "持球", "榜单")):
        _add(
            "query_player_stats",
            {"clip_id": cid, "sort_by": "distanceM", "limit": 15},
            "Retrieve per-player movement, sprint, ball-carry, and open-look leaderboard",
        )
        _add_preset("player_leaderboard")

    if any(k in low for k in ("possession", "transition", "segment", "回合", "快攻", "转换", "空位")):
        _add(
            "query_possessions",
            {"clip_id": cid, "sort_by": "durationSec", "limit": 10},
            "Find top tactical possessions with peak-frame citations",
        )
        _add_preset("top_possessions")

    if any(k in low for k in ("cross", "across", "all matches", "compare match", "跨场", "所有比赛", "横向")):
        _add(
            "compare_across_matches",
            {"metric": "meanSpacingM"},
            "Compare team spacing and tactical metrics across all exported clips",
        )
        _add_preset("cross_match")

    if any(k in low for k in ("half", "quarter", "q1", "q2", "q3", "q4", "上半场", "下半场", "分节")):
        split_kind = "half" if any(k in low for k in ("half", "上半场", "下半场")) else "quarter"
        _add(
            "compare_splits",
            {"clip_id": cid, "split_by": split_kind},
            f"Compare tactical splits by {split_kind}",
        )
        _add_preset("match_summary")

    if any(k in low for k in ("csv", "markdown", "export", "导出", "表格")):
        fmt = "md" if ("markdown" in low or "md" in low) else "csv"
        _add(
            "export_stats_table",
            {"clip_id": cid, "query_type": "match_summary", "fmt": fmt},
            f"Export grounded statistics table as {fmt.upper()}",
        )
        _add_preset("export_md" if fmt == "md" else "export_csv")

    if any(k in low for k in ("card", "screenshot", "visual", "证据图", "截图", "战术图")):
        frame_m = re.search(r"(?:frame|f|帧)\s*[:=#]?\s*(\d+)", text, re.IGNORECASE)
        fidx = int(frame_m.group(1)) if frame_m else 0
        _add(
            "render_evidence_card",
            {"clip_id": cid, "frame_index": fidx, "guard": True},
            "Render 1600x900 visual evidence tactical card via MiniProject.exe --card",
        )
        _add_preset("top_possessions")

    if not planned:
        _add("get_match_summary", {"clip_id": cid}, "Load full match tactical overview & data quality")
        _add("query_team_stats", {"clip_id": cid}, "Compare Team A vs Team B spacing and open-look metrics")
        _add_preset("match_summary")
        _add_preset("player_leaderboard")

    return planned, rec_presets


class DeferredPreviewBackend(InferenceBackend):
    """UI preview stub making ZERO external HTTP calls (Phase 1 default)."""

    mode: str = "ui_preview_deferred"

    def handle_chat(
        self,
        engine: StatsEngine,
        clip_id: str | None,
        message: str,
        config: ModelConfig,
    ) -> dict[str, Any]:
        """Plan deterministic tools for ``message`` without making any network calls."""
        cid_clean: str | None = None
        if clip_id is not None and str(clip_id).strip():
            cid_clean = engine.validate_clip_id(str(clip_id))

        planned_tools, rec_presets = _plan_tools_for_message(cid_clean, message)

        snapshot_bytes = 0
        quality: dict[str, Any] | None = None
        if cid_clean is not None:
            try:
                snap = engine.build_compact_snapshot(cid_clean)
                snapshot_bytes = len(
                    json.dumps(snap, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
                )
                quality = snap.get("quality")
            except (FileNotFoundError, ValueError):
                snapshot_bytes = 0
                quality = None

        rt_info = MODEL_RUNTIME_PRESETS.get(config.runtime, MODEL_RUNTIME_PRESETS["ollama"])
        plan_lines = "\n".join(
            f"- `{t['tool']}({json.dumps(t['arguments'], ensure_ascii=False)})` — {t['reason']}"
            for t in planned_tools
        )
        preset_labels = {p["id"]: f"{p['title_zh']} (`{p['id']}`)" for p in PRESET_CATALOG}
        rec_lines = ", ".join(preset_labels.get(pid, f"`{pid}`") for pid in rec_presets)

        prompt_preview = " ".join(str(message or "").split()) or "(empty)"
        md = (
            f"### 模型界面已就绪 · 推理后端暂未接入 (UI Preview · Deferred)\n\n"
            f"- **Selected Runtime / Model**: `{rt_info['label']}` · `{config.model}`\n"
            f"- **Configured Endpoint (Not Called)**: `{config.base_url}` "
            f"(temp=`{config.temperature}`, max_tool_steps=`{config.max_tool_steps}`)\n"
            f"- **Active Match Context**: `{cid_clean or 'None'}` "
            f"(Compact SQLite Snapshot: **{snapshot_bytes} bytes** · {len(TOOL_SCHEMAS)} allowlisted tools)\n"
            f"- **User Prompt**: {prompt_preview}\n\n"
            f"#### Planned Tool Calls (Preview Only — Zero External HTTP Calls Made)\n"
            f"{plan_lines}\n\n"
            f"#### Run Deterministic Analytics Now (100% Real SQLite)\n"
            f"当前阶段仅展示模型配置与工具调用规划预览；如需立即获取真实统计结果，请点击左侧预设分析：{rec_lines}。\n"
        )

        return {
            "ok": True,
            "mode": self.mode,
            "clip_id": cid_clean,
            "model_config": config.to_dict(),
            "planned_tools": planned_tools,
            "compact_snapshot_bytes": snapshot_bytes,
            "assistant_markdown": md,
            "tables": [],
            "charts": [],
            "citations": [],
            "tool_trace": [],
            "quality": quality,
            "cards": [],
            "recommended_presets": rec_presets,
        }
