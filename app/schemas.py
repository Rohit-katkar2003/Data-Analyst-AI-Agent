from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class Insight(BaseModel):
    title: str
    what: str = ""
    why: str = ""
    impact: str = ""
    action: str = ""
    confidence: str = "medium"
    evidence: list[str] = Field(default_factory=list)
    grounded: Optional[bool] = None
    unsupported_numbers: list[str] = Field(default_factory=list)


class InsightBundle(BaseModel):
    headline: str = ""
    insights: list[Insight] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    grounded: Optional[bool] = None
    unsupported_numbers: list[str] = Field(default_factory=list)


class ChartSpec(BaseModel):
    id: str
    title: str
    subtitle: str = ""
    category: str = "overview"
    insight: str = ""
    figure: dict[str, Any]


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    result_preview: str = ""
    step: Optional[int] = None


class AnalysisResponse(BaseModel):
    success: bool = True
    insights: InsightBundle = Field(default_factory=InsightBundle)
    insights_markdown: str = ""
    charts: list[ChartSpec] = Field(default_factory=list)
    data_quality_score: float = 0.0
    quality_breakdown: dict[str, float] = Field(default_factory=dict)
    execution_time: float = 0.0
    total_rows: int = 0
    total_columns: int = 0
    missing_count: int = 0
    duplicate_rows: int = 0
    summary: str = ""
    agent_answer: str = ""
    tool_trace: list[ToolCall] = Field(default_factory=list)
    tool_catalogue: list[dict[str, Any]] = Field(default_factory=list)
    mcp: dict[str, Any] = Field(default_factory=dict)
    report_id: str = ""
    report_path: str = ""
    trace_id: str = ""
    trace_url: Optional[str] = None
    timings: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    provider: str = ""
    model: str = ""
    chart_count: int = 0
    tool_call_count: int = 0


class DatasetPreview(BaseModel):
    dataset_id: str
    rows: int
    columns: int
    column_names: list[str]
    dtypes: dict[str, str]
    preview: list[dict[str, Any]]
    missing_cells: int
    quality: dict[str, float]


class EvalRunRequest(BaseModel):
    limit: Optional[int] = Field(None, ge=1, le=50)
    judge: bool = False
    dataset_path: Optional[str] = None


class EvalRunResponse(BaseModel):
    run_id: str
    status: str


class AnalysisRequest(BaseModel):
    user_query: str = Field(..., description="The business question to analyze")
    file_path: Optional[str] = Field(None, description="Path to the CSV file")
    include_visualizations: bool = Field(True, description="Whether to include visualizations")


class LLMConfigRequest(BaseModel):
    """A user-supplied OpenAI-compatible endpoint (never persisted)."""

    api_key: str = ""
    base_url: str = ""
    model: str = ""


class LLMModelsResponse(BaseModel):
    models: list[str] = Field(default_factory=list)
    source: Optional[str] = None
    error: Optional[str] = None


class LLMVerifyResponse(BaseModel):
    ok: bool
    model: str = ""
    reply: str = ""
    error: Optional[str] = None
