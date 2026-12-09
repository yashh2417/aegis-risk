from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ApplicantRequest(BaseModel):
    """Score either an existing applicant ID from parquet or a custom feature dict."""

    sk_id_curr: Optional[int] = Field(
        default=None,
        description="Existing Home Credit SK_ID_CURR to look up from processed data.",
    )
    features: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional raw applicant feature dictionary.",
    )
    vae_anomaly_score: float = Field(default=0.25, ge=0.0)
    gnn_ring_prob: float = Field(default=0.12, ge=0.0, le=1.0)
    force_committee: bool = Field(
        default=False,
        description="If true, always run the LangGraph committee even outside the gray zone.",
    )


class QuantitativeResult(BaseModel):
    sk_id_curr: int
    credit_score: float
    lr_pd: float
    xgb_pd: float
    expected_loss_usd: float
    is_outlier: bool
    vae_anomaly_score: float
    gnn_ring_prob: float
    top_shap_drivers: Dict[str, float]
    route_to_agents: bool


class UnderwritingResponse(BaseModel):
    quantitative: QuantitativeResult
    decision: str
    quant_summary: Optional[str] = None
    policy_citations: List[str] = Field(default_factory=list)
    final_memo: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    models_loaded: List[str]
