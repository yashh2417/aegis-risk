from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

from aegis_risk.agents import UnderwritingCommittee
from aegis_risk.rag import PolicyRAG
from aegis_risk.schemas import ApplicantRequest, HealthResponse, QuantitativeResult, UnderwritingResponse
from aegis_risk.scoring import RiskScoringEngine

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    scoring_engine = RiskScoringEngine()
    policy_rag = PolicyRAG()
    committee = UnderwritingCommittee(policy_rag)
    state["scoring"] = scoring_engine
    state["committee"] = committee
    yield
    state.clear()


app = FastAPI(
    title="AegisRisk Inference API",
    version="0.1.0",
    description="Credit & Fraud Risk Inference API combining Classical ML, SHAP, LangChain RAG, and LangGraph Agents.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        models_loaded=["nb01_scorecard", "nb02_xgboost_shap_iforest", "nb05_langchain_rag", "langgraph_committee"],
    )


@app.post("/score", response_model=QuantitativeResult)
def score_applicant(req: ApplicantRequest) -> QuantitativeResult:
    try:
        return state["scoring"].score(req)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/underwrite", response_model=UnderwritingResponse)
def underwrite_applicant(req: ApplicantRequest) -> UnderwritingResponse:
    try:
        quant = state["scoring"].score(req)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not quant.route_to_agents and not req.force_committee:
        decision = "AUTO_APPROVE" if quant.xgb_pd < 0.05 else "AUTO_DECLINE"
        return UnderwritingResponse(quantitative=quant, decision=decision)

    agent_result = state["committee"].review(quant)
    return UnderwritingResponse(
        quantitative=quant,
        decision=agent_result["decision"],
        quant_summary=agent_result["quant_summary"],
        policy_citations=agent_result["policy_citations"],
        final_memo=agent_result["final_memo"],
    )
