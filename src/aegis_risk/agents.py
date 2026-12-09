import os
from typing import List, TypedDict

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from aegis_risk.config import settings
from aegis_risk.rag import PolicyRAG
from aegis_risk.schemas import QuantitativeResult


class RiskState(TypedDict):
    quant_metrics: dict
    quant_summary: str
    policy_citations: List[str]
    decision: str
    final_memo: str


class UnderwritingCommittee:
    """3-node LangGraph underwriting committee backed by LangChain PolicyRAG."""

    def __init__(self, policy_rag: PolicyRAG) -> None:
        load_dotenv(settings.project_root / ".env")
        self.policy_rag = policy_rag
        self.graph = self._build_graph()

    def _quant_analyst(self, state: RiskState) -> dict:
        m = state["quant_metrics"]
        summary = (
            f"Applicant {m['sk_id_curr']} | Score: {m['credit_score']} | "
            f"XGB PD: {m['xgb_pd']:.2%} | Expected Loss: ${m['expected_loss_usd']:,.2f} | "
            f"GNN Ring Prob: {m['gnn_ring_prob']:.2%} | Top SHAP: {m['top_shap_drivers']}"
        )
        return {"quant_summary": summary}

    def _policy_compliance(self, state: RiskState) -> dict:
        m = state["quant_metrics"]
        query = f"PD {m['xgb_pd']:.2%} expected loss adverse action GNN {m['gnn_ring_prob']:.2%}"
        return {"policy_citations": self.policy_rag.retrieve(query, top_k=2)}

    def _cro_decision(self, state: RiskState) -> dict:
        m = state["quant_metrics"]
        citations = "\n".join(state["policy_citations"])

        if m["gnn_ring_prob"] > 0.70 or m["vae_anomaly_score"] > 1.0:
            decision = "ESCALATE_SAR"
        elif m["xgb_pd"] <= 0.12:
            decision = "MANUAL_REVIEW_APPROVE_WITH_CONDITIONS"
        else:
            decision = "DECLINE_WITH_ADVERSE_ACTION"

        if os.getenv("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI

            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a Chief Risk Officer. Write a concise 5-line underwriting decision memo."),
                ("human", "Decision: {decision}\nQuant Summary: {quant_summary}\nPolicy Clauses:\n{citations}"),
            ])
            chain = prompt | ChatOpenAI(model="gpt-4o-mini", temperature=0)
            memo = chain.invoke({
                "decision": decision,
                "quant_summary": state["quant_summary"],
                "citations": citations,
            }).content
        else:
            memo = f"DECISION: {decision}\nQUANT: {state['quant_summary']}\nPOLICIES:\n{citations}"

        return {"decision": decision, "final_memo": memo}

    def _build_graph(self):
        workflow = StateGraph(RiskState)
        workflow.add_node("quant_analyst", self._quant_analyst)
        workflow.add_node("policy_compliance", self._policy_compliance)
        workflow.add_node("cro_decision", self._cro_decision)

        workflow.add_edge(START, "quant_analyst")
        workflow.add_edge("quant_analyst", "policy_compliance")
        workflow.add_edge("policy_compliance", "cro_decision")
        workflow.add_edge("cro_decision", END)
        return workflow.compile()

    def review(self, quant: QuantitativeResult) -> dict:
        return self.graph.invoke({"quant_metrics": quant.model_dump()})
