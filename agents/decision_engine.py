import json
from pydantic import BaseModel
from tools.llm_helper import call_structured_llm

class RootCauseItem(BaseModel):
    driver: str
    evidence: str

class RecommendedActionItem(BaseModel):
    action_title: str
    policy_reference: str
    estimated_impact: str
    risk_level: str

class DecisionBriefSchema(BaseModel):
    executive_summary: str
    root_causes: list[RootCauseItem]
    recommended_actions: list[RecommendedActionItem]

def generate_decision_brief(
    question: str,
    sql_result: dict,
    python_metrics: dict,
    docs: list[dict],
) -> dict:
    prompt = f"""You are an Autonomous Business Intelligence & Decision-Making Engine.
Synthesize the SQL output, deterministic Python calculations, and internal policy documents into an executive decision report.

User Question:
{question}

SQL Data Output (JSON):
{json.dumps(sql_result['records'], indent=2)}

Deterministic Python KPI & Scenario Simulations (JSON):
{json.dumps(python_metrics, indent=2)}

Retrieved Internal Documents (JSON):
{json.dumps(docs, indent=2)}

Rules:
- Use exact figures from the SQL output and Python simulations.
- Cite exact document sources in policy_reference (e.g., "SOP-FIN-04: Discount Governance").
- Return ONLY a valid JSON object matching this exact schema:
{{
  "executive_summary": "2-3 sentence direct answer with exact numbers.",
  "root_causes": [
    {{"driver": "string", "evidence": "exact metric or document citation"}}
  ],
  "recommended_actions": [
    {{
      "action_title": "string",
      "policy_reference": "exact document source",
      "estimated_impact": "quantified impact from Python simulations or SQL",
      "risk_level": "Low | Medium | High"
    }}
  ]
}}"""

    brief = call_structured_llm(prompt, DecisionBriefSchema, temperature=0.1)
    return brief.model_dump()
