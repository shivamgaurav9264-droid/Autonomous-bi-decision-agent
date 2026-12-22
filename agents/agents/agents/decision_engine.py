import json
from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL

client = Groq(api_key=GROQ_API_KEY)

def generate_decision_brief(question: str, sql_result: dict, docs: list[dict]) -> dict:
    prompt = f"""You are an Autonomous Business Intelligence & Decision-Making Engine.
Analyze the SQL query results and internal company documents to produce a verified executive decision report.

User Question:
{question}

SQL Query Executed:
{sql_result['sql']}

SQL Data Output (JSON):
{json.dumps(sql_result['records'], indent=2)}

Retrieved Internal Documents (JSON):
{json.dumps(docs, indent=2)}

Respond ONLY in valid JSON with this exact schema:
{{
  "executive_summary": "2-3 sentence direct answer with exact figures from SQL.",
  "root_causes": [
    {{"driver": "string", "evidence": "exact metric or document citation"}}
  ],
  "recommended_actions": [
    {{
      "action_title": "string",
      "policy_reference": "exact document source",
      "estimated_impact": "quantified margin or cost improvement",
      "risk_level": "Low | Medium | High"
    }}
  ],
  "verification_status": "PASS if all numbers match SQL output and citations match retrieved documents, else WARN"
}}"""

    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)