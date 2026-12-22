import re
import duckdb
from pydantic import BaseModel
from config import DUCKDB_PATH
from tools.llm_helper import call_structured_llm

FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA)\b",
    re.IGNORECASE,
)

class SQLQueryOutput(BaseModel):
    sql: str

def get_dynamic_schema(db_path: str = DUCKDB_PATH) -> str:
    con = duckdb.connect(db_path, read_only=True)
    try:
        tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
        schema_parts = []
        for tbl in tables:
            cols = con.execute(f"DESCRIBE {tbl}").fetchall()
            col_lines = [f"- {c[0]} ({c[1]})" for c in cols]
            sample = con.execute(f"SELECT * FROM {tbl} LIMIT 2").df().to_dict(orient="records")
            schema_parts.append(
                f"Table: {tbl}\nColumns:\n" + "\n".join(col_lines) + f"\nSample rows: {sample}"
            )
        return "\n\n".join(schema_parts)
    finally:
        con.close()

def _clean_sql(raw: str) -> str:
    cleaned = re.sub(r"```(?:sql)?", "", raw, flags=re.IGNORECASE).replace("```", "").strip()
    cleaned = re.sub(r"^\s*(--[^\n]*\n|/\*[\s\S]*?\*/\s*)*", "", cleaned).strip()
    if ";" in cleaned:
        cleaned = cleaned.split(";")[0].strip() + ";"
    return cleaned

def _validate_readonly_sql(sql: str) -> str:
    cleaned = _clean_sql(sql)
    upper_sql = cleaned.upper()
    if not (upper_sql.startswith("SELECT") or upper_sql.startswith("WITH")):
        raise ValueError(f"Blocked non-SELECT SQL: {cleaned}")
    if FORBIDDEN_KEYWORDS.search(cleaned):
        raise ValueError(f"Blocked mutating keyword in SQL: {cleaned}")
    return cleaned

def run_sql_analysis(question: str, db_path: str = DUCKDB_PATH) -> dict:
    schema_info = get_dynamic_schema(db_path)
    prompt = f"""You are an expert DuckDB SQL Analyst.
Write a single read-only SELECT query to answer the business question using ONLY this live database schema:
{schema_info}

Rules:
- Return ONLY a JSON object: {{"sql": "SELECT ..."}}
- Use ONLY read-only SELECT or WITH ... SELECT statements.
- Aggregate clearly so numbers are easy to inspect.

Question: {question}"""

    parsed = call_structured_llm(prompt, SQLQueryOutput, temperature=0.0)
    sql = _validate_readonly_sql(parsed.sql)

    con = duckdb.connect(db_path, read_only=True)
    try:
        df = con.execute(sql).df()
    except Exception as e:
        fix_prompt = f"""Fix this DuckDB SQL error and return ONLY JSON {{"sql": "SELECT ..."}}.
Broken SQL: {sql}
Error: {str(e)}
Schema: {schema_info}"""
        fixed = call_structured_llm(fix_prompt, SQLQueryOutput, temperature=0.0)
        sql = _validate_readonly_sql(fixed.sql)
        df = con.execute(sql).df()
    finally:
        con.close()

    return {"sql": sql, "dataframe": df, "records": df.to_dict(orient="records")}
