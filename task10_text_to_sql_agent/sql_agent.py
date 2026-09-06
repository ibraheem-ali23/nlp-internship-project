"""
sql_agent.py — Task 10: Autonomous Text-to-SQL Agent (Industry Level)

Pipeline:
    1. Translate a natural-language question into a SQL query via an LLM
       (OpenAI by default), grounded on the live database schema.
    2. Execute the query against the mock SQLite database over a **read-only**
       connection (enforced at the OS/driver level, not just by prompt).
    3. Self-Correction: if execution raises an error (bad column name, syntax
       error, etc.), feed the error message back to the LLM and ask it to
       rewrite the query. Retries up to `max_retries` times without crashing.
    4. Summarize the results in plain English.
    5. BONUS: optionally route numeric results to the chart tool instead of
       (or alongside) a text summary.

Without an OPENAI_API_KEY set, `SQLAgent` runs in a deterministic "mock LLM"
mode using a small set of pattern-matched translations, so the whole pipeline
(execution, self-correction, summarization, charting) can still be exercised
end-to-end for demo/testing purposes.
"""

import os
import re
import sqlite3
from typing import Dict, List, Optional, Tuple

from chart_tool import generate_chart
from database import DB_PATH, create_database, get_read_only_connection, get_schema_description

# Only SELECT statements are ever allowed to reach the database.
_WRITE_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|PRAGMA)\b", re.IGNORECASE
)


class ReadOnlyViolation(Exception):
    """Raised when the agent (or the LLM) attempts a non-SELECT statement."""


class SQLAgent:
    def __init__(self, db_path: str = DB_PATH, model_name: str = "gpt-4o-mini", max_retries: int = 3):
        create_database(db_path)
        self.db_path = db_path
        self.model_name = model_name
        self.max_retries = max_retries
        self.schema = get_schema_description(db_path)

    # ------------------------------------------------------------------ #
    # NL -> SQL translation (LLM or mock fallback)
    # ------------------------------------------------------------------ #
    def _llm_available(self) -> bool:
        return bool(os.environ.get("OPENAI_API_KEY"))

    def nl_to_sql(self, question: str, previous_error: Optional[str] = None, previous_sql: Optional[str] = None) -> str:
        if self._llm_available():
            return self._nl_to_sql_llm(question, previous_error, previous_sql)
        return self._nl_to_sql_mock(question, previous_error, previous_sql)

    def _nl_to_sql_llm(self, question: str, previous_error: Optional[str], previous_sql: Optional[str]) -> str:
        from openai import OpenAI

        client = OpenAI()
        system_prompt = (
            "You are a SQL generation agent for a SQLite database. You may ONLY "
            "write SELECT statements -- never INSERT, UPDATE, DELETE, DROP, ALTER, "
            "or any other write/DDL statement. Return ONLY the raw SQL query, with "
            "no markdown formatting, no explanation, no semicolon-separated multiple "
            f"statements.\n\nDatabase schema:\n{self.schema}"
        )
        user_prompt = f"Question: {question}"
        if previous_error and previous_sql:
            user_prompt += (
                f"\n\nYour previous attempt was:\n{previous_sql}\n"
                f"It failed with this database error:\n{previous_error}\n"
                "Fix the query and return only the corrected SQL."
            )

        response = client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0,
        )
        sql = response.choices[0].message.content.strip()
        return self._strip_markdown_fences(sql)

    @staticmethod
    def _strip_markdown_fences(sql: str) -> str:
        sql = re.sub(r"^```(sql)?", "", sql.strip(), flags=re.IGNORECASE)
        sql = re.sub(r"```$", "", sql.strip())
        return sql.strip().rstrip(";")

    def _nl_to_sql_mock(self, question: str, previous_error: Optional[str] = None,
                        previous_sql: Optional[str] = None) -> str:
        """
        Deterministic fallback translator used when no LLM key is configured,
        so the rest of the pipeline (execution, self-correction, summarization)
        remains fully runnable for demo/testing purposes.

        When `previous_error` is supplied (i.e. we're being asked to
        self-correct), it applies simple, transparent fixes -- e.g. an
        "no such column" error naming a typo'd column gets corrected to the
        closest real column name -- to demonstrate the self-correction loop
        actually converging, even without a real LLM in the loop.
        """
        if previous_error and previous_sql:
            match = re.search(r"no such column:\s*(\w+)", previous_error, re.IGNORECASE)
            if match:
                bad_col = match.group(1)
                known_columns = {
                    "salray": "salary", "salaris": "salary", "frist_name": "first_name",
                }
                fixed_col = known_columns.get(bad_col.lower())
                if fixed_col:
                    return re.sub(rf"\b{re.escape(bad_col)}\b", fixed_col, previous_sql, flags=re.IGNORECASE)
            # Unknown error type in mock mode -- fall back to a safe generic query.
            return "SELECT * FROM employees LIMIT 5"

        q = question.lower()
        if "total salary" in q and "department" in q:
            return (
                "SELECT d.department_name, SUM(e.salary) as total_salary "
                "FROM employees e JOIN departments d ON e.department_id = d.department_id "
                "GROUP BY d.department_name"
            )
        if "highest" in q and "salary" in q:
            return "SELECT first_name, last_name, salary FROM employees ORDER BY salary DESC LIMIT 1"
        if "how many employees" in q or "count of employees" in q or "number of employees" in q:
            return "SELECT COUNT(*) as employee_count FROM employees"
        if "total sales" in q or "sales by employee" in q:
            return (
                "SELECT e.first_name || ' ' || e.last_name as employee_name, SUM(s.amount) as total_sales "
                "FROM sales s JOIN employees e ON s.employee_id = e.employee_id "
                "GROUP BY employee_name ORDER BY total_sales DESC"
            )
        if "salray" in q or "salaris" in q:  # intentionally trigger self-correction demo
            return "SELECT first_name, last_name, salray FROM employees"
        # generic fallback
        return "SELECT * FROM employees LIMIT 5"

    # ------------------------------------------------------------------ #
    # Execution with self-correction
    # ------------------------------------------------------------------ #
    def _validate_read_only(self, sql: str) -> None:
        if not sql.strip().upper().lstrip("(").startswith("SELECT"):
            raise ReadOnlyViolation(f"Only SELECT statements are permitted. Rejected: {sql}")
        if _WRITE_KEYWORDS.search(sql):
            raise ReadOnlyViolation(f"Query contains a disallowed write/DDL keyword. Rejected: {sql}")

    def _execute(self, sql: str) -> Tuple[List[Tuple], List[str]]:
        self._validate_read_only(sql)
        conn = get_read_only_connection(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute(sql)
            rows = cur.fetchall()
            columns = [desc[0] for desc in cur.description] if cur.description else []
            return rows, columns
        finally:
            conn.close()

    def run(self, question: str, want_chart: bool = False, chart_type: str = "bar") -> Dict:
        """
        Full pipeline: NL -> SQL -> execute (with self-correction retries) -> summarize.
        Never raises on bad SQL from the LLM -- it retries or reports a clear failure.
        """
        sql = self.nl_to_sql(question)
        attempts = []
        last_error = None

        for attempt in range(1, self.max_retries + 1):
            attempts.append(sql)
            try:
                rows, columns = self._execute(sql)
                result = {
                    "question": question,
                    "sql": sql,
                    "attempts": attempts,
                    "rows": rows,
                    "columns": columns,
                    "summary": self._summarize(question, rows, columns),
                }
                if want_chart and rows:
                    try:
                        chart_path = generate_chart(rows, columns, chart_type=chart_type, title=question[:60])
                        result["chart_path"] = chart_path
                    except Exception as chart_exc:
                        result["chart_error"] = str(chart_exc)
                return result

            except ReadOnlyViolation as exc:
                # Never retry a permissions violation -- fail closed immediately.
                return {
                    "question": question,
                    "sql": sql,
                    "attempts": attempts,
                    "error": str(exc),
                    "summary": "Query blocked: the agent is restricted to read-only SELECT statements.",
                }

            except sqlite3.Error as exc:
                last_error = str(exc)
                print(f"[sql_agent] Attempt {attempt} failed: {last_error}. Retrying with self-correction...")
                if attempt < self.max_retries:
                    sql = self.nl_to_sql(question, previous_error=last_error, previous_sql=sql)

        return {
            "question": question,
            "sql": sql,
            "attempts": attempts,
            "error": last_error,
            "summary": f"Failed to produce a valid query after {self.max_retries} attempts. Last error: {last_error}",
        }

    @staticmethod
    def _summarize(question: str, rows: List[Tuple], columns: List[str]) -> str:
        if not rows:
            return "The query returned no results."
        preview = ", ".join(str(r) for r in rows[:5])
        more = f" (+{len(rows) - 5} more rows)" if len(rows) > 5 else ""
        return (
            f"Found {len(rows)} row(s) for '{question}'. "
            f"Columns: {columns}. Sample: {preview}{more}"
        )


if __name__ == "__main__":
    agent = SQLAgent()

    print("=== Demo 1: normal query ===")
    result = agent.run("What is the total salary per department?", want_chart=True)
    print(result["sql"])
    print(result["summary"])
    if "chart_path" in result:
        print("Chart saved to:", result["chart_path"])

    print("\n=== Demo 2: self-correction (deliberately bad column name) ===")
    result = agent.run("Show me the salray of employees")
    print("Attempts made:", len(result["attempts"]))
    for i, sql in enumerate(result["attempts"], 1):
        print(f"  Attempt {i}: {sql}")
    print(result["summary"])

    print("\n=== Demo 3: read-only enforcement ===")
    # Simulate an LLM trying to sneak in a write statement:
    try:
        agent._validate_read_only("DELETE FROM employees WHERE employee_id = 1")
    except ReadOnlyViolation as e:
        print("Blocked as expected:", e)
