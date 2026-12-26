"""
sql_agent.py — Task 10: Autonomous Text-to-SQL Agent (Industry Level)

A LangChain agent with one tool, `run_sql`:

    1. The model gets the live database schema and the user's question, and
       calls `run_sql` with a query it wrote.
    2. The tool rejects anything that is not a single SELECT statement and runs
       the query over a **read-only** SQLite connection.
    3. Self-Correction: a database error (bad column name, syntax error, ...) is
       returned to the model together with the current schema, and the model
       rewrites the query. After `max_retries` failed queries the run stops with a clear error.
    4. The model answers in plain English, based on the returned rows.
    5. BONUS: numeric results can also be drawn by the chart tool.

Every result has a `mode` ("llm" or "demo") and a `status`:
    answered     the query ran and `rows` holds its result
    unsupported  the question was not translated into a query
    blocked      the read-only guard rejected the query
    failed       no valid query within the retry budget

Without an API key the agent runs in demo mode: the same LangChain agent, driven
by a lookup of a few example questions instead of an LLM (see `demo_model.py`).
"""

import json
import os
import re
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from langgraph.errors import GraphRecursionError

from chart_tool import generate_chart
from database import BUSINESS_RULES, DB_PATH, create_database, get_read_only_connection, get_schema_description
from demo_model import DemoSQLModel

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
from shared.llm import build_chat_model, model_name_for, resolve_provider  # noqa: E402

MODE_LLM = "llm"
MODE_DEMO = "demo"
MODE_LABELS = {
    MODE_LLM: "LLM agent",
    MODE_DEMO: "DEMO - no LLM API key configured, only the built-in example questions are supported",
}

MAX_ROWS_FOR_MODEL = 50     # rows shown to the model; the caller always gets every row
QUERY_TIMEOUT_SECONDS = 10

# Quoted text and comments are removed before the keyword check, so a value such as
# 'Update pending' does not look like an UPDATE statement.
_QUOTED_OR_COMMENT = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|--[^\n]*|/\*.*?\*/", re.DOTALL)
_READ_STATEMENT = re.compile(r"^[\s(]*(SELECT|WITH)\b", re.IGNORECASE)
_WRITE_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE\s+INTO|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """You are a data analyst who answers questions about a SQLite e-commerce database.

Rules:
- Get every number from the run_sql tool. Never answer from memory and never invent rows.
- Write one SQLite SELECT statement per call (a WITH clause is allowed). Anything else, such as PRAGMA or a
  write, ends the run.
- If the tool returns a database error, fix the query and call the tool again.
- If the database cannot answer the question, say so and do not call the tool.
- After the query succeeds, answer the question in one to three plain sentences.

Business rules:
{business_rules}

Database schema:
{schema}
"""


class ReadOnlyViolation(Exception):
    """Raised when the model attempts anything other than a single SELECT statement."""


class RetryBudgetExhausted(Exception):
    """Raised when the model used up its attempts without producing a valid query."""


def validate_read_only(sql: str) -> None:
    """First of the two read-only layers; the second one is SQLite's `mode=ro` connection."""
    bare_sql = _QUOTED_OR_COMMENT.sub(" ", sql)
    if not _READ_STATEMENT.match(bare_sql):
        raise ReadOnlyViolation(f"Only SELECT statements are permitted. Rejected: {sql}")
    if _WRITE_KEYWORDS.search(bare_sql):
        raise ReadOnlyViolation(f"Query contains a disallowed write/DDL keyword. Rejected: {sql}")
    if ";" in bare_sql.strip().rstrip(";"):
        raise ReadOnlyViolation(f"Only one statement per query is permitted. Rejected: {sql}")


@dataclass
class _QueryLog:
    """What happened in the `run_sql` tool during one question."""

    attempts: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    sql: Optional[str] = None  # last query that succeeded
    rows: List[Tuple] = field(default_factory=list)
    columns: List[str] = field(default_factory=list)


class SQLAgent:
    def __init__(self, db_path: str = DB_PATH, llm_provider: str = "auto", model_name: Optional[str] = None,
                 max_retries: int = 3, llm: Optional[BaseChatModel] = None):
        """
        Args:
            llm_provider: "auto" (first provider with a key), "openai", "gemini" or "groq".
            model_name: override the provider's default chat model.
            max_retries: how many failed queries are allowed per question.
            llm: a ready LangChain chat model; built from the provider settings by default.
        """
        create_database(db_path)
        self.db_path = db_path
        self.max_retries = max_retries
        self.schema = get_schema_description(db_path)
        self.provider = resolve_provider(llm_provider) if llm is None else "custom"
        self.model_name = model_name
        self.mode = MODE_LLM
        if llm is not None:
            self.llm = llm
        elif self.provider:
            self.model_name = model_name_for(self.provider, model_name)
            self.llm = build_chat_model(self.provider, self.model_name)
        else:
            self.mode = MODE_DEMO
            self.llm = DemoSQLModel(column_names=self._column_names())

    @property
    def mode_label(self) -> str:
        return MODE_LABELS[self.mode]

    def _column_names(self) -> List[str]:
        with closing(get_read_only_connection(self.db_path)) as conn:
            return [row[0] for row in conn.execute(
                "SELECT DISTINCT c.name FROM sqlite_master t JOIN pragma_table_info(t.name) c WHERE t.type = 'table'"
            )]

    # ------------------------------------------------------------------ #
    # Execution
    # ------------------------------------------------------------------ #
    def execute(self, sql: str) -> Tuple[List[Tuple], List[str]]:
        """Validate and run one read-only query; returns (rows, column names)."""
        validate_read_only(sql)
        with closing(get_read_only_connection(self.db_path)) as conn:
            deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS
            conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
            cursor = conn.execute(sql)
            return cursor.fetchall(), [column[0] for column in cursor.description]

    def _build_tool(self, log: _QueryLog) -> BaseTool:
        @tool
        def run_sql(query: str) -> str:
            """Run one read-only SQLite SELECT query. Returns the rows as JSON, or the database error to fix."""
            log.attempts.append(query)
            try:
                rows, columns = self.execute(query)
            except sqlite3.Error as exc:
                log.errors.append(str(exc))
                if len(log.errors) >= self.max_retries:
                    raise RetryBudgetExhausted(str(exc)) from exc
                # Models look up the real column names before a second try. PRAGMA is blocked, so send them here.
                return (f"DATABASE ERROR: {exc}\nFix the query and call run_sql again. "
                        f"Current schema:\n{get_schema_description(self.db_path)}")
            log.sql, log.rows, log.columns = query, rows, columns
            return json.dumps({"columns": columns, "row_count": len(rows), "rows": rows[:MAX_ROWS_FOR_MODEL]},
                              default=str)

        return run_sql

    # ------------------------------------------------------------------ #
    # Full pipeline
    # ------------------------------------------------------------------ #
    def run(self, question: str, want_chart: bool = False, chart_type: str = "bar") -> Dict:
        """Question -> SQL -> execution (with self-correction) -> answer. Never raises on bad SQL."""
        log = _QueryLog()
        agent = create_agent(
            self.llm,
            tools=[self._build_tool(log)],
            system_prompt=SYSTEM_PROMPT.format(business_rules=BUSINESS_RULES, schema=self.schema),
        )
        try:
            # Two graph steps per tool call: enough for every retry plus a few follow-up queries.
            state = agent.invoke({"messages": [("user", question)]},
                                 config={"recursion_limit": 2 * (self.max_retries + 5)})
        except ReadOnlyViolation as exc:
            # Never retry a permissions violation -- fail closed immediately.
            return self._result(question, "blocked", log, error=str(exc),
                                summary="Query blocked: the agent is restricted to read-only SELECT statements.")
        except (RetryBudgetExhausted, GraphRecursionError) as exc:
            return self._result(question, "failed", log, error=str(exc),
                                summary=f"No valid query after {len(log.attempts)} attempt(s). Last error: {exc}")

        answer = str(state["messages"][-1].text).strip()
        if log.sql is None:
            return self._result(question, "unsupported", log, summary=answer or "The question could not be translated.")

        result = self._result(question, "answered", log, summary=answer or self._describe_rows(log))
        if want_chart and log.rows:
            try:
                result["chart_path"] = generate_chart(log.rows, log.columns, chart_type=chart_type, title=question[:60])
            except ValueError as exc:  # the result has no numeric column to plot
                result["chart_error"] = str(exc)
        return result

    def _result(self, question: str, status: str, log: _QueryLog, summary: str, error: Optional[str] = None) -> Dict:
        answered = status == "answered"
        result = {
            "question": question,
            "mode": self.mode,
            "provider": self.provider,
            "model": self.model_name,
            "status": status,
            "sql": log.sql if answered else (log.attempts[-1] if log.attempts else None),
            "attempts": log.attempts,
            "failed_attempts": len(log.errors),
            "columns": log.columns if answered else [],
            "rows": log.rows if answered else [],
            "summary": summary,
        }
        if error:
            result["error"] = error
        return result

    @staticmethod
    def _describe_rows(log: _QueryLog) -> str:
        if not log.rows:
            return "The query returned no results."
        preview = ", ".join(str(row) for row in log.rows[:5])
        more = f" (+{len(log.rows) - 5} more rows)" if len(log.rows) > 5 else ""
        return f"Found {len(log.rows)} row(s). Columns: {log.columns}. Sample: {preview}{more}"
