"""
demo_model.py — Offline stand-in for the LLM, used when no API key is configured.

`DemoSQLModel` is NOT a language model. It recognises a fixed list of example
questions and answers everything else with a clear "unsupported" message, so a
demo run can never return rows that do not belong to the question.

It implements LangChain's chat-model interface, which means the demo mode and
the real LLM go through exactly the same agent, tool and retry code.
"""

import difflib
import re
from typing import Any, List, Optional
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_SOLD = "o.status IN ('completed', 'shipped')"

DEMO_QUERIES = {
    "What is the total revenue per category?": (
        "SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue "
        "FROM order_items oi JOIN orders o ON o.order_id = oi.order_id "
        "JOIN products p ON p.product_id = oi.product_id "
        f"WHERE {_SOLD} GROUP BY p.category ORDER BY revenue DESC"
    ),
    "Who are the top 5 customers by total spending?": (
        "SELECT c.first_name, c.last_name, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_spent "
        "FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
        "JOIN order_items oi ON oi.order_id = o.order_id "
        f"WHERE {_SOLD} GROUP BY c.customer_id ORDER BY total_spent DESC LIMIT 5"
    ),
    "What was the monthly revenue in 2025?": (
        "SELECT strftime('%Y-%m', o.order_date) AS month, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue "
        "FROM orders o JOIN order_items oi ON oi.order_id = o.order_id "
        f"WHERE {_SOLD} AND o.order_date BETWEEN '2025-01-01' AND '2025-12-31' "
        "GROUP BY month ORDER BY month"
    ),
    "How many orders are there per status?": (
        "SELECT status, COUNT(*) AS order_count FROM orders GROUP BY status ORDER BY order_count DESC"
    ),
    "How many customers do we have?": "SELECT COUNT(*) AS customer_count FROM customers",
    # Deliberately misspelled column: demonstrates the self-correction loop without an LLM.
    "Show the price of each product (self-correction demo)": "SELECT product_name, unit_prise FROM products",
}


def _normalize(question: str) -> str:
    return " ".join(re.findall(r"\w+", question.lower()))


_QUERY_BY_QUESTION = {_normalize(question): sql for question, sql in DEMO_QUERIES.items()}


class DemoSQLModel(BaseChatModel):
    """Deterministic chat model that only knows the questions in `DEMO_QUERIES`."""

    column_names: List[str]
    tool_name: str = "run_sql"

    @property
    def _llm_type(self) -> str:
        return "demo-sql-lookup"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "DemoSQLModel":
        return self

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages))])

    def _reply(self, messages: List[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if not isinstance(last, ToolMessage):
            sql = _QUERY_BY_QUESTION.get(_normalize(str(last.content)))
            return self._call_tool(sql) if sql else AIMessage(content=self._unsupported_message())

        previous_sql = messages[-2].tool_calls[0]["args"]["query"]
        fixed_sql = self._fix_unknown_column(previous_sql, str(last.content))
        if fixed_sql:
            return self._call_tool(fixed_sql)
        return AIMessage(content="")  # nothing to add: the agent writes a plain summary of the rows

    def _call_tool(self, sql: str) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": self.tool_name, "args": {"query": sql}, "id": str(uuid4())}])

    def _fix_unknown_column(self, sql: str, tool_output: str) -> Optional[str]:
        """Replace the column named in a "no such column" error with the closest real column."""
        match = re.search(r"no such column:\s*(?:\w+\.)?(\w+)", tool_output)
        closest = difflib.get_close_matches(match.group(1), self.column_names, n=1) if match else []
        return re.sub(rf"\b{re.escape(match.group(1))}\b", closest[0], sql) if closest else None

    @staticmethod
    def _unsupported_message() -> str:
        examples = "; ".join(DEMO_QUERIES)
        return (
            "Unsupported question in demo mode. No LLM API key is configured, so only these example "
            f"questions can be answered: {examples}. Add a key to `.env` to ask anything else."
        )
