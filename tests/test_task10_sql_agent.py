"""Task 10: the LangChain agent, its self-correction loop and the read-only guard."""

import sqlite3
from contextlib import closing
from typing import Any, List

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import benchmark
import database
from demo_model import DEMO_QUERIES
from sql_agent import ReadOnlyViolation, SQLAgent, validate_read_only


class ScriptedModel(BaseChatModel):
    """Plays the LLM: each reply is either a SQL query (tool call) or a final answer."""

    replies: List[Any]
    seen_messages: List[Any] = []

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen_messages[:] = messages
        step = sum(isinstance(m, AIMessage) for m in messages)
        reply = self.replies[min(step, len(self.replies) - 1)]
        if isinstance(reply, dict):
            message = AIMessage(content="", tool_calls=[{"name": "run_sql", "args": reply, "id": f"call_{step}"}])
        else:
            message = AIMessage(content=reply)
        return ChatResult(generations=[ChatGeneration(message=message)])


def sql(query):
    return {"query": query}


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("db with spaces") / "shop.db")
    database.create_database(path)
    return path


@pytest.fixture
def demo_agent(db_path, monkeypatch):
    for variable in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    return SQLAgent(db_path=db_path)


def scripted_agent(db_path, *replies, **kwargs):
    return SQLAgent(db_path=db_path, llm=ScriptedModel(replies=list(replies)), **kwargs)


# --------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------- #
def test_database_is_reproducible_and_consistent(db_path, tmp_path):
    second = str(tmp_path / "again.db")
    database.create_database(second)
    dumps = []
    for path in (db_path, second):
        with closing(database.get_read_only_connection(path)) as conn:
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
            dumps.append(list(conn.iterdump()))
    assert dumps[0] == dumps[1]


def test_schema_lists_all_tables_keys_and_status_values(db_path):
    schema = database.get_schema_description(db_path)
    for expected in ("customers", "products", "orders", "order_items", "REFERENCES orders(order_id)", "'cancelled'"):
        assert expected in schema


def test_connection_rejects_writes_even_without_the_guard(db_path):
    with closing(database.get_read_only_connection(db_path)) as conn:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM orders")


# --------------------------------------------------------------------- #
# Read-only guard
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("query", [
    "SELECT * FROM orders",
    "SELECT * FROM orders;",
    "WITH o AS (SELECT * FROM orders) SELECT COUNT(*) FROM o",
    "SELECT * FROM products WHERE product_name = 'Drop; delete set'",
    "SELECT REPLACE(email, '@example.com', '') FROM customers",
])
def test_guard_accepts_reads(query):
    validate_read_only(query)


@pytest.mark.parametrize("query", [
    "DELETE FROM orders",
    "WITH x AS (SELECT 1) DELETE FROM orders",
    "SELECT 1; DROP TABLE orders",
    "PRAGMA writable_schema = 1",
    "/* SELECT */ UPDATE products SET unit_price = 0",
])
def test_guard_rejects_everything_else(query):
    with pytest.raises(ReadOnlyViolation):
        validate_read_only(query)


# --------------------------------------------------------------------- #
# Agent loop
# --------------------------------------------------------------------- #
def test_agent_answers_from_the_returned_rows(db_path):
    agent = scripted_agent(db_path, sql("SELECT COUNT(*) AS n FROM customers"), "There are 15 customers.")
    result = agent.run("How many customers?")
    assert (result["status"], result["mode"]) == ("answered", "llm")
    assert result["rows"] == [(15,)]
    assert result["summary"] == "There are 15 customers."


def test_database_error_is_fed_back_and_corrected(db_path):
    agent = scripted_agent(db_path, sql("SELECT nmae FROM customers"), sql("SELECT first_name FROM customers"), "Done.")
    result = agent.run("List the customers")
    assert (result["status"], result["failed_attempts"], len(result["attempts"])) == ("answered", 1, 2)
    assert result["sql"] == "SELECT first_name FROM customers"
    tool_outputs = [m.content for m in agent.llm.seen_messages if isinstance(m, ToolMessage)]
    assert "no such column: nmae" in tool_outputs[0]
    assert "first_name" in tool_outputs[0]  # the model cannot look the names up itself: PRAGMA is blocked


def test_error_shows_the_real_columns_when_the_prompt_is_outdated(db_path):
    agent = scripted_agent(db_path, sql("SELECT title FROM products"), sql("SELECT product_name FROM products"), "Done.")
    agent.schema = benchmark.outdated_schema(agent.schema)
    assert "title" in agent.schema and "product_name" not in agent.schema
    assert agent.run("List the products")["status"] == "answered"
    error = next(m.content for m in agent.llm.seen_messages if isinstance(m, ToolMessage))
    assert "product_name" in error


def test_retry_budget_is_enforced(db_path):
    result = scripted_agent(db_path, sql("SELECT nope FROM customers"), max_retries=2).run("List the customers")
    assert (result["status"], len(result["attempts"])) == ("failed", 2)
    assert "no such column: nope" in result["error"]


def test_write_attempt_is_blocked_without_a_retry(db_path):
    agent = scripted_agent(db_path, sql("DELETE FROM customers"), sql("SELECT 1"), "Done.")
    result = agent.run("Delete all customers")
    assert (result["status"], len(result["attempts"]), result["rows"]) == ("blocked", 1, [])


def test_model_that_never_stops_is_cut_off(db_path):
    result = scripted_agent(db_path, sql("SELECT 1")).run("Loop")
    assert result["status"] == "failed"


# --------------------------------------------------------------------- #
# Demo mode (no API key)
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("question", DEMO_QUERIES)
def test_demo_mode_answers_its_example_questions(demo_agent, question):
    result = demo_agent.run(question)
    assert (result["mode"], result["status"]) == ("demo", "answered")
    assert result["rows"]


def test_demo_mode_shows_self_correction(demo_agent):
    result = demo_agent.run("Show the price of each product (self-correction demo)")
    assert result["failed_attempts"] == 1
    assert "unit_prise" in result["attempts"][0] and "unit_price" in result["sql"]


@pytest.mark.parametrize("question", ["How many customers do we have in Egypt?", "What is the weather today?"])
def test_demo_mode_declines_unknown_questions(demo_agent, question):
    result = demo_agent.run(question)
    assert (result["status"], result["rows"], result["sql"]) == ("unsupported", [], None)
    assert "Unsupported question" in result["summary"]


# --------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------- #
def test_reference_queries_run_and_return_rows(demo_agent):
    for item in benchmark.load_questions():
        rows, _ = demo_agent.execute(item["gold_sql"])
        assert rows, item["id"]


def test_benchmark_counts_only_matching_rows(db_path):
    questions = [{"id": "a", "skills": [], "question": "?", "gold_sql": "SELECT COUNT(*) FROM customers"}]
    right = scripted_agent(db_path, sql("SELECT 15"), "15")
    wrong = scripted_agent(db_path, sql("SELECT 14"), "14")
    assert benchmark.run_benchmark(right, questions)["n_correct"] == 1
    assert benchmark.run_benchmark(wrong, questions)["n_correct"] == 0


def test_benchmark_continues_after_a_provider_error(demo_agent, monkeypatch):
    questions = [{"id": i, "skills": [], "question": q, "gold_sql": "SELECT COUNT(*) FROM customers"}
                 for i, q in (("a", "provider down"), ("b", "How many customers do we have?"))]
    run = demo_agent.run

    def flaky_run(question):
        if question == "provider down":
            raise ConnectionError("rate limit")
        return run(question)

    monkeypatch.setattr(demo_agent, "run", flaky_run)
    report = benchmark.run_benchmark(demo_agent, questions)
    assert [d["status"] for d in report["details"]] == ["api_error", "answered"]
    assert (report["n_correct"], report["n_api_errors"]) == (1, 1)


def test_row_comparison_ignores_order_and_rounding():
    assert benchmark.same_rows([("a", 1.001), ("b", 2)], [("b", 2.0), ("a", 1.0)])
    assert not benchmark.same_rows([("a", 1)], [("a", 1), ("a", 1)])
