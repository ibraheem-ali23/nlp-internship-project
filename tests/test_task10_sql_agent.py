"""Task 10: the e-commerce database is reproducible and read-only."""

import sqlite3
from contextlib import closing

import pytest

import database


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("db with spaces") / "shop.db")
    database.create_database(path)
    return path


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
