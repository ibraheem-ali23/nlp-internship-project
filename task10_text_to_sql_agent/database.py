"""
database.py — Task 10: Mock SQLite database used by the Text-to-SQL agent.

Creates a small "company" database with `employees`, `departments`, and
`sales` tables and seeds it with sample data. Also exposes a read-only
connection helper used by the agent to enforce the "Read-Only permissions"
bonus requirement at the database layer (not just via prompt instructions).
"""

import os
import sqlite3

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(CURRENT_DIR, "data", "company.db")


def create_database(db_path: str = DB_PATH, force_rebuild: bool = False) -> None:
    """Create and seed the mock database. Skips if it already exists unless force_rebuild=True."""
    if os.path.exists(db_path):
        if not force_rebuild:
            return
        os.remove(db_path)

    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE departments (
            department_id INTEGER PRIMARY KEY,
            department_name TEXT NOT NULL
        );

        CREATE TABLE employees (
            employee_id INTEGER PRIMARY KEY,
            first_name TEXT NOT NULL,
            last_name TEXT NOT NULL,
            department_id INTEGER,
            salary REAL NOT NULL,
            hire_date TEXT NOT NULL,
            FOREIGN KEY (department_id) REFERENCES departments(department_id)
        );

        CREATE TABLE sales (
            sale_id INTEGER PRIMARY KEY,
            employee_id INTEGER,
            product_name TEXT NOT NULL,
            amount REAL NOT NULL,
            sale_date TEXT NOT NULL,
            FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
        );
        """
    )

    departments = [
        (1, "Engineering"), (2, "Sales"), (3, "Marketing"), (4, "Human Resources"),
    ]
    cur.executemany("INSERT INTO departments VALUES (?, ?)", departments)

    employees = [
        (1, "Alice", "Nguyen", 1, 95000, "2019-03-14"),
        (2, "Brian", "Smith", 2, 72000, "2020-07-01"),
        (3, "Carla", "Diaz", 2, 68000, "2021-01-20"),
        (4, "Daniel", "O'Brien", 1, 105000, "2018-11-05"),
        (5, "Elena", "Petrova", 3, 61000, "2022-02-11"),
        (6, "Farid", "Haddad", 4, 58000, "2020-09-30"),
        (7, "Grace", "Kim", 1, 99000, "2017-06-18"),
        (8, "Hassan", "Ali", 2, 75000, "2019-12-02"),
    ]
    cur.executemany("INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?)", employees)

    sales = [
        (1, 2, "Enterprise License", 15000, "2024-01-15"),
        (2, 3, "Enterprise License", 12000, "2024-01-22"),
        (3, 2, "Support Contract", 5000, "2024-02-10"),
        (4, 8, "Enterprise License", 22000, "2024-02-18"),
        (5, 3, "Add-on Package", 3000, "2024-03-01"),
        (6, 8, "Support Contract", 4500, "2024-03-12"),
        (7, 2, "Enterprise License", 18000, "2024-04-02"),
    ]
    cur.executemany("INSERT INTO sales VALUES (?, ?, ?, ?, ?)", sales)

    conn.commit()
    conn.close()
    print(f"[database] Created and seeded mock database at {db_path}")


def get_read_only_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """
    BONUS: Open the database in SQLite's native read-only URI mode, so even
    if the agent (or a bug/prompt-injection) produces a write statement, the
    OS-level connection itself rejects it -- not just a regex prompt filter.
    """
    if not os.path.exists(db_path):
        create_database(db_path)
    uri = f"file:{db_path}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def get_schema_description(db_path: str = DB_PATH) -> str:
    """Return a human-readable schema description to feed to the LLM as context."""
    if not os.path.exists(db_path):
        create_database(db_path)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cur.fetchall()]

    lines = []
    for table in tables:
        cur.execute(f"PRAGMA table_info({table})")
        columns = [f"{row[1]} ({row[2]})" for row in cur.fetchall()]
        lines.append(f"Table `{table}`: " + ", ".join(columns))
    conn.close()
    return "\n".join(lines)


if __name__ == "__main__":
    create_database(force_rebuild=True)
    print(get_schema_description())
