"""
database.py — Task 10: Mock e-commerce SQLite database used by the Text-to-SQL agent.

Schema:
    customers   1 --- n  orders
    orders      1 --- n  order_items
    products    1 --- n  order_items

The data is generated from a fixed random seed, so every machine gets the same
rows and the benchmark questions always have the same answers. The module also
exposes the read-only connection used by the agent to enforce the "Read-Only
permissions" requirement at the database layer (not just via the prompt).
"""

import os
import random
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(CURRENT_DIR, "data", "ecommerce.db")

SEED = 42
N_ORDERS = 120
FIRST_ORDER_DATE = date(2024, 1, 1)
LAST_ORDER_DATE = date(2025, 12, 31)
ORDER_STATUSES = ("completed", "shipped", "cancelled", "returned")
ORDER_STATUS_WEIGHTS = (75, 10, 10, 5)

SCHEMA = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    first_name TEXT NOT NULL,
    last_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    city TEXT NOT NULL,
    country TEXT NOT NULL,
    signup_date TEXT NOT NULL  -- YYYY-MM-DD
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price REAL NOT NULL CHECK (unit_price > 0)  -- current list price
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date TEXT NOT NULL,  -- YYYY-MM-DD
    status TEXT NOT NULL CHECK (status IN ('completed', 'shipped', 'cancelled', 'returned'))
);

CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price REAL NOT NULL CHECK (unit_price > 0),  -- price paid at order time
    UNIQUE (order_id, product_id)
);
"""

# Definitions a reader of the schema cannot guess; given to the LLM next to the schema.
BUSINESS_RULES = (
    "Revenue and spending are SUM(order_items.quantity * order_items.unit_price) over orders whose status is "
    "'completed' or 'shipped'. Cancelled and returned orders do not count as revenue. "
    "Units sold follow the same rule."
)

CUSTOMERS = [
    ("Alice", "Nguyen", "Toronto", "Canada"),
    ("Brian", "Smith", "Chicago", "United States"),
    ("Carla", "Diaz", "Madrid", "Spain"),
    ("Daniel", "O'Brien", "Dublin", "Ireland"),
    ("Elena", "Petrova", "Berlin", "Germany"),
    ("Farid", "Haddad", "Amman", "Jordan"),
    ("Grace", "Kim", "Seoul", "South Korea"),
    ("Hassan", "Ali", "Cairo", "Egypt"),
    ("Ines", "Moreau", "Paris", "France"),
    ("Jonas", "Weber", "Munich", "Germany"),
    ("Karim", "Mansour", "Alexandria", "Egypt"),
    ("Laura", "Rossi", "Milan", "Italy"),
    ("Mona", "Said", "Cairo", "Egypt"),
    ("Noah", "Johnson", "New York", "United States"),
    ("Olivia", "Brown", "London", "United Kingdom"),
]

PRODUCTS = [
    ("Wireless Mouse", "Electronics", 25.0),
    ("Mechanical Keyboard", "Electronics", 89.0),
    ("27-inch Monitor", "Electronics", 249.0),
    ("Noise-Cancelling Headphones", "Electronics", 199.0),
    ("Espresso Machine", "Home & Kitchen", 320.0),
    ("Chef Knife", "Home & Kitchen", 45.0),
    ("Cast Iron Pan", "Home & Kitchen", 38.0),
    ("Yoga Mat", "Sports", 30.0),
    ("Adjustable Dumbbells", "Sports", 180.0),
    ("Running Shoes", "Sports", 110.0),
    ("Data Science Handbook", "Books", 42.0),
    ("Mystery Novel", "Books", 15.0),
]


def _generate_orders(rng: random.Random) -> tuple:
    """Random but reproducible orders. No order predates the customer's sign-up date."""
    signup_dates = [FIRST_ORDER_DATE + timedelta(days=rng.randint(0, 330)) for _ in CUSTOMERS]
    orders, items = [], []
    for order_id in range(1, N_ORDERS + 1):
        customer_id = rng.randint(1, len(CUSTOMERS))
        signup = signup_dates[customer_id - 1]
        order_date = signup + timedelta(days=rng.randint(0, (LAST_ORDER_DATE - signup).days))
        status = rng.choices(ORDER_STATUSES, weights=ORDER_STATUS_WEIGHTS)[0]
        orders.append((order_id, customer_id, order_date.isoformat(), status))
        for product_id in sorted(rng.sample(range(1, len(PRODUCTS) + 1), rng.randint(1, 4))):
            list_price = PRODUCTS[product_id - 1][2]
            price_paid = round(list_price * rng.choice((1.0, 1.0, 1.0, 0.9, 0.8)), 2)
            items.append((len(items) + 1, order_id, product_id, rng.randint(1, 3), price_paid))
    return signup_dates, orders, items


def create_database(db_path: str = DB_PATH, force_rebuild: bool = False) -> None:
    """Create and seed the mock database. Skips if it already exists unless force_rebuild=True."""
    if os.path.exists(db_path):
        if not force_rebuild:
            return
        os.remove(db_path)

    signup_dates, orders, items = _generate_orders(random.Random(SEED))
    customers = [
        (i, first, last, f"{first}.{last}@example.com".lower().replace("'", ""), city, country, signup.isoformat())
        for i, ((first, last, city, country), signup) in enumerate(zip(CUSTOMERS, signup_dates), start=1)
    ]
    products = [(i, *product) for i, product in enumerate(PRODUCTS, start=1)]

    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)", customers)
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", products)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
        conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)
    print(f"[database] Created and seeded mock e-commerce database at {db_path}")


def get_read_only_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """
    BONUS: Open the database in SQLite's native read-only URI mode, so even
    if the agent (or a bug/prompt-injection) produces a write statement, the
    connection itself rejects it -- not just a keyword filter.
    """
    if not os.path.exists(db_path):
        create_database(db_path)
    return sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)


def get_schema_description(db_path: str = DB_PATH) -> str:
    """Return the live CREATE TABLE statements (columns, keys, allowed values) as LLM context."""
    with closing(get_read_only_connection(db_path)) as conn:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
    return "\n\n".join(row[0] for row in rows)


if __name__ == "__main__":
    create_database(force_rebuild=True)
    print(get_schema_description())
