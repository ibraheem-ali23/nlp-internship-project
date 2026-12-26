"""
chart_tool.py — BONUS: Chart generation tool for the Text-to-SQL agent.

Given tabular query results, generates a bar or line chart instead of
returning plain text, and saves it as a PNG the agent can point the user to.
"""

import os
import re
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def _pick_columns(rows: List[Tuple]) -> Tuple[int, List[int]]:
    """Return the index of the column to plot and the indexes of the label columns."""
    numeric = [i for i in range(len(rows[0])) if all(isinstance(r[i], (int, float)) for r in rows)]
    if not numeric or len(rows[0]) < 2:
        raise ValueError("Chart tool needs a numeric column and at least one label column.")
    value_index = numeric[-1]
    text_columns = [i for i in range(len(rows[0])) if i not in numeric]
    return value_index, text_columns or [i for i in numeric if i != value_index]


def generate_chart(
    rows: List[Tuple],
    column_names: List[str],
    chart_type: str = "bar",
    title: str = "Query Result Chart",
    output_dir: str = OUTPUT_DIR,
    filename: Optional[str] = None,
) -> str:
    """
    Args:
        rows: list of tuples returned by the SQL query. The last numeric column is
              plotted; the remaining text columns are joined into the x-axis labels,
              so ("Alice", "Nguyen", 1200.0) becomes "Alice Nguyen" -> 1200.0.
        column_names: the SQL result's column names, used for axis labels.
        chart_type: "bar" or "line".
        title: chart title.
        filename: optional output filename (auto-generated if omitted).

    Returns:
        The path to the saved PNG chart.
    """
    if not rows:
        raise ValueError("No rows to chart.")
    value_index, label_indexes = _pick_columns(rows)
    labels = [" ".join(str(r[i]) for i in label_indexes) for r in rows]
    values = [r[value_index] for r in rows]

    os.makedirs(output_dir, exist_ok=True)
    if not filename:
        safe_title = re.sub(r"[^a-z0-9_]+", "", title.lower().replace(" ", "_"))
        filename = f"{safe_title[:50] or 'chart'}.png"
    out_path = os.path.join(output_dir, filename)

    plt.figure(figsize=(9, 5))
    if chart_type == "line":
        plt.plot(labels, values, marker="o", color="steelblue")
    else:
        plt.bar(labels, values, color="steelblue")

    plt.title(title)
    plt.xlabel(" / ".join(column_names[i] for i in label_indexes))
    plt.ylabel(column_names[value_index])
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    print(f"[chart_tool] Saved chart -> {out_path}")
    return out_path


if __name__ == "__main__":
    demo_rows = [("Electronics", 29900), ("Home & Kitchen", 21500), ("Sports", 6100), ("Books", 5800)]
    generate_chart(demo_rows, ["Category", "Revenue"], title="Revenue by Category")
