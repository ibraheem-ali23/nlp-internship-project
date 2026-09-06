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
        rows: list of tuples returned by the SQL query (first column = x-axis
              labels, second column = numeric y-axis values).
        column_names: the SQL result's column names, used for axis labels.
        chart_type: "bar" or "line".
        title: chart title.
        filename: optional output filename (auto-generated if omitted).

    Returns:
        The path to the saved PNG chart.
    """
    if not rows:
        raise ValueError("No rows to chart.")
    if len(rows[0]) < 2:
        raise ValueError("Chart tool needs at least 2 columns: a label column and a numeric column.")

    labels = [str(r[0]) for r in rows]
    values = [r[1] for r in rows]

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
    plt.xlabel(column_names[0] if column_names else "Category")
    plt.ylabel(column_names[1] if len(column_names) > 1 else "Value")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    print(f"[chart_tool] Saved chart -> {out_path}")
    return out_path


if __name__ == "__main__":
    demo_rows = [("Engineering", 299000), ("Sales", 215000), ("Marketing", 61000), ("Human Resources", 58000)]
    generate_chart(demo_rows, ["Department", "Total Salary"], title="Total Salary by Department")
