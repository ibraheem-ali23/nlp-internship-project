"""Task 10: the chart plots the numeric column, whatever its position."""

import pytest

import chart_tool


def test_chart_plots_the_numeric_column(tmp_path):
    assert chart_tool._pick_columns([("Alice", "Nguyen", 10.0)]) == (2, [0, 1])
    path = chart_tool.generate_chart([("Alice", "Nguyen", 10.0)], ["first_name", "last_name", "total"],
                                     output_dir=str(tmp_path))
    assert path.endswith(".png")
    with pytest.raises(ValueError):
        chart_tool.generate_chart([("Alice", "Nguyen")], ["first_name", "last_name"], output_dir=str(tmp_path))
