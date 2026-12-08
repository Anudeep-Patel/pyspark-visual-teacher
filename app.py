"""Streamlit interface for safely visualizing a supported PySpark subset."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from pyspark_teacher.csv_io import read_csv, rows_to_csv
from pyspark_teacher.engine import ExecutionResult, execute_pipeline
from pyspark_teacher.parser import PipelineError, parse_pipeline

SAMPLE_ROWS = [
    {"category": "fruit", "item": "pear", "score": 4},
    {"category": "fruit", "item": "apple", "score": 7},
    {"category": "fruit", "item": "pear", "score": 6},
    {"category": "grain", "item": "oat", "score": 5},
    {"category": "grain", "item": "rice", "score": 3},
]
DEFAULT_CODE = '''from pyspark.sql import functions as F

result = (
    df.filter(F.col("score") >= 4)
      .groupBy("category")
      .agg(
          F.collect_set("item").alias("items"),
          F.max(F.struct("score", "item")).alias("top_item"),
      )
      .select(
          "category",
          F.array_sort("items").alias("items"),
          "top_item",
      )
)'''


def _display_value(value: Any) -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value)


def _show_rows(rows: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> None:
    if rows:
        st.dataframe(
            [{key: _display_value(value) for key, value in row.items()} for row in rows],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No rows at this step.")


def _same_rows(
    actual: tuple[dict[str, Any], ...],
    expected: list[dict[str, Any]],
    *,
    ordered: bool = False,
) -> bool:
    def normalized(row: dict[str, Any]) -> str:
        return json.dumps(row, sort_keys=True, default=str)
    actual_rows = list(map(normalized, actual))
    expected_rows = list(map(normalized, expected))
    if ordered:
        return actual_rows == expected_rows
    return sorted(actual_rows) == sorted(expected_rows)


def _render_walkthrough(result: ExecutionResult) -> None:
    if not result.steps:
        st.info("The parsed pipeline has no transformations.")
        return
    st.markdown(
        """
        <style>
        @keyframes arrive { from { opacity: 0; transform: translateY(10px); }
                            to { opacity: 1; transform: translateY(0); } }
        div[data-testid="stVerticalBlock"] div[data-testid="stExpander"] {
            animation: arrive 420ms ease-out both;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    if "step_index" not in st.session_state:
        st.session_state.step_index = 0
    st.session_state.step_index = min(st.session_state.step_index, len(result.steps) - 1)

    controls = st.columns([1, 2, 1])
    if controls[0].button("← Previous", disabled=st.session_state.step_index == 0):
        st.session_state.step_index -= 1
    controls[1].progress(
        (st.session_state.step_index + 1) / len(result.steps),
        text=f"Transformation {st.session_state.step_index + 1} of {len(result.steps)}",
    )
    if controls[2].button("Next →", disabled=st.session_state.step_index == len(result.steps) - 1):
        st.session_state.step_index += 1

    for index, step in enumerate(result.steps):
        with st.expander(
            f"{'▶ ' if index == st.session_state.step_index else ''}{index + 1}. {step.operation}",
            expanded=index == st.session_state.step_index,
        ):
            st.write(step.explanation)
            before, after = st.columns(2)
            with before:
                st.caption(f"Before · {len(step.before)} rows")
                _show_rows(step.before)
            with after:
                st.caption(f"After · {len(step.after)} rows")
                _show_rows(step.after)


def main() -> None:
    st.set_page_config(page_title="PySpark Visual Teacher", page_icon="🧑‍🏫", layout="wide")
    st.title("PySpark Visual Teacher")
    st.write("Explore each supported transformation one step at a time.")
    st.warning(
        "Your code is parsed, then only recognized operations are interpreted by the local "
        "teaching engine. Submitted Python is never executed."
    )

    with st.sidebar:
        st.header("Your example")
        code = st.text_area("PySpark code", value=DEFAULT_CODE, height=330)
        input_file = st.file_uploader("Sample input CSV (optional)", type="csv", key="input_csv")
        join_file = st.file_uploader(
            "Second DataFrame CSV (for join, optional)", type="csv", key="join_csv"
        )
        expected_file = st.file_uploader(
            "Expected output CSV (optional)", type="csv", key="expected_csv"
        )

    try:
        pipeline = parse_pipeline(code)
        input_rows = read_csv(input_file.getvalue().decode("utf-8-sig")) if input_file else SAMPLE_ROWS
        dataframes = {}
        if join_file is not None:
            join_rows = read_csv(join_file.getvalue().decode("utf-8-sig"))
            join_sources = {
                operation.arguments["right"]
                for operation in pipeline.operations
                if operation.name == "join"
            }
            dataframes.update({name: join_rows for name in join_sources})
        result = execute_pipeline(pipeline, input_rows, dataframes)
        st.caption(
            f"Parsed dataframe variable `{pipeline.source_name}` · "
            f"{len(input_rows)} input rows · {len(result.rows)} output rows"
        )
        st.subheader("Transformation walkthrough")
        _render_walkthrough(result)
        st.subheader("Final output")
        _show_rows(result.rows)
        if result.rows:
            st.download_button(
                "Download output CSV",
                data=rows_to_csv(list(result.rows)),
                file_name="pyspark-visual-teacher-output.csv",
                mime="text/csv",
            )

        if result.actions:
            st.subheader("DataFrame action results")
            for action in result.actions:
                st.write(f"`{action['action']}()`")
                if isinstance(action["result"], tuple):
                    _show_rows(action["result"])
                else:
                    st.code(str(action["result"]))

        if result.history:
            history = json.dumps(result.history, indent=2, ensure_ascii=False, default=str)
            st.download_button(
                "Download structured transformation history",
                data=history,
                file_name="transformation-history.json",
                mime="application/json",
            )

        if expected_file is not None:
            expected_rows = read_csv(
                expected_file.getvalue().decode("utf-8-sig"), allow_empty=True
            )
            if _same_rows(result.rows, expected_rows, ordered=result.order_sensitive):
                st.success("The generated rows match the expected output CSV.")
            else:
                st.error("The generated rows do not match the expected output CSV.")
                with st.expander("Expected output"):
                    _show_rows(expected_rows)
    except (PipelineError, ValueError, UnicodeDecodeError) as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
