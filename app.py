"""Streamlit interface for safely visualizing a supported PySpark subset."""

from __future__ import annotations

import hashlib
import html
import json
import time
from typing import Any

import streamlit as st

from pyspark_teacher.animation import AnimationScene, build_scene, purpose_for
from pyspark_teacher.csv_io import read_csv, rows_to_csv
from pyspark_teacher.engine import ExecutionResult, execute_pipeline
from pyspark_teacher.parser import Operation, Pipeline, PipelineError, parse_pipeline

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


def _row_cards(
    rows: tuple[dict[str, Any], ...],
    indices: tuple[int, ...],
    *,
    highlighted: tuple[int, ...] = (),
    discarded: tuple[int, ...] = (),
    duplicates: tuple[int, ...] = (),
) -> None:
    if not indices:
        st.caption("No rows in this view.")
        return
    selected_indices = indices
    if len(indices) > 30:
        active = set(highlighted) | set(discarded) | set(duplicates)
        focus = next((index for index in reversed(indices) if index in active), indices[0])
        start = min(max(focus - 14, 0), len(indices) - 30)
        selected_indices = indices[start:start + 30]
        st.caption(f"Showing 30 of {len(indices)} rows.")
    highlighted_set = set(highlighted)
    discarded_set = set(discarded)
    duplicate_set = set(duplicates)
    cards = []
    for index in selected_indices:
        row = rows[index]
        if index in discarded_set:
            status, state_class = "Discarded", "discarded"
        elif index in duplicate_set:
            status, state_class = "Duplicate", "duplicate"
        elif index in highlighted_set:
            status, state_class = "In focus", "focused"
        else:
            status, state_class = f"Row {index + 1}", ""
        fields = "".join(
            "<div class='visual-cell'><span>"
            f"{html.escape(str(column))}</span><strong>"
            f"{html.escape(_display_value(value))}</strong></div>"
            for column, value in row.items()
        )
        cards.append(
            f"<div class='visual-row {state_class}'>"
            f"<div class='visual-row-title'>{html.escape(status)}</div>{fields}</div>"
        )
    st.markdown("".join(cards), unsafe_allow_html=True)


def _render_scene(scene: AnimationScene, frame_index: int) -> None:
    frame = scene.frames[frame_index]
    st.markdown(
        """
        <style>
        .visual-row { border: 1px solid #293548; border-radius: 9px; padding: 9px 12px;
          margin: 6px 0; background: #111827; transition: all 240ms ease; }
        .visual-row.focused { border-color: #38bdf8; background: #0c2b3c;
          box-shadow: 0 0 0 1px #38bdf844; }
        .visual-row.discarded { border-color: #f87171; background: #351c25; opacity: .8; }
        .visual-row.duplicate { border-color: #fbbf24; background: #352d17; }
        .visual-row-title { color: #a5b4c8; font-size: .75rem; margin-bottom: 5px; }
        .visual-cell { display: inline-flex; flex-direction: column; min-width: 90px;
          margin: 3px 12px 3px 0; vertical-align: top; }
        .visual-cell span { color: #91a2b9; font-size: .7rem; }
        .visual-cell strong { color: #f1f5f9; font-size: .87rem; overflow-wrap: anywhere; }
        .visual-group { border-left: 3px solid #a78bfa; padding: 5px 10px;
          margin: 7px 0; background: #191b32; border-radius: 4px; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f"### {frame.phase}")
    st.write(frame.explanation)
    if frame.array_progress is not None:
        progress = frame.array_progress
        source_values = " ".join(
            "<span style='display:inline-block;border:1px solid #475569;border-radius:20px;"
            f"padding:4px 10px;margin:3px'>{html.escape(_display_value(value))}</span>"
            for value in progress.input_values
        ) or "<span>empty</span>"
        result_values = " ".join(
            "<span style='display:inline-block;border:1px solid "
            f"{'#38bdf8' if index < progress.placed_count else '#475569'};"
            "border-radius:20px;padding:4px 10px;margin:3px;"
            f"background:{'#0c2b3c' if index < progress.placed_count else '#111827'}'>"
            f"{html.escape(_display_value(value))}</span>"
            for index, value in enumerate(progress.output_values)
        ) or "<span>empty</span>"
        st.markdown(
            f"**Input · {html.escape(progress.source_label)}**<br>{source_values}"
            f"<br><br><strong>Sorted output · {html.escape(progress.output_label)}</strong>"
            f"<br>{result_values}",
            unsafe_allow_html=True,
        )
    if frame.groups:
        st.markdown(
            "".join(
                "<div class='visual-group'><strong>"
                f"{html.escape(group.label)}</strong> · "
                f"rows {', '.join(str(index + 1) for index in group.indices)}"
                "</div>"
                for group in frame.groups
            ),
            unsafe_allow_html=True,
        )
    has_right_dataframe = scene.operation == "join"
    columns = st.columns(3 if has_right_dataframe else 2)
    with columns[0]:
        st.caption("Input DataFrame")
        _row_cards(
            scene.input_dataframe,
            frame.input_indices,
            highlighted=frame.highlighted_input,
            discarded=frame.discarded_input,
            duplicates=frame.duplicate_input,
        )
    with columns[1]:
        st.caption("Output DataFrame")
        _row_cards(
            scene.output_dataframe,
            frame.output_indices,
            highlighted=frame.highlighted_output,
        )
    if has_right_dataframe:
        with columns[2]:
            st.caption("Right DataFrame")
            _row_cards(
                scene.right_dataframe,
                frame.right_indices or tuple(range(len(scene.right_dataframe))),
                highlighted=frame.right_indices,
            )


def _dataframe_change_summary(scene: AnimationScene) -> str:
    input_columns = tuple(scene.input_dataframe[0]) if scene.input_dataframe else ()
    output_columns = tuple(scene.output_dataframe[0]) if scene.output_dataframe else ()
    additions = tuple(column for column in output_columns if column not in input_columns)
    removals = tuple(column for column in input_columns if column not in output_columns)
    summary = (
        f"Rows: {len(scene.input_dataframe)} → {len(scene.output_dataframe)}. "
        f"Columns before: {', '.join(input_columns) or 'none'}; "
        f"after: {', '.join(output_columns) or 'none'}."
    )
    if additions:
        summary += f" Added: {', '.join(additions)}."
    if removals:
        summary += f" Removed: {', '.join(removals)}."
    if scene.operation == "filter":
        summary += (
            f" {len(scene.input_dataframe) - len(scene.output_dataframe)} input row(s) "
            "were discarded."
        )
    elif scene.operation == "groupBy":
        summary += " Rows remain intact; only their group membership is established."
    elif scene.operation == "withColumn":
        parameters = scene.parameters
        column = parameters[0] if isinstance(parameters, (tuple, list)) else "the requested"
        summary += f" Column '{column}' is added or replaced on each row."
    return summary


def _render_walkthrough(result: ExecutionResult, pipeline: Pipeline) -> None:
    if not result.steps:
        st.info("The parsed pipeline has no transformations.")
        return
    signature = hashlib.sha256(
        json.dumps(result.history, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    scenes = []
    for index, step in enumerate(result.steps):
        parameters = step.parameters
        operation = pipeline.operations[index]
        if operation.name == "agg" and index > 0 and pipeline.operations[index - 1].name == "groupBy":
            parameters = {
                "aggregates": operation.arguments,
                "group_columns": pipeline.operations[index - 1].arguments,
            }
        scenes.append(build_scene(
            step.before,
            step.operation,
            parameters,
            step.after,
            step.explanation,
        ))

    _render_player(scenes, pipeline.operations, signature)


@st.fragment(run_every=0.2)
def _render_player(
    scenes: list[AnimationScene],
    operations: tuple[Operation, ...],
    signature: str,
) -> None:
    state = st.session_state.get("visual_player")
    if not isinstance(state, dict) or state.get("signature") != signature:
        state = {
            "signature": signature,
            "scene": 0,
            "frame": 0,
            "playing": False,
            "last_advance": time.monotonic(),
        }
    state["scene"] = min(max(state["scene"], 0), len(scenes) - 1)
    scene_index = state["scene"]
    scene = scenes[scene_index]
    state["frame"] = min(max(state["frame"], 0), len(scene.frames) - 1)

    controls = st.columns([1, 1, 1, 1, 1, 1.3])
    if controls[0].button("← Previous", disabled=scene_index == 0, use_container_width=True):
        state["scene"] -= 1
        state["frame"] = 0
        state["playing"] = False
    if controls[1].button(
        "⏸ Pause" if state["playing"] else "▶ Play",
        use_container_width=True,
    ):
        state["playing"] = not state["playing"]
        state["last_advance"] = time.monotonic()
    if controls[2].button("Next →", disabled=scene_index == len(scenes) - 1, use_container_width=True):
        state["scene"] += 1
        state["frame"] = 0
        state["playing"] = False
    if controls[3].button("↺ Replay", use_container_width=True):
        state.update(scene=0, frame=0, playing=True, last_advance=time.monotonic())
    speed = controls[4].selectbox(
        "Speed",
        options=(0.5, 1.0, 1.5, 2.0),
        index=1,
        format_func=lambda value: f"{value:g}×",
        label_visibility="collapsed",
        key=f"visual_speed_{signature}",
    )
    controls[5].caption(f"Step {state['scene'] + 1} / {len(scenes)}")

    if state["playing"] and time.monotonic() - state["last_advance"] >= 0.8 / speed:
        if state["frame"] + 1 < len(scene.frames):
            state["frame"] += 1
        elif state["scene"] + 1 < len(scenes):
            state["scene"] += 1
            state["frame"] = 0
        else:
            state["playing"] = False
        state["last_advance"] = time.monotonic()

    scene_index = state["scene"]
    scene = scenes[scene_index]
    frame_index = state["frame"]
    source_code = operations[scene_index].source_code
    code_column, explanation_column = st.columns([1, 1.4])
    with code_column:
        st.caption("Transformation code")
        st.code(source_code or scene.operation, language="python")
    with explanation_column:
        st.caption("Why it is used")
        st.write(purpose_for(scene.operation))
        st.caption("What changes in the DataFrame")
        st.write(_dataframe_change_summary(scene))

    overall_progress = (
        scene_index + (frame_index + 1) / len(scene.frames)
    ) / len(scenes)
    st.progress(
        overall_progress,
        text=(
            f"Transformation {scene_index + 1} of {len(scenes)} · "
            f"Scene frame {frame_index + 1} of {len(scene.frames)}"
        ),
    )
    _render_scene(scene, frame_index)
    st.session_state.visual_player = state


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
        _render_walkthrough(result, pipeline)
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
