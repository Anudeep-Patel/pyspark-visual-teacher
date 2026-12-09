"""Reusable Streamlit renderer for animation scenes."""

from __future__ import annotations

import html
import json
from typing import Any, Sequence

import streamlit as st

from .animation import AnimationScene, StructProgress


def _display_value(value: Any) -> str:
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return "null" if value is None else str(value)


def _row_cards(
    rows: tuple[dict[str, Any], ...],
    indices: tuple[int, ...],
    *,
    active: tuple[int, ...] = (),
    matched: tuple[int, ...] = (),
    discarded: tuple[int, ...] = (),
    duplicates: tuple[int, ...] = (),
    generated: tuple[int, ...] = (),
) -> None:
    if not indices:
        st.caption("No rows in this view.")
        return
    selected_indices = indices
    if len(indices) > 30:
        focus_indices = set(active) | set(matched) | set(discarded) | set(duplicates)
        focus = next(
            (index for index in reversed(indices) if index in focus_indices),
            indices[0],
        )
        start = min(max(focus - 14, 0), len(indices) - 30)
        selected_indices = indices[start:start + 30]
        st.caption(f"Showing 30 of {len(indices)} rows.")

    active_set = set(active)
    matched_set = set(matched)
    discarded_set = set(discarded)
    duplicate_set = set(duplicates)
    generated_set = set(generated)
    cards = []
    for index in selected_indices:
        if index in discarded_set:
            status, state_class = "Discarded", "discarded"
        elif index in duplicate_set:
            status, state_class = "Duplicate", "duplicate"
        elif index in generated_set:
            status, state_class = "Generated output", "generated"
        elif index in matched_set:
            status, state_class = "Matched", "matched"
        elif index in active_set:
            status, state_class = "Active", "active"
        else:
            status, state_class = f"Row {index + 1}", "normal"
        fields = "".join(
            "<div class='visual-cell'><span>"
            f"{html.escape(str(column))}</span><strong>"
            f"{html.escape(_display_value(value))}</strong></div>"
            for column, value in rows[index].items()
        )
        cards.append(
            f"<div class='visual-row {state_class}'>"
            f"<div class='visual-row-title'>{html.escape(status)}</div>{fields}</div>"
        )
    st.markdown("".join(cards), unsafe_allow_html=True)


def _struct_progress_html(progress: StructProgress) -> str:
    best = (
        "No previous value; this candidate initializes the maximum."
        if progress.best_values is None
        else _display_value(dict(zip(progress.columns, progress.best_values)))
    )
    candidate = _display_value(dict(zip(progress.columns, progress.candidate_values)))
    selected = _display_value(dict(zip(progress.columns, progress.selected_values)))
    if progress.comparison is None:
        comparison = "first candidate"
    elif progress.comparison > 0:
        comparison = "candidate is greater"
    elif progress.comparison < 0:
        comparison = "current maximum is greater"
    else:
        comparison = "values are equal"
    field_comparisons = "".join(
        "<div class='visual-struct-field'><strong>"
        f"{html.escape(field.column)}</strong>: current "
        f"{html.escape(_display_value(field.current_value))} vs candidate "
        f"{html.escape(_display_value(field.candidate_value))} · "
        f"{'candidate is greater' if field.comparison > 0 else 'current is greater' if field.comparison < 0 else 'equal'}"
        "</div>"
        for field in progress.field_comparisons
    ) or "<div class='visual-struct-field'>First struct establishes the current maximum.</div>"
    return (
        "<div class='visual-group'><strong>Lexicographic struct comparison</strong>"
        f"<div>Current maximum: {html.escape(best)}</div>"
        f"<div>Candidate: {html.escape(candidate)} · {html.escape(comparison)}</div>"
        f"{field_comparisons}"
        f"<div><strong>Selected maximum:</strong> {html.escape(selected)}</div>"
        "<small>Fields are compared left to right; null is lower than a non-null value.</small>"
        "</div>"
    )


def _operation_code_html(operations: Sequence[str], active_index: int) -> str:
    lines = "".join(
        "<div class='visual-code-line"
        f"{' active' if index == active_index else ''}'>"
        f"<span class='visual-code-number'>{index + 1:02}</span>"
        f"<code>{html.escape(source)}</code></div>"
        for index, source in enumerate(operations)
    )
    return (
        "<style>"
        ".visual-code { background:#0b1220; border:1px solid #293548; border-radius:8px;"
        "padding:8px; overflow-x:auto; }"
        ".visual-code-line { display:flex; gap:12px; padding:5px 8px; color:#cbd5e1;"
        "white-space:pre; border-left:3px solid transparent; }"
        ".visual-code-line.active { background:#143047; border-left-color:#38bdf8;"
        "color:#f8fafc; }"
        ".visual-code-number { color:#64748b; user-select:none; }"
        ".visual-code-line.active .visual-code-number { color:#7dd3fc; }"
        ".visual-code-line code { color:inherit; }"
        ".visual-struct-field { padding-left:10px; font-size:.9rem; }"
        "</style>"
        f"<div class='visual-code'>{lines}</div>"
    )


def render_operation_code(operations: Sequence[str], active_index: int) -> None:
    """Render operation source with the currently animated operation highlighted."""
    st.html(_operation_code_html(operations, active_index))


def render_scene(scene: AnimationScene, frame_index: int) -> None:
    """Render one frame with the source and result records from its scene."""
    frame = scene.frames[frame_index]
    st.markdown(
        """
        <style>
        .visual-row { border: 1px solid #293548; border-radius: 9px; padding: 9px 12px;
          margin: 6px 0; background: #111827; transition: background-color 240ms ease,
          border-color 240ms ease, transform 240ms ease; }
        .visual-row.normal { border-color: #293548; background: #111827; }
        .visual-row.active { border-color: #38bdf8; background: #0c2b3c;
          box-shadow: 0 0 0 1px #38bdf844; transform: translateX(2px); }
        .visual-row.matched { border-color: #34d399; background: #10332d;
          box-shadow: 0 0 0 1px #34d39944; }
        .visual-row.discarded { border-color: #f87171; background: #351c25; opacity: .8; }
        .visual-row.duplicate { border-color: #fbbf24; background: #352d17; }
        .visual-row.generated { border-color: #a78bfa; background: #241d3c;
          box-shadow: 0 0 0 1px #a78bfa44; }
        .visual-row-title { color: #a5b4c8; font-size: .75rem; margin-bottom: 5px; }
        .visual-cell { display: inline-flex; flex-direction: column; min-width: 90px;
          margin: 3px 12px 3px 0; vertical-align: top; }
        .visual-cell span { color: #91a2b9; font-size: .7rem; }
        .visual-cell strong { color: #f1f5f9; font-size: .87rem; overflow-wrap: anywhere; }
        .visual-group { border-left: 3px solid #a78bfa; padding: 7px 10px;
          margin: 7px 0; background: #191b32; border-radius: 4px; }
        .visual-group small { display: block; color: #a5b4c8; margin-top: 5px; }
        .visual-group-row { color: #dbeafe; font-size: .8rem; padding: 2px 0; }
        .visual-value { display: inline-block; border: 1px solid #475569;
          border-radius: 20px; padding: 4px 10px; margin: 3px; transition: all 240ms ease; }
        .visual-value.placed { border-color: #38bdf8; background: #0c2b3c; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f"### {frame.phase}")
    st.write(frame.explanation)
    if frame.array_progress is not None:
        progress = frame.array_progress
        source_values = " ".join(
            f"<span class='visual-value'>{html.escape(_display_value(value))}</span>"
            for value in progress.input_values
        ) or "<span>empty</span>"
        result_values = " ".join(
            "<span class='visual-value"
            f"{' placed' if index < progress.placed_count else ''}'>"
            f"{html.escape(_display_value(value))}</span>"
            for index, value in enumerate(progress.output_values)
        ) or "<span>empty</span>"
        result_label = "Sorted output" if progress.mode == "sort" else "Collected so far"
        st.markdown(
            f"<strong>Input · {html.escape(progress.source_label)}</strong><br>{source_values}"
            f"<br><br><strong>{result_label} · {html.escape(progress.output_label)}</strong>"
            f"<br>{result_values}",
            unsafe_allow_html=True,
        )
    if frame.struct_progress is not None:
        st.html(_struct_progress_html(frame.struct_progress))
    if frame.groups:
        group_cards = []
        for group in frame.groups:
            group_rows = "".join(
                "<div class='visual-group-row'>"
                f"Row {index + 1}: {html.escape(_display_value(scene.input_dataframe[index]))}"
                "</div>"
                for index in group.indices
            )
            group_cards.append(
                "<div class='visual-group'><strong>"
                f"{html.escape(group.label)}</strong> · {len(group.indices)} row(s)"
                f"{group_rows}</div>"
            )
        st.markdown("".join(group_cards), unsafe_allow_html=True)

    matched_input = frame.highlighted_input if frame.phase in {"Matches", "Key match"} else ()
    matched_output = frame.highlighted_output if frame.phase in {"Matches", "Key match"} else ()
    columns = st.columns(3 if scene.operation == "join" else 2)
    with columns[0]:
        st.caption("Input DataFrame")
        _row_cards(
            scene.input_dataframe,
            frame.input_indices,
            active=frame.highlighted_input,
            matched=matched_input,
            discarded=frame.discarded_input,
            duplicates=frame.duplicate_input,
        )
    with columns[1]:
        st.caption("Output DataFrame")
        _row_cards(
            scene.output_dataframe,
            frame.output_indices,
            active=frame.highlighted_output,
            matched=matched_output,
            generated=frame.generated_output,
        )
    if scene.operation == "join":
        with columns[2]:
            st.caption("Right DataFrame")
            _row_cards(
                scene.right_dataframe,
                frame.right_indices or tuple(range(len(scene.right_dataframe))),
                active=frame.right_indices if frame.phase != "Key match" else (),
                matched=frame.right_indices if frame.phase == "Key match" else (),
            )


def dataframe_change_summary(scene: AnimationScene) -> str:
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
