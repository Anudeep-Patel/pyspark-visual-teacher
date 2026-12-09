"""History-backed visual scenes for supported DataFrame operations."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .engine import _compare_structs, _eval_expression, _spark_compare_values, _sort_rows


@dataclass(frozen=True)
class RowGroup:
    label: str
    indices: tuple[int, ...]


@dataclass(frozen=True)
class ArrayProgress:
    source_label: str
    output_label: str
    input_values: tuple[Any, ...]
    output_values: tuple[Any, ...]
    placed_count: int
    mode: str = "sort"


@dataclass(frozen=True)
class StructFieldComparison:
    column: str
    current_value: Any
    candidate_value: Any
    comparison: int


@dataclass(frozen=True)
class StructProgress:
    columns: tuple[str, ...]
    candidate_values: tuple[Any, ...]
    best_values: tuple[Any, ...] | None
    comparison: int | None
    selected_values: tuple[Any, ...]
    candidate_index: int
    selected_index: int
    field_comparisons: tuple[StructFieldComparison, ...] = ()


@dataclass(frozen=True)
class AnimationFrame:
    phase: str
    explanation: str
    input_indices: tuple[int, ...]
    output_indices: tuple[int, ...]
    right_indices: tuple[int, ...] = ()
    highlighted_input: tuple[int, ...] = ()
    discarded_input: tuple[int, ...] = ()
    duplicate_input: tuple[int, ...] = ()
    highlighted_output: tuple[int, ...] = ()
    groups: tuple[RowGroup, ...] = ()
    array_progress: ArrayProgress | None = None
    generated_output: tuple[int, ...] = ()
    struct_progress: StructProgress | None = None


@dataclass(frozen=True)
class AnimationScene:
    operation: str
    parameters: Any
    explanation: str
    input_dataframe: tuple[dict[str, Any], ...]
    output_dataframe: tuple[dict[str, Any], ...]
    right_dataframe: tuple[dict[str, Any], ...]
    frames: tuple[AnimationFrame, ...]


_PURPOSES = {
    "filter": "Narrow a dataset to rows that meet a condition.",
    "groupBy": "Prepare related rows for per-group calculations.",
    "agg": "Summarize rows into calculated values, often one result per group.",
    "select": "Choose, rename, or calculate the columns a later step needs.",
    "withColumn": "Add a derived field or replace a field on each record.",
    "join": "Combine related records from two DataFrames using shared keys.",
    "orderBy": "Put records into a predictable order for reading or later processing.",
    "count": "Find how many rows remain without changing the DataFrame.",
    "collect": "Bring the current rows together as an action result.",
    "first": "Inspect the first row without changing the DataFrame.",
    "take": "Inspect a limited number of rows without changing the DataFrame.",
    "show": "Preview the current rows without changing the DataFrame.",
}


def purpose_for(operation: str) -> str:
    return _PURPOSES.get(operation, "To inspect the current DataFrame result.")


def _record_key(row: dict[str, Any]) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)


def _key(values: Any) -> str:
    return json.dumps(values, sort_keys=True, ensure_ascii=False, default=str)


def _row_indices(rows: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> tuple[int, ...]:
    return tuple(range(len(rows)))


def _group_label(columns: tuple[str, ...], row: dict[str, Any]) -> str:
    if not columns:
        return "All rows"
    values = ", ".join(f"{name}={row.get(name)!r}" for name in columns)
    return values


def _groups(
    rows: tuple[dict[str, Any], ...],
    columns: tuple[str, ...],
) -> list[tuple[str, tuple[int, ...], str]]:
    grouped: dict[str, list[int]] = {}
    labels: dict[str, str] = {}
    for index, row in enumerate(rows):
        values = tuple(row.get(column) for column in columns)
        key = _key(values)
        grouped.setdefault(key, []).append(index)
        labels[key] = _group_label(columns, row)
    return [(key, tuple(indices), labels[key]) for key, indices in grouped.items()]


def _matching_indices(
    source: tuple[dict[str, Any], ...],
    target: tuple[dict[str, Any], ...],
) -> tuple[int | None, ...]:
    available: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(source):
        available[_record_key(row)].append(index)
    result: list[int | None] = []
    for row in target:
        matches = available[_record_key(row)]
        result.append(matches.pop(0) if matches else None)
    return tuple(result)


def _parameter_value(parameters: Any, key: str, default: Any = None) -> Any:
    return parameters.get(key, default) if isinstance(parameters, dict) else default


def _aggregate_items(parameters: Any) -> tuple[Any, ...]:
    if isinstance(parameters, dict):
        return tuple(parameters.get("aggregates", ()))
    return tuple(parameters or ())


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _expression_items(operation: str, parameters: Any) -> tuple[Any, ...]:
    if operation == "withColumn":
        return (parameters[1],) if isinstance(parameters, (tuple, list)) and len(parameters) > 1 else ()
    if operation == "select":
        return tuple(
            _field(projection, "expression")
            for projection in (parameters or ())
            if _field(projection, "expression") is not None
        )
    return ()


def _basic_frame(
    phase: str,
    explanation: str,
    inputs: tuple[dict[str, Any], ...],
    outputs: tuple[dict[str, Any], ...],
    **kwargs: Any,
) -> AnimationFrame:
    return AnimationFrame(
        phase,
        explanation,
        kwargs.pop("input_indices", _row_indices(inputs)),
        kwargs.pop("output_indices", _row_indices(outputs)),
        **kwargs,
    )


def _filter_frames(
    inputs: tuple[dict[str, Any], ...],
    outputs: tuple[dict[str, Any], ...],
) -> list[AnimationFrame]:
    output_indices_by_row: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(outputs):
        output_indices_by_row[_record_key(row)].append(index)
    kept_outputs: list[int] = []
    frames = [
        _basic_frame("Ready", "Each input row is checked against the filter condition.", inputs, outputs,
                     output_indices=())
    ]
    for index, row in enumerate(inputs):
        matches = output_indices_by_row[_record_key(row)]
        if matches:
            kept_outputs.append(matches.pop(0))
            phase = "Matches"
            note = "This row appears in the transformation output."
        else:
            phase = "Discarded"
            note = "This input row is absent from the output, so the filter discarded it."
        frames.append(_basic_frame(
            phase,
            note,
            inputs,
            outputs,
            input_indices=(index,),
            output_indices=(kept_outputs[-1],) if phase == "Matches" else (),
            highlighted_input=(index,) if phase == "Matches" else (),
            discarded_input=(index,) if phase == "Discarded" else (),
            highlighted_output=(kept_outputs[-1],) if phase == "Matches" else (),
        ))
    return frames


def _group_by_frames(
    inputs: tuple[dict[str, Any], ...],
    outputs: tuple[dict[str, Any], ...],
    columns: tuple[str, ...],
) -> list[AnimationFrame]:
    frames = [
        _basic_frame("Ready", f"Rows will be grouped by {', '.join(columns)}.", inputs, outputs)
    ]
    memberships: dict[str, list[int]] = {}
    labels: dict[str, str] = {}
    for row_index, row in enumerate(inputs):
        key = _key(tuple(row.get(column) for column in columns))
        memberships.setdefault(key, []).append(row_index)
        labels[key] = _group_label(columns, row)
        visible_groups = tuple(
            RowGroup(labels[group_key], tuple(indices))
            for group_key, indices in memberships.items()
        )
        frames.append(_basic_frame(
            "Grouping rows",
            "This row joins its matching group. Rows with identical keys accumulate together; no values are calculated yet.",
            inputs,
            outputs,
            input_indices=(row_index,),
            highlighted_input=(row_index,),
            groups=visible_groups,
        ))
    return frames


def _aggregate_frames(
    inputs: tuple[dict[str, Any], ...],
    outputs: tuple[dict[str, Any], ...],
    parameters: Any,
) -> list[AnimationFrame]:
    aggregates = _aggregate_items(parameters)
    columns = tuple(_parameter_value(parameters, "group_columns", ()))
    aliases = tuple(_field(item, "alias", "") for item in aggregates)
    group_columns = columns or tuple(
        column for column in outputs[0] if column not in aliases
    ) if outputs else columns
    input_groups = _groups(inputs, group_columns) if group_columns else [("all", _row_indices(inputs), "All rows")]
    output_by_group: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(outputs):
        group_key = _key(tuple(row.get(column) for column in group_columns))
        output_by_group[group_key].append(index)

    frames = [
        _basic_frame("Ready", "Input rows will be reduced to the aggregate result rows.", inputs, outputs)
    ]
    for group_key, input_indices, label in input_groups:
        matching_outputs = (
            tuple(output_by_group.get(group_key, ())) if group_columns else _row_indices(outputs)
        )
        for aggregate in aggregates or (None,):
            function = _field(aggregate, "function", "aggregate")
            alias = _field(aggregate, "alias", "result")
            column_names = tuple(_field(aggregate, "columns", ()))
            column = column_names[0] if column_names else "*"
            detail = f"{function}({column}) produces '{alias}' for {label}."
            generated_output = matching_outputs
            group_view = (RowGroup(label, input_indices),)
            if function in {"collect_set", "collect_list"} and column != "*":
                seen: set[str] = set()
                collected: list[Any] = []
                source_values: list[Any] = []
                for index in input_indices:
                    value = inputs[index].get(column)
                    if value is None:
                        frames.append(_basic_frame(
                            "Null ignored",
                            f"{function} ignores null values, so this row is not added to '{alias}'.",
                            inputs,
                            outputs,
                            input_indices=(index,),
                            output_indices=(),
                            highlighted_input=(index,),
                            groups=group_view,
                        ))
                        continue
                    source_values.append(value)
                    value_key = _key(value)
                    duplicate = value_key in seen
                    seen.add(value_key)
                    if not duplicate or function == "collect_list":
                        collected.append(value)
                    if function == "collect_set":
                        phase = "Duplicate removed" if duplicate else "Collecting values"
                        note = (
                            f"'{value}' is already in this set, so this occurrence is excluded."
                            if duplicate
                            else f"Add '{value}' to the set for {label}."
                        )
                    else:
                        phase = "Duplicate retained" if duplicate else "Collecting values"
                        note = (
                            f"Add this repeated '{value}' value to the list; collect_list keeps duplicates."
                            if duplicate
                            else f"Add '{value}' to the list for {label}."
                        )
                    frames.append(_basic_frame(
                        phase,
                        note,
                        inputs,
                        outputs,
                        input_indices=(index,),
                        output_indices=(),
                        highlighted_input=(index,),
                        duplicate_input=(index,) if duplicate else (),
                        groups=group_view,
                        array_progress=ArrayProgress(
                            column, alias, tuple(source_values), tuple(collected),
                            len(collected), "collect",
                        ),
                    ))
                if _field(aggregate, "sort_array", False) and matching_outputs:
                    output_index = matching_outputs[0]
                    result_values = outputs[output_index].get(alias)
                    if isinstance(result_values, list):
                        for placed_count in range(1, len(result_values) + 1):
                            frames.append(_basic_frame(
                                "Sorting array elements",
                                f"Output position {placed_count} is taken from the actual sorted result.",
                                inputs,
                                outputs,
                                input_indices=input_indices,
                                output_indices=(output_index,),
                                highlighted_input=input_indices,
                                highlighted_output=(output_index,),
                                generated_output=(output_index,),
                                groups=group_view,
                                array_progress=ArrayProgress(
                                    column, alias, tuple(collected), tuple(result_values),
                                    placed_count, "sort",
                                ),
                            ))
                frames.append(_basic_frame(
                    "Collected array",
                    f"The actual {function} result for {label} is shown in the generated output row.",
                    inputs,
                    outputs,
                    input_indices=input_indices,
                    output_indices=matching_outputs,
                    highlighted_input=input_indices,
                    highlighted_output=matching_outputs,
                    generated_output=generated_output,
                    groups=group_view,
                    array_progress=ArrayProgress(
                        column, alias, tuple(source_values),
                        tuple(outputs[matching_outputs[0]].get(alias, ()))
                        if matching_outputs and isinstance(outputs[matching_outputs[0]].get(alias), list)
                        else tuple(collected),
                        len(outputs[matching_outputs[0]].get(alias, ()))
                        if matching_outputs and isinstance(outputs[matching_outputs[0]].get(alias), list)
                        else len(collected),
                        "sort" if _field(aggregate, "sort_array", False) else "collect",
                    ),
                ))
                continue

            if function == "max_struct" and matching_outputs and input_indices:
                struct_fields = tuple(_field(aggregate, "struct_fields", ()))
                column_names = tuple(
                    _field(field, "name", "") for field in struct_fields
                ) or column_names
                best_index: int | None = None
                best_values: tuple[Any, ...] | None = None
                for candidate_index in input_indices:
                    candidate = (
                        tuple(
                            _eval_expression(_field(field, "expression"), inputs[candidate_index])
                            for field in struct_fields
                        )
                        if struct_fields
                        else tuple(inputs[candidate_index].get(name) for name in column_names)
                    )
                    previous_best = best_values
                    field_comparisons: list[StructFieldComparison] = []
                    comparison: int | None = None
                    if previous_best is not None:
                        for name, current_value, candidate_value in zip(
                            column_names, previous_best, candidate
                        ):
                            field_comparison = _spark_compare_values(
                                candidate_value, current_value
                            )
                            field_comparisons.append(StructFieldComparison(
                                name, current_value, candidate_value, field_comparison
                            ))
                            if field_comparison:
                                comparison = field_comparison
                                break
                        if comparison is None:
                            comparison = _compare_structs(candidate, previous_best)
                    if best_values is None or comparison > 0:
                        best_values = candidate
                        best_index = candidate_index
                    output_index = matching_outputs[0]
                    frames.append(_basic_frame(
                        "Comparing structs",
                        (
                            "This is the first struct in the group and becomes the current maximum."
                            if comparison is None
                            else "Structs are compared field by field from left to right; null sorts below non-null."
                        ),
                        inputs,
                        outputs,
                        input_indices=(candidate_index,),
                        output_indices=(),
                        highlighted_input=(candidate_index,),
                        groups=group_view,
                        struct_progress=StructProgress(
                            column_names, candidate, previous_best,
                            comparison=comparison,
                            selected_values=best_values or (),
                            candidate_index=candidate_index,
                            selected_index=best_index if best_index is not None else candidate_index,
                            field_comparisons=tuple(field_comparisons),
                        ),
                    ))
                output_index = matching_outputs[0]
                result_struct = outputs[output_index].get(alias)
                selected_values = tuple(
                    result_struct.get(name) for name in column_names
                ) if isinstance(result_struct, dict) else (best_values or ())
                frames.append(_basic_frame(
                    "Selected maximum struct",
                    f"The lexicographically greatest struct for {label} is in the actual output.",
                    inputs,
                    outputs,
                    input_indices=(best_index,) if best_index is not None else input_indices,
                    output_indices=(output_index,),
                    highlighted_input=(best_index,) if best_index is not None else (),
                    highlighted_output=(output_index,),
                    generated_output=(output_index,),
                    groups=group_view,
                    struct_progress=StructProgress(
                        column_names, selected_values, selected_values, 0,
                        selected_values,
                        best_index if best_index is not None else input_indices[0],
                        best_index if best_index is not None else input_indices[0],
                        tuple(
                            StructFieldComparison(name, value, value, 0)
                            for name, value in zip(column_names, selected_values)
                        ),
                    ),
                ))
                continue

            if _field(aggregate, "sort_array", False):
                detail += " The resulting array is sorted in the output."
            frames.append(_basic_frame(
                "Combining values",
                detail,
                inputs,
                outputs,
                input_indices=input_indices,
                output_indices=matching_outputs,
                highlighted_input=input_indices,
                highlighted_output=matching_outputs,
                generated_output=generated_output,
                groups=group_view,
            ))
    return frames


def _join_frames(
    inputs: tuple[dict[str, Any], ...],
    outputs: tuple[dict[str, Any], ...],
    parameters: Any,
) -> list[AnimationFrame]:
    keys = tuple(_parameter_value(parameters, "keys", ()))
    right_rows = tuple(_parameter_value(parameters, "right_dataframe", ()))
    how = _parameter_value(parameters, "how", "inner")
    frames = [
        _basic_frame(
            "Ready",
            f"Records are compared using {', '.join(keys)}. Null keys do not match.",
            inputs,
            outputs,
            right_indices=_row_indices(right_rows),
        )
    ]
    matched_right: set[int] = set()
    output_cursor = 0
    for left_index, left in enumerate(inputs):
        key_values = tuple(left.get(column) for column in keys)
        candidates = tuple(
            index for index, right in enumerate(right_rows)
            if all(value is not None for value in key_values)
            and key_values == tuple(right.get(column) for column in keys)
        )
        matched_right.update(candidates)
        if how == "left_semi":
            output_count = int(bool(candidates))
        elif how == "left_anti":
            output_count = int(not candidates)
        elif candidates:
            output_count = len(candidates)
        elif how in {"left", "outer", "full", "left_outer", "full_outer"}:
            output_count = 1
        else:
            output_count = 0
        result_indices = tuple(range(output_cursor, output_cursor + output_count))
        output_cursor += output_count
        frames.append(_basic_frame(
            "Key match" if candidates else "No matching key",
            "Matching right-side records are joined to this left row."
            if candidates else "No right-side record matches this key; the join type determines whether it remains.",
            inputs,
            outputs,
            input_indices=(left_index,),
            output_indices=result_indices,
            right_indices=candidates,
            highlighted_input=(left_index,),
            highlighted_output=result_indices,
        ))
    unmatched_right = tuple(index for index in _row_indices(right_rows) if index not in matched_right)
    if unmatched_right:
        frames.append(_basic_frame(
            "Unmatched right rows",
            "These right-side rows have no matching left key; only an outer/right join includes them.",
            inputs,
            outputs,
            input_indices=(),
            output_indices=tuple(range(output_cursor, len(outputs))),
            highlighted_output=tuple(range(output_cursor, len(outputs))),
            right_indices=unmatched_right,
        ))
    return frames


def _window_frames(
    operation: str,
    parameters: Any,
    inputs: tuple[dict[str, Any], ...],
    outputs: tuple[dict[str, Any], ...],
) -> list[AnimationFrame]:
    expressions = _expression_items(operation, parameters)
    window = next((item for item in expressions if _field(item, "kind") == "window"), None)
    if window is None:
        return []
    function, spec = _field(window, "value", (None, None))
    partition_columns = tuple(_field(spec, "partition_by", ()))
    ordering = tuple(_field(spec, "order_by", ()))
    grouped = _groups(inputs, partition_columns) if partition_columns else [
        ("all", _row_indices(inputs), "All rows")
    ]
    output_indices = tuple(range(min(len(inputs), len(outputs))))
    frames = [
        _basic_frame(
            "Partitioning",
            f"Rows are partitioned by {', '.join(partition_columns) if partition_columns else 'the whole DataFrame'}.",
            inputs,
            outputs,
        )
    ]
    for _, indices, label in grouped:
        ordered_indices = indices
        if ordering:
            ordered_rows = _sort_rows([inputs[index] for index in indices], ordering)
            local_indices = _matching_indices(
                tuple(inputs[index] for index in indices), tuple(ordered_rows)
            )
            ordered_indices = tuple(indices[index] for index in local_indices if index is not None)
        order_columns = ", ".join(_field(item, "column") for item in ordering)
        frames.append(_basic_frame(
            "Partition and order",
            f"{label} contains these rows, ordered by {order_columns or 'input order'}.",
            inputs,
            outputs,
            input_indices=ordered_indices,
            groups=(RowGroup(label, ordered_indices),),
        ))
        for index in ordered_indices:
            output_index = output_indices[index] if index < len(output_indices) else None
            frames.append(_basic_frame(
                f"{function} value",
                f"{label} is ordered by {order_columns or 'input order'}; the calculated value shown is from the actual output row.",
                inputs,
                outputs,
                input_indices=(index,),
                output_indices=(output_index,) if output_index is not None else (),
                highlighted_input=(index,),
                highlighted_output=(output_index,) if output_index is not None else (),
                groups=(RowGroup(label, (index,)),),
            ))
    return frames


def _array_sort_frames(
    operation: str,
    parameters: Any,
    inputs: tuple[dict[str, Any], ...],
    outputs: tuple[dict[str, Any], ...],
) -> list[AnimationFrame]:
    if operation == "withColumn" and isinstance(parameters, (tuple, list)) and len(parameters) > 1:
        output_column, expression = parameters[0], parameters[1]
        if _field(expression, "kind") != "array_sort":
            return []
    else:
        projection = next(
            (
                item for item in (parameters or ())
                if _field(_field(item, "expression"), "kind") == "array_sort"
            ),
            None,
        )
        if projection is None:
            return []
        expression = _field(projection, "expression")
        output_column = _field(projection, "alias", "array_sort")
    source_expression = _field(expression, "arguments", ())[0]
    source_column = _field(source_expression, "value", "array")
    paired = tuple(range(min(len(inputs), len(outputs))))
    frames = [
        _basic_frame("Ready", "Array elements are reordered; the values come from the input and output rows.", inputs, outputs)
    ]
    for output_index, input_index in enumerate(paired):
        if input_index is None:
            continue
        source_values = inputs[input_index].get(source_column)
        output_values = outputs[output_index].get(output_column)
        if not isinstance(source_values, list) or not isinstance(output_values, list):
            continue
        source_values = tuple(source_values)
        output_values = tuple(output_values)
        for placed_count in range(1, len(output_values) + 1):
            frames.append(_basic_frame(
                "Sorting array elements",
                f"Output position {placed_count} contains a value from the actual sorted result.",
                inputs,
                outputs,
                input_indices=(input_index,),
                output_indices=(output_index,),
                highlighted_input=(input_index,),
                highlighted_output=(output_index,),
                array_progress=ArrayProgress(
                    source_column, output_column, source_values,
                    output_values, placed_count,
                ),
            ))
    return frames


def build_scene(
    input_dataframe: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    operation: str,
    operation_parameters: Any,
    output_dataframe: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    explanation: str,
) -> AnimationScene:
    """Build an animation whose displayed records are slices of actual history."""
    inputs = tuple(dict(row) for row in input_dataframe)
    outputs = tuple(dict(row) for row in output_dataframe)
    parameters = operation_parameters
    right_rows = tuple(
        dict(row) for row in _parameter_value(parameters, "right_dataframe", ())
    )
    frames: list[AnimationFrame]

    if operation == "filter":
        frames = _filter_frames(inputs, outputs)
    elif operation == "groupBy":
        frames = _group_by_frames(inputs, outputs, tuple(parameters or ()))
    elif operation == "agg":
        frames = _aggregate_frames(inputs, outputs, parameters)
    elif operation == "join":
        frames = _join_frames(inputs, outputs, parameters)
    elif operation == "orderBy":
        paired = _matching_indices(inputs, outputs)
        frames = [
            _basic_frame("Ready", "Rows will move into the output order.", inputs, outputs)
        ]
        for output_index, input_index in enumerate(paired):
            if input_index is not None:
                frames.append(_basic_frame(
                    "Ordering rows",
                    "This output position is from the actual ordered DataFrame.",
                    inputs,
                    outputs,
                    input_indices=(input_index,),
                    output_indices=(output_index,),
                    highlighted_input=(input_index,),
                    highlighted_output=(output_index,),
                ))
    else:
        frames = _array_sort_frames(operation, parameters, inputs, outputs)
        if not frames:
            frames = _window_frames(operation, parameters, inputs, outputs)
        if not frames and operation == "select":
            frames = [
                _basic_frame(
                    "Selected DataFrame",
                    "The selected columns and aliases form this DataFrame from the actual output rows.",
                    inputs,
                    outputs,
                    highlighted_output=_row_indices(outputs),
                    generated_output=_row_indices(outputs),
                )
            ]
        if not frames and operation == "withColumn":
            paired = tuple(range(min(len(inputs), len(outputs))))
            frames = [
                _basic_frame("Ready", "Each input record is carried forward with its actual output values.", inputs, outputs)
            ]
            for output_index, input_index in enumerate(paired):
                if input_index is not None:
                    frames.append(_basic_frame(
                        "Updating record",
                        "The output row shows the added or replaced column calculated by the engine.",
                        inputs,
                        outputs,
                        input_indices=(input_index,),
                        output_indices=(output_index,),
                        highlighted_input=(input_index,),
                        highlighted_output=(output_index,),
                    ))
        if not frames:
            frames = [
                _basic_frame(
                    "Transformation result",
                    _PURPOSES.get(operation, "The displayed output is the result recorded for this operation."),
                    inputs,
                    outputs,
                    highlighted_output=_row_indices(outputs),
                )
            ]

    return AnimationScene(
        operation,
        operation_parameters,
        explanation,
        inputs,
        outputs,
        right_rows,
        tuple(frames),
    )
