"""Controlled, row-based execution of parsed PySpark transformations."""

from __future__ import annotations

import json
import operator
from dataclasses import asdict, dataclass
from functools import cmp_to_key
from typing import Any, Callable

from .parser import (
    Aggregate,
    ColumnExpression,
    Operation,
    OrderColumn,
    Pipeline,
    Projection,
    StructField,
    WindowSpec,
)


@dataclass(frozen=True)
class Step:
    operation: str
    explanation: str
    before: tuple[dict[str, Any], ...]
    after: tuple[dict[str, Any], ...]
    parameters: Any = None
    action_result: Any = None

    @property
    def input_dataframe(self) -> tuple[dict[str, Any], ...]:
        return self.before

    @property
    def intermediate_dataframe(self) -> tuple[dict[str, Any], ...]:
        return self.after

    @property
    def resulting_dataframe(self) -> tuple[dict[str, Any], ...]:
        return self.after

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_dataframe": _json_safe(self.before),
            "operation_name": self.operation,
            "operation_parameters": _json_safe(self.parameters),
            "intermediate_dataframe": _json_safe(self.after),
            "resulting_dataframe": _json_safe(self.after),
            "explanation": self.explanation,
            "action_result": _json_safe(self.action_result),
        }


@dataclass(frozen=True)
class ExecutionResult:
    rows: tuple[dict[str, Any], ...]
    steps: tuple[Step, ...]
    actions: tuple[dict[str, Any], ...] = ()
    order_sensitive: bool = False

    @property
    def history(self) -> tuple[dict[str, Any], ...]:
        return tuple(step.to_dict() for step in self.steps)


COMPARISONS: dict[str, Callable[[Any, Any], Any]] = {
    "==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le,
    ">": operator.gt, ">=": operator.ge, "in": lambda value, choices: value in choices,
    "not in": lambda value, choices: value not in choices,
}
ARITHMETIC: dict[str, Callable[[Any, Any], Any]] = {
    "+": operator.add, "-": operator.sub, "*": operator.mul,
    "/": operator.truediv, "%": operator.mod,
}


def _json_safe(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {key: _json_safe(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _column(row: dict[str, Any], name: str) -> Any:
    try:
        return row[name]
    except KeyError as error:
        raise ValueError(f"Missing input column: {name}") from error


def _eval_expression(expression: ColumnExpression, row: dict[str, Any]) -> Any:
    kind = expression.kind
    if kind == "column":
        return _column(row, expression.value)
    if kind in {"literal", "star"}:
        return expression.value
    if kind == "array_sort":
        value = _eval_expression(expression.arguments[0], row)
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError("array_sort() requires an array column.")
        try:
            return sorted(value, key=lambda item: (item is None, item))
        except TypeError as error:
            raise ValueError("array_sort() cannot order these array element types.") from error
    if kind == "length":
        value = _eval_expression(expression.arguments[0], row)
        if value is None:
            return None
        if not isinstance(value, (str, bytes, bytearray)):
            raise ValueError("length() requires a string or binary column.")
        return len(value)
    if kind == "null_check":
        value = _eval_expression(expression.arguments[0], row)
        return value is None if expression.value == "isnull" else value is not None
    if kind == "struct":
        return {str(index): _eval_expression(item, row) for index, item in enumerate(expression.arguments)}
    if kind == "unary":
        value = _eval_expression(expression.arguments[0], row)
        if value is None:
            return None
        if expression.value == "-":
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError("Unary minus requires a numeric value.")
            return -value
        if expression.value == "not":
            if not isinstance(value, bool):
                raise ValueError("Boolean not requires a boolean value.")
            return not value
        return None
    if kind == "binary":
        left, right = (_eval_expression(item, row) for item in expression.arguments)
        if left is None or right is None:
            return None
        if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in (left, right)):
            raise ValueError(f"Arithmetic operator {expression.value} requires numeric values.")
        try:
            return ARITHMETIC[expression.value](left, right)
        except ZeroDivisionError as error:
            raise ValueError("Column expression divided by zero.") from error
        except (TypeError, ValueError) as error:
            raise ValueError(f"Cannot apply {expression.value} to these column values.") from error
    if kind == "compare":
        left, right = (_eval_expression(item, row) for item in expression.arguments)
        if left is None or right is None:
            return None
        if expression.value in {"in", "not in"} and isinstance(right, list) and None in right:
            matches = left in [item for item in right if item is not None]
            if matches:
                return expression.value == "in"
            return None
        try:
            return COMPARISONS[expression.value](left, right)
        except (TypeError, ValueError) as error:
            raise ValueError("Cannot compare these column values.") from error
    if kind == "boolean":
        values = [_eval_expression(item, row) for item in expression.arguments]
        if any(value is not None and not isinstance(value, bool) for value in values):
            raise ValueError("Boolean operators require boolean values.")
        if expression.value == "and":
            return False if False in values else (None if None in values else True)
        return True if True in values else (None if None in values else False)
    if kind in {"aggregate", "window_pending"}:
        raise ValueError(f"{kind} expression is only valid in an aggregation or window.")
    if kind == "window":
        raise ValueError("Window expressions are evaluated within a dataframe operation.")
    raise ValueError(f"Unsupported column expression: {kind}")


def _filter_matches(expression: ColumnExpression, row: dict[str, Any]) -> bool:
    # Spark filters retain only rows whose predicate is true; false and null are dropped.
    result = _eval_expression(expression, row)
    if result is not None and not isinstance(result, bool):
        raise ValueError("filter() condition must evaluate to a boolean or null.")
    return result is True


def _expression_columns(expression: ColumnExpression) -> set[str]:
    columns = {expression.value} if expression.kind == "column" else set()
    if expression.kind == "window":
        _, spec = expression.value
        columns.update(spec.partition_by)
        columns.update(item.column for item in spec.order_by)
    for argument in expression.arguments:
        if isinstance(argument, ColumnExpression):
            columns.update(_expression_columns(argument))
    return columns


def _require_columns(required: set[str], available: list[str] | set[str] | None) -> None:
    if available is None:
        return
    missing = sorted(required - set(available))
    if missing:
        raise ValueError(f"Missing input column: {missing[0]}")


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((key, _freeze(item)) for key, item in value.items()))
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    try:
        hash(value)
    except TypeError as error:
        raise ValueError("Grouping/join keys must contain scalar values.") from error
    return value


def _spark_compare_values(left: Any, right: Any) -> int:
    if left is None:
        return 0 if right is None else -1
    if right is None:
        return 1
    try:
        return (left > right) - (left < right)
    except TypeError as error:
        raise ValueError("Cannot order values with different, incompatible types.") from error


def _compare_rows(left: dict[str, Any], right: dict[str, Any], ordering: tuple[OrderColumn, ...]) -> int:
    for item in ordering:
        left_value, right_value = _column(left, item.column), _column(right, item.column)
        if left_value is None or right_value is None:
            nulls_first = item.nulls_first if item.nulls_first is not None else not item.descending
            result = 0 if left_value is right_value else (
                -1 if (left_value is None) == nulls_first else 1
            )
        else:
            result = _spark_compare_values(left_value, right_value)
            if item.descending:
                result = -result
        if result:
            return result
    return 0


def _sort_rows(rows: list[dict[str, Any]], ordering: tuple[OrderColumn, ...]) -> list[dict[str, Any]]:
    return sorted(rows, key=cmp_to_key(lambda left, right: _compare_rows(left, right, ordering)))


def _aggregate_value(rows: list[dict[str, Any]], aggregate: Aggregate) -> Any:
    function = aggregate.function
    if function == "max_struct":
        fields = aggregate.struct_fields or tuple(
            StructField(column, ColumnExpression("column", column))
            for column in aggregate.columns
        )
        values = [
            tuple(_eval_expression(field.expression, row) for field in fields)
            for row in rows
        ]
        if not values:
            return None
        return dict(zip(
            (field.name for field in fields),
            max(values, key=cmp_to_key(_compare_structs)),
        ))
    column = aggregate.columns[0]
    values = [None if column == "*" else _column(row, column) for row in rows]
    non_null = [value for value in values if value is not None]
    if function == "count":
        return len(rows) if column == "*" else len(non_null)
    if function == "collect_set":
        unique: dict[str, Any] = {}
        for value in non_null:
            unique.setdefault(json.dumps(value, sort_keys=True, default=str), value)
        return list(unique.values())
    if function == "collect_list":
        return non_null
    if not non_null:
        return None
    try:
        if function in {"sum", "avg"} and any(
            not isinstance(value, (int, float)) or isinstance(value, bool) for value in non_null
        ):
            raise ValueError(f"{function}() requires numeric values in '{column}'.")
        if function == "sum":
            return sum(non_null)
        if function == "max":
            return max(non_null)
        if function == "min":
            return min(non_null)
        if function == "avg":
            return sum(non_null) / len(non_null)
    except TypeError as error:
        raise ValueError(f"{function}() received incompatible values in '{column}'.") from error
    raise ValueError(f"Unsupported aggregate: {function}")


def _aggregate_result(rows: list[dict[str, Any]], aggregate: Aggregate) -> Any:
    value = _aggregate_value(rows, aggregate)
    if aggregate.sort_array:
        try:
            return sorted(value, key=lambda item: (item is None, item))
        except TypeError as error:
            raise ValueError("array_sort() cannot order these array element types.") from error
    return value


def _compare_structs(left: tuple[Any, ...], right: tuple[Any, ...]) -> int:
    for left_value, right_value in zip(left, right):
        result = _spark_compare_values(left_value, right_value)
        if result:
            return result
    return (len(left) > len(right)) - (len(left) < len(right))


def _run_aggregate(rows: list[dict[str, Any]], aggregates: tuple[Aggregate, ...],
                   group_columns: tuple[str, ...] | None) -> list[dict[str, Any]]:
    if group_columns is None:
        return [{aggregate.alias: _aggregate_result(rows, aggregate) for aggregate in aggregates}]
    groups: dict[Any, tuple[tuple[Any, ...], list[dict[str, Any]]]] = {}
    for row in rows:
        key = tuple(_column(row, name) for name in group_columns)
        frozen = _freeze(key)
        if frozen not in groups:
            groups[frozen] = (key, [])
        groups[frozen][1].append(row)
    result = []
    for key, group_rows in groups.values():
        output = dict(zip(group_columns, key))
        for aggregate in aggregates:
            output[aggregate.alias] = _aggregate_result(group_rows, aggregate)
        result.append(output)
    return result


def _join_rows(left_rows: list[dict[str, Any]], right_rows: list[dict[str, Any]],
               keys: tuple[str, ...], how: str) -> list[dict[str, Any]]:
    right_key_names = set(keys)
    right_columns = list(dict.fromkeys(column for row in right_rows for column in row))
    left_columns = list(dict.fromkeys(column for row in left_rows for column in row))
    right_output_names: dict[str, str] = {}
    for name in right_columns:
        if name in right_key_names and name in keys:
            continue
        candidate = f"{name}_right" if name in left_columns else name
        suffix = 2
        while candidate in left_columns or candidate in right_output_names.values():
            candidate = f"{name}_right_{suffix}"
            suffix += 1
        right_output_names[name] = candidate

    index: dict[Any, list[dict[str, Any]]] = {}
    for row in right_rows:
        key = tuple(_column(row, name) for name in keys)
        if any(value is None for value in key):
            continue
        index.setdefault(_freeze(key), []).append(row)

    result: list[dict[str, Any]] = []
    matched_right: set[int] = set()
    for left in left_rows:
        key = tuple(_column(left, name) for name in keys)
        matches = [] if any(value is None for value in key) else index.get(_freeze(key), [])
        if how == "left_semi":
            if matches:
                result.append(dict(left))
            continue
        if how == "left_anti":
            if not matches:
                result.append(dict(left))
            continue
        if matches:
            for right in matches:
                matched_right.add(id(right))
                combined = dict(left)
                combined.update({
                    right_output_names[column]: value
                    for column, value in right.items()
                    if column in right_output_names
                })
                result.append(combined)
        elif how in {"left", "outer", "full", "left_outer", "full_outer"}:
            combined = dict(left)
            combined.update({name: None for name in right_output_names.values()})
            result.append(combined)

    if how in {"right", "outer", "full", "right_outer", "full_outer"}:
        for right in right_rows:
            if id(right) not in matched_right:
                combined = {name: None for name in left_columns}
                for key in keys:
                    if key in right:
                        combined[key] = right[key]
                combined.update({
                    right_output_names[column]: value
                    for column, value in right.items()
                    if column in right_output_names
                })
                result.append(combined)
    return result


def _join_schema(left: list[str], right: list[str], keys: tuple[str, ...], how: str) -> list[str]:
    if how in {"left_semi", "left_anti"}:
        return list(left)
    result = list(left)
    occupied = set(left)
    for column in right:
        if column in keys:
            continue
        candidate = f"{column}_right" if column in occupied else column
        suffix = 2
        while candidate in occupied:
            candidate = f"{column}_right_{suffix}"
            suffix += 1
        result.append(candidate)
        occupied.add(candidate)
    return result


def _window_values(rows: list[dict[str, Any]], expression: ColumnExpression) -> list[Any]:
    function, spec = expression.value
    if not isinstance(spec, WindowSpec):
        raise ValueError("Invalid window specification.")
    partitions: dict[Any, list[int]] = {}
    for index, row in enumerate(rows):
        partition_key = tuple(_column(row, name) for name in spec.partition_by)
        partitions.setdefault(_freeze(partition_key), []).append(index)
    values: list[Any] = [None] * len(rows)
    for indices in partitions.values():
        ordered_indices = sorted(
            indices,
            key=cmp_to_key(lambda left, right: _compare_rows(rows[left], rows[right], spec.order_by)),
        ) if spec.order_by else indices
        if function in {"rank", "dense_rank"} and not spec.order_by:
            raise ValueError(f"{function}() requires Window.orderBy(...).")
        for position, row_index in enumerate(ordered_indices):
            if function == "row_number":
                value = position + 1
            elif function in {"rank", "dense_rank"}:
                peer_position = position
                while peer_position > 0 and _compare_rows(
                    rows[ordered_indices[peer_position - 1]], rows[row_index], spec.order_by
                ) == 0:
                    peer_position -= 1
                value = peer_position + 1 if function == "rank" else 1 + sum(
                    _compare_rows(rows[ordered_indices[i - 1]], rows[ordered_indices[i]], spec.order_by) != 0
                    for i in range(1, peer_position + 1)
                )
            elif function in {"lag", "lead"}:
                column, offset, default = expression.arguments
                target = position - offset if function == "lag" else position + offset
                value = _column(rows[ordered_indices[target]], column) if 0 <= target < len(ordered_indices) else default
            else:
                if spec.order_by:
                    peer_end = position
                    while peer_end + 1 < len(ordered_indices) and _compare_rows(
                        rows[row_index], rows[ordered_indices[peer_end + 1]], spec.order_by
                    ) == 0:
                        peer_end += 1
                    frame_rows = [rows[item] for item in ordered_indices[:peer_end + 1]]
                else:
                    frame_rows = [rows[item] for item in ordered_indices]
                if function == "count" and expression.arguments[0].kind == "star":
                    columns = ("*",)
                else:
                    column_expression = expression.arguments[0]
                    if column_expression.kind != "column":
                        raise ValueError(f"{function}() window requires a column.")
                    columns = (column_expression.value,)
                value = _aggregate_value(frame_rows, Aggregate(function, columns, function))
            values[row_index] = value
    return values


def _project(rows: list[dict[str, Any]], projections: tuple[Projection | str, ...]) -> list[dict[str, Any]]:
    window_cache: dict[str, list[Any]] = {}
    result = []
    for index, row in enumerate(rows):
        output: dict[str, Any] = {}
        for projection in projections:
            if projection == "*":
                output.update(row)
                continue
            expression = projection.expression
            if expression is None:
                value = _column(row, projection.column)
            elif expression.kind == "window":
                cache_key = repr(expression)
                if cache_key not in window_cache:
                    window_cache[cache_key] = _window_values(rows, expression)
                value = window_cache[cache_key][index]
            else:
                value = _eval_expression(expression, row)
            output[projection.alias] = value
        result.append(output)
    return result


def _describe(operation: Operation) -> str:
    name = operation.name
    if name == "filter":
        return "Keep rows whose condition is true; Spark drops rows where it evaluates to false or null."
    if name == "groupBy":
        return f"Define groups by {', '.join(operation.arguments)}; rows are grouped when agg() is applied."
    if name == "agg":
        labels = ", ".join(
            f"{'array_sort(' + item.function + ')' if item.sort_array else item.function} → {item.alias}"
            for item in operation.arguments
        )
        return f"Compute {labels}, ignoring null inputs where Spark aggregates do."
    if name == "select":
        return "Project the requested columns and expressions."
    if name == "withColumn":
        return f"Add or replace column '{operation.arguments[0]}' using its expression."
    if name == "join":
        return f"Match rows on {', '.join(operation.arguments['keys'])} using a {operation.arguments['how']} join."
    if name == "orderBy":
        return "Sort rows using Spark's null ordering and the requested sort directions."
    if name == "count":
        return "Count the rows as a DataFrame action; the DataFrame itself is unchanged."
    if name in {"collect", "first", "take", "show"}:
        return f"Run the {name} action; the DataFrame itself is unchanged."
    return name


def execute_pipeline(pipeline: Pipeline, input_rows: list[dict[str, Any]],
                     dataframes: dict[str, list[dict[str, Any]]] | None = None) -> ExecutionResult:
    """Interpret parsed operations over records; user Python is never executed."""
    sources = {pipeline.source_name: input_rows, **(dataframes or {})}
    if pipeline.source_name not in sources:
        raise ValueError(f"No input DataFrame supplied for '{pipeline.source_name}'.")
    rows = [dict(row) for row in sources[pipeline.source_name]]
    schema: list[str] | None = list(rows[0]) if rows else None
    steps: list[Step] = []
    actions: list[dict[str, Any]] = []
    group_columns: tuple[str, ...] | None = None
    ordered = False

    for operation in pipeline.operations:
        before = tuple(dict(row) for row in rows)
        action_result = None
        if operation.name == "filter":
            _require_columns(_expression_columns(operation.arguments), schema)
            rows = [row for row in rows if _filter_matches(operation.arguments, row)]
        elif operation.name == "groupBy":
            _require_columns(set(operation.arguments), schema)
            group_columns = operation.arguments
        elif operation.name == "agg":
            _require_columns(
                {
                    column
                    for aggregate in operation.arguments
                    for column in aggregate.columns
                    if column != "*"
                },
                schema,
            )
            previous_groups = group_columns
            rows = _run_aggregate(rows, operation.arguments, group_columns)
            schema = list(previous_groups or ()) + [
                aggregate.alias for aggregate in operation.arguments
            ]
            group_columns = None
            ordered = False
        elif operation.name == "select":
            required = {
                column
                for projection in operation.arguments
                if projection != "*"
                for column in (
                    _expression_columns(projection.expression)
                    if projection.expression is not None
                    else {projection.column}
                )
            }
            _require_columns(required, schema)
            rows = _project(rows, operation.arguments)
            if schema is not None:
                schema = [
                    column
                    for projection in operation.arguments
                    if projection == "*"
                    for column in schema
                ] + [
                    projection.alias for projection in operation.arguments if projection != "*"
                ]
        elif operation.name == "withColumn":
            column_name, expression = operation.arguments
            _require_columns(_expression_columns(expression), schema)
            window_values = _window_values(rows, expression) if expression.kind == "window" else None
            updated = []
            for index, row in enumerate(rows):
                copy = dict(row)
                copy[column_name] = (
                    window_values[index] if window_values is not None
                    else _eval_expression(expression, row)
                )
                updated.append(copy)
            rows = updated
            if schema is not None and column_name not in schema:
                schema.append(column_name)
        elif operation.name == "join":
            config = operation.arguments
            right_name = config["right"]
            if right_name not in sources:
                raise ValueError(f"No input DataFrame supplied for join source '{right_name}'.")
            right_rows = sources[right_name]
            right_schema = set(right_rows[0]) if right_rows else None
            _require_columns(set(config["keys"]), schema)
            _require_columns(set(config["keys"]), right_schema)
            rows = _join_rows(rows, right_rows, config["keys"], config["how"])
            if schema is not None and right_schema is not None:
                schema = _join_schema(schema, list(right_rows[0]), config["keys"], config["how"])
            ordered = False
        elif operation.name == "orderBy":
            _require_columns({item.column for item in operation.arguments}, schema)
            rows = _sort_rows(rows, operation.arguments)
            ordered = True
        elif operation.name in {"count", "collect", "first", "take", "show"}:
            if operation.name == "count":
                action_result = len(rows)
            elif operation.name == "first":
                action_result = dict(rows[0]) if rows else None
            elif operation.name == "take":
                action_result = tuple(dict(row) for row in rows[:operation.arguments])
            else:
                action_result = tuple(dict(row) for row in rows)
            actions.append({"action": operation.name, "result": action_result})
        else:
            raise ValueError(f"Unsupported operation: {operation.name}")

        parameters = operation.arguments
        if operation.name == "join":
            parameters = {
                **operation.arguments,
                "right_dataframe": tuple(
                    dict(row) for row in sources[operation.arguments["right"]]
                ),
            }
        steps.append(Step(
            operation.name,
            _describe(operation),
            before,
            tuple(dict(row) for row in rows),
            parameters,
            action_result,
        ))

    return ExecutionResult(tuple(rows), tuple(steps), tuple(actions), ordered)
