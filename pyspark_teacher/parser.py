"""Parse a bounded PySpark-like DSL into data; never evaluate submitted Python."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any


class PipelineError(ValueError):
    """Raised when code is outside the supported PySpark subset."""


@dataclass(frozen=True)
class ColumnExpression:
    kind: str
    value: Any = None
    arguments: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Aggregate:
    function: str
    columns: tuple[str, ...]
    alias: str
    expression: ColumnExpression | None = None
    sort_array: bool = False
    struct_fields: tuple[StructField, ...] = ()


@dataclass(frozen=True)
class Projection:
    function: str
    column: str
    alias: str
    expression: ColumnExpression | None = None


@dataclass(frozen=True)
class StructField:
    name: str
    expression: ColumnExpression


@dataclass(frozen=True)
class OrderColumn:
    column: str
    descending: bool = False
    nulls_first: bool | None = None


@dataclass(frozen=True)
class WindowSpec:
    partition_by: tuple[str, ...] = ()
    order_by: tuple[OrderColumn, ...] = ()


@dataclass(frozen=True)
class Operation:
    name: str
    arguments: Any
    source_code: str | None = field(default=None, compare=False, repr=False)

    @property
    def category(self) -> str:
        if self.name in {"count", "collect", "first", "take", "show"}:
            return "action"
        if self.name in {"agg", "aggregate"}:
            return "aggregation"
        return "transformation"


@dataclass(frozen=True)
class Pipeline:
    source_name: str
    operations: tuple[Operation, ...]

    @property
    def transformations(self) -> tuple[Operation, ...]:
        return tuple(op for op in self.operations if op.category == "transformation")

    @property
    def dataframe_operations(self) -> tuple[Operation, ...]:
        return self.operations

    @property
    def actions(self) -> tuple[Operation, ...]:
        return tuple(op for op in self.operations if op.category == "action")

    @property
    def aggregations(self) -> tuple[Aggregate, ...]:
        return tuple(
            aggregate
            for operation in self.operations
            if operation.category == "aggregation"
            for aggregate in operation.arguments
        )

    @property
    def column_expressions(self) -> tuple[ColumnExpression, ...]:
        expressions: list[ColumnExpression] = []

        def visit(value: Any) -> None:
            if isinstance(value, ColumnExpression):
                expressions.append(value)
                for argument in value.arguments:
                    visit(argument)
            elif isinstance(value, StructField):
                visit(value.expression)
            elif isinstance(value, Aggregate):
                visit(value.expression)
            elif isinstance(value, Projection):
                visit(value.expression)
            elif isinstance(value, dict):
                for item in value.values():
                    visit(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    visit(item)

        for operation in self.operations:
            visit(operation.arguments)
        return tuple(expressions)


SUPPORTED_METHODS = {
    "select", "filter", "where", "withColumn", "groupBy", "groupby",
    "agg", "aggregate", "join", "orderBy", "sort",
    "count", "collect", "first", "take", "show",
}
AGGREGATES = {"collect_set", "collect_list", "count", "sum", "max", "min", "avg"}
WINDOW_FUNCTIONS = {
    "row_number", "rank", "dense_rank", "lag", "lead", "count", "sum", "max", "min", "avg",
}
COMPARISON_OPERATORS = {
    ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=",
    ast.Gt: ">", ast.GtE: ">=", ast.In: "in", ast.NotIn: "not in",
}
ARITHMETIC_OPERATORS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%",
}


def _function_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    raise PipelineError("Only named PySpark functions are supported.")


def _column_name(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Call) and _function_name(node.func) == "col" and len(node.args) == 1:
        return _column_name(node.args[0])
    raise PipelineError("Columns must be strings or col('column_name') references.")


def _literal(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, bool, type(None))):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_literal(item) for item in node.elts]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _literal(node.operand)
        if isinstance(value, (int, float)):
            return -value if isinstance(node.op, ast.USub) else value
    raise PipelineError("Only scalar and list literals are supported.")


def _unwrap_alias(node: ast.AST) -> tuple[ast.AST, str | None]:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "alias":
        if len(node.args) != 1:
            raise PipelineError("alias() requires exactly one output name.")
        return node.func.value, _column_name(node.args[0])
    return node, None


def _parse_order(node: ast.AST) -> OrderColumn:
    descending = False
    nulls_first: bool | None = None
    if isinstance(node, ast.Call):
        function = _function_name(node.func)
        if function in {"asc", "desc", "asc_nulls_first", "asc_nulls_last",
                        "desc_nulls_first", "desc_nulls_last"}:
            if len(node.args) != 1 or node.keywords:
                raise PipelineError(f"{function}() requires exactly one column.")
            descending = function.startswith("desc")
            nulls_first = True if function.endswith("nulls_first") else (
                False if function.endswith("nulls_last") else None
            )
            return OrderColumn(_column_name(node.args[0]), descending, nulls_first)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        method = node.func.attr
        if method in {"asc", "desc", "asc_nulls_first", "asc_nulls_last",
                      "desc_nulls_first", "desc_nulls_last"}:
            if node.args or node.keywords:
                raise PipelineError(f"{method}() does not take arguments.")
            descending = method.startswith("desc")
            nulls_first = True if method.endswith("nulls_first") else (
                False if method.endswith("nulls_last") else None
            )
            node = node.func.value
    return OrderColumn(_column_name(node), descending, nulls_first)


def _parse_window_spec(node: ast.AST) -> WindowSpec:
    if isinstance(node, ast.Name) and node.id == "Window":
        return WindowSpec()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        method = node.func.attr
        if node.keywords:
            raise PipelineError("Window specifications do not support keyword arguments.")
        parent = node.func.value
        if method == "orderBy":
            previous = _parse_window_spec(parent)
            return WindowSpec(previous.partition_by, tuple(_parse_order(arg) for arg in node.args))
        if method == "partitionBy" and isinstance(parent, ast.Name) and parent.id == "Window":
            return WindowSpec(tuple(_column_name(arg) for arg in node.args))
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "Window":
        if node.attr == "partitionBy":
            return WindowSpec()
    raise PipelineError("Window specifications support Window.partitionBy(...).orderBy(...).")


def _parse_expression(node: ast.AST) -> ColumnExpression:
    if isinstance(node, ast.Constant):
        return ColumnExpression("literal", node.value)
    if isinstance(node, ast.Name):
        if node.id == "True":
            return ColumnExpression("literal", True)
        if node.id == "False":
            return ColumnExpression("literal", False)
        if node.id == "None":
            return ColumnExpression("literal", None)
        raise PipelineError("Bare names are not columns; use col('name') or F.col('name').")
    if isinstance(node, ast.BinOp):
        operator_name = ARITHMETIC_OPERATORS.get(type(node.op))
        if operator_name:
            return ColumnExpression(
                "binary", operator_name,
                (_parse_expression(node.left), _parse_expression(node.right)),
            )
        if isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            return ColumnExpression(
                "boolean", "and" if isinstance(node.op, ast.BitAnd) else "or",
                (_parse_expression(node.left), _parse_expression(node.right)),
            )
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return ColumnExpression("unary", "-", (_parse_expression(node.operand),))
        if isinstance(node.op, ast.Invert):
            return ColumnExpression("unary", "not", (_parse_expression(node.operand),))
    if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1:
        operator_name = COMPARISON_OPERATORS.get(type(node.ops[0]))
        if operator_name:
            return ColumnExpression(
                "compare", operator_name,
                (_parse_expression(node.left), _parse_expression(node.comparators[0])),
            )
    if isinstance(node, ast.Call):
        if node.keywords:
            raise PipelineError("Column functions do not support keyword arguments.")
        function = _function_name(node.func).lower()
        if function == "col" and len(node.args) == 1:
            return ColumnExpression("column", _column_name(node.args[0]))
        if function == "lit" and len(node.args) == 1:
            return ColumnExpression("literal", _literal(node.args[0]))
        if function == "array_sort" and len(node.args) == 1:
            return ColumnExpression("array_sort", None, (_parse_column_expression(node.args[0]),))
        if function == "length" and len(node.args) == 1:
            return ColumnExpression("length", None, (_parse_column_expression(node.args[0]),))
        if function in {"isnull", "isnotnull"} and isinstance(node.func, ast.Attribute):
            if node.args:
                raise PipelineError(f"{function}() does not take arguments.")
            return ColumnExpression(
                "null_check", function,
                (_parse_expression(node.func.value),),
            )
        if function == "isin" and isinstance(node.func, ast.Attribute):
            if not node.args:
                raise PipelineError("isin() requires at least one value.")
            if len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
                values = _literal(node.args[0])
            else:
                values = [_literal(argument) for argument in node.args]
            return ColumnExpression(
                "compare", "in",
                (_parse_expression(node.func.value), ColumnExpression("literal", values)),
            )
        if function == "between" and isinstance(node.func, ast.Attribute):
            if len(node.args) != 2:
                raise PipelineError("between() requires lower and upper bounds.")
            column = _parse_expression(node.func.value)
            lower = ColumnExpression("compare", ">=", (column, ColumnExpression("literal", _literal(node.args[0]))))
            upper = ColumnExpression("compare", "<=", (column, ColumnExpression("literal", _literal(node.args[1]))))
            return ColumnExpression("boolean", "and", (lower, upper))
        if function == "struct":
            return ColumnExpression("struct", None, tuple(_parse_expression(arg) for arg in node.args))
        if function in WINDOW_FUNCTIONS:
            return _parse_window_expression(node, function)
        if function in AGGREGATES:
            return _parse_aggregate_expression(node, function)[0]
        if function == "when":
            raise PipelineError("when() expressions are not supported yet.")
        raise PipelineError(f"Unsupported column function: {function}")
    raise PipelineError(f"Unsupported column expression: {type(node).__name__}.")


def _parse_window_expression(node: ast.Call, function: str) -> ColumnExpression:
    if node.keywords:
        raise PipelineError(f"{function}() does not support keyword arguments.")
    if function in {"row_number", "rank", "dense_rank"}:
        if node.args:
            raise PipelineError(f"{function}() takes no arguments.")
        window_arguments: tuple[Any, ...] = ()
    elif function in {"lag", "lead"}:
        if not 1 <= len(node.args) <= 3:
            raise PipelineError(f"{function}() requires a column and optional offset/default.")
        column = _parse_column_expression(node.args[0])
        if column.kind != "column":
            raise PipelineError(f"{function}() requires a column reference.")
        offset = _literal(node.args[1]) if len(node.args) > 1 else 1
        default = _literal(node.args[2]) if len(node.args) > 2 else None
        if not isinstance(offset, int) or offset < 0:
            raise PipelineError(f"{function}() offset must be a non-negative integer.")
        window_arguments = (column.value, offset, default)
    else:
        if len(node.args) != 1:
            raise PipelineError(f"{function}() requires exactly one column.")
        if function == "count" and isinstance(node.args[0], ast.Constant) and node.args[0].value == "*":
            window_arguments = (ColumnExpression("star"),)
        else:
            window_arguments = (_parse_column_expression(node.args[0]),)
    if not isinstance(node.func, ast.Attribute):
        raise PipelineError("Window functions must use .over(Window.partitionBy(...)).")
    return ColumnExpression("window_pending", function, window_arguments)


def _parse_column_expression(node: ast.AST) -> ColumnExpression:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return ColumnExpression("column", node.value)
    return _parse_expression(node)


def _parse_over(node: ast.AST) -> ColumnExpression:
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "over":
        return _parse_expression(node)
    if len(node.args) != 1:
        raise PipelineError("over() requires one Window specification.")
    if node.keywords:
        raise PipelineError("over() does not support keyword arguments.")
    if not isinstance(node.func.value, ast.Call):
        raise PipelineError("over() must follow a supported window function.")
    function_call = node.func.value
    function = _function_name(function_call.func).lower()
    if function not in WINDOW_FUNCTIONS:
        raise PipelineError(f"Unsupported window function: {function}")
    expression = _parse_window_expression(function_call, function)
    spec = _parse_window_spec(node.args[0])
    return ColumnExpression("window", (function, spec), expression.arguments)


def _parse_aggregate_expression(node: ast.AST, function: str) -> tuple[ColumnExpression, str | None]:
    if isinstance(node, ast.Call) and node.keywords:
        raise PipelineError(f"{function}() does not support keyword arguments.")
    node, alias = _unwrap_alias(node)
    if not isinstance(node, ast.Call) or _function_name(node.func).lower() != function:
        raise PipelineError("Malformed aggregate expression.")
    if function == "count" and len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
        if node.args[0].value == "*":
            return ColumnExpression("aggregate", function, (ColumnExpression("star"),)), alias
    if len(node.args) != 1:
        raise PipelineError(f"{function}() requires exactly one column.")
    argument = node.args[0]
    if function == "max" and isinstance(argument, ast.Call) and _function_name(argument.func).lower() == "struct":
        fields = []
        for item in argument.args:
            field_node, field_alias = _unwrap_alias(item)
            field_expression = _parse_column_expression(field_node)
            fields.append(StructField(
                field_alias or _expression_name(field_expression),
                field_expression,
            ))
        return ColumnExpression("aggregate", "max_struct", tuple(fields)), alias
    expression = _parse_column_expression(argument)
    if expression.kind != "column":
        raise PipelineError(f"{function}() requires a column reference.")
    return ColumnExpression("aggregate", function, (expression,)), alias


def _parse_aggregate(node: ast.AST) -> Aggregate:
    unaliased, alias = _unwrap_alias(node)
    if not isinstance(unaliased, ast.Call):
        raise PipelineError("agg() accepts supported aggregate function calls.")
    function = _function_name(unaliased.func).lower()
    if function == "array_sort":
        if len(unaliased.args) != 1 or unaliased.keywords:
            raise PipelineError("array_sort() in agg() requires one aggregate expression.")
        inner = _parse_aggregate(unaliased.args[0])
        if inner.function not in {"collect_set", "collect_list"}:
            raise PipelineError("array_sort() in agg() supports collect_set() or collect_list().")
        return Aggregate(
            inner.function,
            inner.columns,
            alias or inner.alias,
            inner.expression,
            sort_array=True,
        )
    if function not in AGGREGATES:
        raise PipelineError(f"Unsupported aggregate: {function}")
    expression, nested_alias = _parse_aggregate_expression(node, function)
    alias = alias or nested_alias
    if expression.value == "max_struct":
        struct_fields = tuple(expression.arguments)
        if not struct_fields:
            raise PipelineError("max(struct(...)) needs at least one field.")
        columns = tuple(dict.fromkeys(
            name
            for field in struct_fields
            for name in _expression_column_names(field.expression)
        ))
    elif expression.arguments and expression.arguments[0].kind == "star":
        columns = ("*",)
    else:
        columns = (expression.arguments[0].value,)
    if columns:
        default_column = columns[0]
    elif expression.value == "max_struct":
        default_column = struct_fields[0].name
    else:
        default_column = "*"
    default_alias = (
        "count"
        if columns == ("*",)
        else f"{expression.value}_{default_column}"
    )
    return Aggregate(
        expression.value,
        columns,
        alias or default_alias,
        expression,
        struct_fields=struct_fields if expression.value == "max_struct" else (),
    )


def _parse_projection(node: ast.AST) -> Projection | str:
    node, alias = _unwrap_alias(node)
    if isinstance(node, ast.Constant) and node.value == "*":
        return "*"
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        expression = ColumnExpression("column", node.value)
        return Projection("column", node.value, alias or node.value, expression)
    expression = _parse_over(node)
    if expression.kind == "column":
        return Projection("column", expression.value, alias or expression.value, expression)
    column = (
        expression.arguments[0].value
        if expression.kind == "array_sort" and expression.arguments[0].kind == "column"
        else ""
    )
    return Projection(expression.kind, column, alias or _expression_name(expression), expression)


def _parse_filter(node: ast.AST) -> ColumnExpression:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value, mode="eval").body
        except SyntaxError as error:
            raise PipelineError(f"Invalid filter expression: {error.msg}") from error
        return _parse_string_filter(node)
    return _parse_over(node)


def _expression_name(expression: ColumnExpression) -> str:
    if expression.kind == "column":
        return expression.value
    if expression.kind == "literal":
        return str(expression.value)
    if expression.kind in {"binary", "compare"}:
        left, right = expression.arguments
        return f"({_expression_name(left)} {expression.value} {_expression_name(right)})"
    if expression.kind == "array_sort":
        return f"array_sort({_expression_name(expression.arguments[0])})"
    if expression.kind == "length":
        return f"length({_expression_name(expression.arguments[0])})"
    if expression.kind == "window":
        return expression.value[0]
    if expression.kind == "aggregate":
        column = expression.arguments[0].value if expression.arguments else "*"
        return f"{expression.value}({column})"
    return expression.kind


def _expression_column_names(expression: ColumnExpression) -> tuple[str, ...]:
    names = [expression.value] if expression.kind == "column" else []
    for argument in expression.arguments:
        if isinstance(argument, ColumnExpression):
            names.extend(_expression_column_names(argument))
    return tuple(names)


def _parse_string_filter(node: ast.AST) -> ColumnExpression:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        return ColumnExpression(
            "boolean", "and" if isinstance(node.op, ast.And) else "or",
            tuple(_parse_string_filter(value) for value in node.values),
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return ColumnExpression("unary", "not", (_parse_string_filter(node.operand),))
    if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1:
        operator_name = COMPARISON_OPERATORS.get(type(node.ops[0]))
        if operator_name and isinstance(node.left, ast.Name):
            return ColumnExpression(
                "compare", operator_name,
                (ColumnExpression("column", node.left.id), ColumnExpression("literal", _literal(node.comparators[0]))),
            )
    raise PipelineError("String filters support bare-column comparisons joined with and/or.")


def _call_source(source: str, node: ast.Call) -> str:
    if not isinstance(node.func, ast.Attribute):
        return ast.get_source_segment(source, node) or ""
    encoded = source.encode("utf-8")
    parent = node.func.value
    start = sum(len(line.encode("utf-8")) for line in source.splitlines(keepends=True)[:parent.end_lineno - 1])
    start += parent.end_col_offset
    end = sum(len(line.encode("utf-8")) for line in source.splitlines(keepends=True)[:node.end_lineno - 1])
    end += node.end_col_offset
    invocation = encoded[start:end].decode("utf-8")
    method_position = invocation.find(node.func.attr)
    return invocation[method_position:] if method_position >= 0 else invocation


def _pipeline_from_expression(
    node: ast.AST,
    variables: dict[str, Pipeline] | None = None,
    source: str = "",
) -> Pipeline:
    if isinstance(node, ast.Name):
        return (variables or {}).get(node.id, Pipeline(node.id, ()))
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        raise PipelineError("Expected a dataframe variable followed by supported transformations.")

    parent = _pipeline_from_expression(node.func.value, variables, source)
    method = node.func.attr
    if method not in SUPPORTED_METHODS:
        raise PipelineError(f"Unsupported dataframe transformation: {method}")
    if parent.actions:
        raise PipelineError("A dataframe action cannot be followed by another operation.")
    if parent.operations and parent.operations[-1].name == "groupBy":
        if method not in {"agg", "aggregate", "count"}:
            raise PipelineError("groupBy() must be followed by agg() or count().")
    if method not in {"join", "orderBy", "sort"} and node.keywords:
        raise PipelineError(f"{method}() does not support keyword arguments.")

    if method in {"select", "agg", "aggregate"}:
        if not node.args:
            raise PipelineError(f"{method}() requires at least one expression.")
        arguments = tuple(
            _parse_aggregate(arg) if method in {"agg", "aggregate"} else _parse_projection(arg)
            for arg in node.args
        )
        operation_name = "agg" if method in {"agg", "aggregate"} else "select"
    elif method in {"filter", "where"}:
        if len(node.args) != 1:
            raise PipelineError(f"{method}() requires exactly one condition.")
        arguments = _parse_filter(node.args[0])
        operation_name = "filter"
    elif method == "withColumn":
        if len(node.args) != 2:
            raise PipelineError("withColumn() requires a name and a column expression.")
        arguments = (_column_name(node.args[0]), _parse_over(node.args[1]))
        operation_name = method
    elif method in {"groupBy", "groupby"}:
        if not node.args:
            raise PipelineError("groupBy() requires at least one column.")
        arguments = tuple(_column_name(arg) for arg in node.args)
        operation_name = "groupBy"
    elif method == "join":
        if not node.args or not isinstance(node.args[0], ast.Name):
            raise PipelineError("join() requires another dataframe variable as its first argument.")
        if len(node.args) > 3:
            raise PipelineError("join() accepts at most three positional arguments.")
        right = node.args[0].id
        on_node = node.args[1] if len(node.args) > 1 else None
        how_node = node.args[2] if len(node.args) > 2 else None
        keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
        if len(keywords) != len(node.keywords) or set(keywords) - {"on", "how"}:
            raise PipelineError("join() only supports the on= and how= keyword arguments.")
        on_node = keywords.get("on", on_node)
        how_node = keywords.get("how", how_node)
        if on_node is None:
            raise PipelineError("join() requires on='column' or on=['left_key', 'right_key'].")
        if isinstance(on_node, (ast.List, ast.Tuple)):
            keys = tuple(_column_name(value) for value in on_node.elts)
        else:
            keys = (_column_name(on_node),)
        how = _literal(how_node).lower() if how_node is not None else "inner"
        if how not in {"inner", "left", "right", "full", "outer", "left_outer",
                       "right_outer", "full_outer", "left_semi", "left_anti"}:
            raise PipelineError(f"Unsupported join type: {how}")
        arguments = {"right": right, "keys": keys, "how": how}
        operation_name = "join"
    elif method in {"orderBy", "sort"}:
        if not node.args:
            raise PipelineError(f"{method}() requires at least one sort column.")
        keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
        if set(keywords) - {"ascending"}:
            raise PipelineError(f"{method}() only supports the ascending= keyword.")
        ordering = tuple(_parse_order(arg) for arg in node.args)
        if "ascending" in keywords:
            ascending = _literal(keywords["ascending"])
            flags = ascending if isinstance(ascending, list) else [ascending] * len(ordering)
            if len(flags) != len(ordering) or not all(isinstance(flag, bool) for flag in flags):
                raise PipelineError("ascending must be a bool or a bool for each sort column.")
            ordering = tuple(
                OrderColumn(item.column, not flag, item.nulls_first)
                for item, flag in zip(ordering, flags)
            )
        arguments = ordering
        operation_name = "orderBy"
    elif method == "count" and parent.operations and parent.operations[-1].name == "groupBy":
        expression = ColumnExpression("aggregate", "count", (ColumnExpression("star"),))
        arguments = (Aggregate("count", ("*",), "count", expression),)
        operation_name = "agg"
    else:
        if method in {"count", "collect", "first", "show"} and node.args:
            raise PipelineError(f"{method}() does not take arguments.")
        if method == "take":
            if len(node.args) != 1:
                raise PipelineError("take() requires one non-negative row count.")
            count = _literal(node.args[0])
            if not isinstance(count, int) or count < 0:
                raise PipelineError("take() requires one non-negative row count.")
            arguments = count
        else:
            arguments = None
        operation_name = method

    return Pipeline(
        parent.source_name,
        parent.operations + (Operation(operation_name, arguments, _call_source(source, node)),),
    )


def parse_pipeline(code: str) -> Pipeline:
    """Identify a supported DataFrame chain and its transformations/actions."""
    try:
        module = ast.parse(code)
    except SyntaxError as error:
        raise PipelineError(f"Could not parse Python syntax: {error.msg}") from error

    variables: dict[str, Pipeline] = {}
    last_pipeline: Pipeline | None = None
    for statement in module.body:
        if isinstance(statement, ast.Assign):
            candidate = statement.value
            targets = [target.id for target in statement.targets if isinstance(target, ast.Name)]
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            candidate = statement.value
            targets = [statement.target.id] if isinstance(statement.target, ast.Name) else []
        elif isinstance(statement, ast.Expr):
            candidate = statement.value
            targets = []
        else:
            continue
        try:
            pipeline = _pipeline_from_expression(candidate, variables, code)
        except PipelineError as error:
            methods = SUPPORTED_METHODS | {"sample", "drop", "rename", "distinct", "limit"}
            if str(error).startswith("Unsupported dataframe transformation:") or any(
                isinstance(child, ast.Attribute) and child.attr in methods
                for child in ast.walk(candidate)
            ):
                raise error
            if targets:
                # DataFrame creation/read statements are syntax only. The named input
                # is supplied separately and this expression is never evaluated.
                for target in targets:
                    variables[target] = Pipeline(target, ())
            continue
        if pipeline.operations:
            last_pipeline = pipeline
            for target in targets:
                variables[target] = pipeline
        elif targets:
            for target in targets:
                variables[target] = pipeline

    if last_pipeline is not None:
        if last_pipeline.operations[-1].name == "groupBy":
            raise PipelineError("groupBy() must be followed by agg() or count().")
        return last_pipeline
    raise PipelineError(
        "No supported DataFrame chain found. Use select, filter, withColumn, groupBy, "
        "agg, join, orderBy, or a supported action."
    )
