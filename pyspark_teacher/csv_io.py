"""CSV input helpers with conservative scalar type inference."""

from __future__ import annotations

import csv
import io
import json
from typing import Any


def parse_value(value: str) -> Any:
    stripped = value.strip()
    if stripped == "":
        return None
    if stripped.startswith(("[", "{")):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(parsed, (list, dict)):
                return parsed
    if stripped.lower() in {"true", "false"}:
        return stripped.lower() == "true"
    try:
        return int(stripped)
    except ValueError:
        try:
            return float(stripped)
        except ValueError:
            return value


def read_csv(text: str, *, allow_empty: bool = False) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or any(not name for name in reader.fieldnames):
        raise ValueError("The CSV must include a header row with named columns.")
    rows = [{key: parse_value(value or "") for key, value in row.items()} for row in reader]
    if not rows and not allow_empty:
        raise ValueError("The CSV must include at least one data row.")
    return rows


def rows_to_csv(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows({
        key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
        for key, value in row.items()
    } for row in rows)
    return output.getvalue()
