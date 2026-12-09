# PySpark Visual Teacher

A Streamlit app for understanding a supported subset of PySpark DataFrame code.
The submitted Python is parsed with Python's AST and interpreted by a bounded,
local row-based engine; it is **never executed** and no Spark cluster is used.
The interpreter has explicit Spark-inspired null, grouping, aggregate, join,
and ordering rules rather than relying on pandas defaults.

## Run the app

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Paste a PySpark DataFrame chain into the sidebar, then optionally upload an
input CSV, a second CSV for a join, and an expected output CSV. Without an input
file, the app uses a built-in example. The interactive walkthrough animates
history-backed scenes for each operation, with Play/Pause, Previous/Next,
Replay, playback speed, frame progress, highlighted source code, and an
operation explanation. Previous/Next step through individual frames and cross
transformation boundaries. Grouped rows accumulate by key; collection,
duplicate-removal, struct comparison, and array-sort scenes use values from the
engine's actual before/after DataFrames. The structured history can be
downloaded as JSON, and the final output can be downloaded as CSV. Use
**Export lesson as MP4** to render those same scene frames as an H.264 video.
Resolution, frame duration, playback speed, and quality are configurable; MP4
generation shows progress and the finished video can be downloaded. Videos
include no audio track.

## Supported subset

- Transformations: `select`, `filter`, `where`, `withColumn`, `groupBy`,
  `agg`, `join`, and `orderBy` / `sort`
- Aggregates: `collect_set`, `collect_list`, `count`, `sum`, `max`, `min`, and
  `avg`, including `max(struct(...))`, `array_sort(collect_set/list(...))`, and
  `groupBy(...).count()`
- Column expressions: `col`, `lit`, arithmetic, comparisons, boolean `&` / `|`
  / `~`, `isin`, `between`, `isNull` / `isNotNull`, `array_sort`, and `alias`
- Joins: inner (default), left, right, full/outer, left-semi, and left-anti,
  using a shared `on="key"` (or a list of shared key names)
- Window expressions: `row_number`, `rank`, `dense_rank`, `lag`, `lead`, and
  `count` / `sum` / `max` / `min` / `avg` over `Window.partitionBy(...).orderBy(...)`
- Actions: `count()`, `collect()`, `first()`, `take(n)`, and `show()`

Columns are strings or `col("name")` references. Filters may be expressions
such as `F.col("score") >= 4` or strings such as `"score >= 4"`. `count()` is a
DataFrame action except after `groupBy()`, where it is interpreted as grouped
aggregation.

## Semantics and boundaries

- Spark filter predicates that evaluate to null do not retain the row. Grouping
  collects null keys into one group; `count(column)` excludes nulls while
  `count("*")` includes rows. Sum, average, min, and max ignore null values and
  return null for an all-null input.
- `collect_list` retains duplicates and `collect_set` removes duplicates; both
  omit nulls. Their output order is not guaranteed by Spark. This interpreter
  uses input encounter order for repeatable lessons; use `array_sort` when a
  sorted array is required.
- Array sorting places null elements last. `orderBy` uses Spark's default
  ascending-null-first and descending-null-last ordering. Window aggregates with
  ordering use Spark's default range-through-current-row frame, including peers.
- Equi-join null keys do not match. For display, overlapping non-key columns
  from the right input receive a `_right` suffix (and a numeric suffix if needed).
- Group and join output order is not guaranteed. Expected-output comparison
  ignores row order unless an `orderBy` establishes an order preserved by later operations.
- Window frame customization (`rowsBetween` / `rangeBetween`), arbitrary
  functions, Python control flow, UDFs, file reads in submitted code, and
  unrecognized operations are not supported. They are reported rather than run.
- When a `row_number()` window has no `orderBy`, the interpreter uses input
  encounter order for repeatability; Spark does not guarantee that order.

This is an educational interpreter, not a PySpark runtime. Results are not
claimed to have been produced by Apache Spark; differences outside the described
subset are possible.

## Tests

```bash
python -m unittest discover -s tests
```