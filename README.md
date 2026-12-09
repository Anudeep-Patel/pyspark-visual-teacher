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
downloaded as JSON, and the final output can be downloaded as CSV.

### Export an educational MP4

1. Enter a supported PySpark transformation chain and provide input data (or
   keep the built-in sample). For a join, upload the second input CSV too.
2. Under **Export lesson as MP4**, select a 16:9 resolution (480p, 720p, or
   1080p), the duration of each animation state, playback speed, H.264 quality,
   scene transition duration, and subtitle mode. Embedded selectable subtitles
   are enabled by default; burned-in and clean-video modes are also available.
   Spoken narration is optional and disabled by default. When enabled, choose
   English, Telugu, or Hindi, a curated explanation style and matching voice,
   plus a speech rate.
3. Select **Generate MP4** and follow the progress indicator. The exported
   video contains an introductory title, the existing history-backed
   `AnimationScene` frames, transitions between scenes, and a final DataFrame
   summary. DataFrame tables show row counts, visible column names and values;
   larger tables indicate how many rows/columns are omitted from the slide.
   Active transformation source lines use syntax colors and a highlighted
   operation.
4. Download the MP4 and its accompanying SRT subtitles separately. Subtitle
   cues are concise, limited to two lines, and timed within their scene.
   Both downloads are available after rendering; changing lesson data or
   export settings requires generating a new video.

MP4 is H.264 with `yuv420p` pixel format for broad desktop/mobile player
compatibility. Rendering is streamed frame-by-frame to limit memory use, and
temporary files are removed when rendering fails. Narration-enabled exports
contain speech for supported curated scene explanations; other scenes remain
silent. When speech outlasts a scene's animation, the final animation frame is
held until the narration finishes. Narration remains opt-in, so exports without
it retain the existing video-only behavior. Playback speed changes the duration
of animation states and transitions; the rendered duration also includes the
title and summary cards.

## Narration architecture (Phases 5.1–5.4)

`pyspark_teacher.narration` defines provider-neutral speech requests, narration
segments, caption cues, and a shared `NarrationTimeline`. `build_narration_timeline`
associates segments with stable scene identifiers without changing
`AnimationScene` or creating another animation engine. Segment audio paths are
optional so the timeline can be planned before synthesis. Caption times are
relative to their segment; `NarratedScene.caption_cues()` resolves them to
timeline times.

For MP4 export, the timeline planner sets each scene duration to the longer of
its animation duration and its measured narration track, then places the next
scene after that duration and its transition. The MP4 renderer continues to
consume the existing `AnimationScene` frames and holds the last frame when
speech runs longer. Interactive browser playback is not narrated and retains
its existing timing. Existing subtitle modes and SRT downloads remain
available; subtitles are not replaced with the narration text.

The async `SpeechProvider` protocol accepts a `SpeechRequest` with voice, rate,
and pitch settings and writes audio to a caller-provided path.
`pyspark_teacher.edge_tts_provider.EdgeTTSProvider` implements this contract
with the `edge-tts` package and generates MP3 audio. Configure a compatible Edge
voice in the request for English (`en-*`), Telugu (`te-IN`), or Hindi
(`hi-IN`). MP3 duration is measured by decoding audio samples with the bundled
FFmpeg executable. The adapter writes to a temporary file and only publishes
the requested output file after synthesis completes successfully.

Edge TTS uses an online Microsoft speech service and requires internet access.
The `edge-tts` Python package is licensed under GPL-3.0; review that license
and the service terms when adopting the dependency. No claims are made here
about commercial usage rights. Connectivity and service interruptions raise
`SpeechProviderUnavailable`; other synthesis failures raise
`SpeechProviderError`. Narration content should explain the current visual
state (group membership, duplicate elimination, array sorting, or struct
comparisons) and avoid repeating intro, transformation-summary, and
final-summary text. Only the supplied narration text should be sent to the
speech service; do not send PySpark code, DataFrame contents, or user sample
data.

`pyspark_teacher.explanations` adds curated deterministic templates for
animation events. `ExplanationSettings` keeps locale (`en-US`, `te-IN`, or
`hi-IN`) independent from style (`native`, `conversational`, or `technical`);
an omitted style defaults to `native`. The generator does not invoke TTS or
translate arbitrary text. Its returned text and locale/style metadata can be
stored in the existing `NarrationSegment` with
`narration_segment_for_explanation`. Technical templates preserve PySpark
function names and code. These are authored sample templates, not an evaluation
of AI translation quality. Only curated explanation text is sent to Edge TTS;
user code and DataFrame/sample contents are not. Narration is currently limited
to scenes with a matching curated explanation; extending event coverage
requires reviewed, deterministic templates.

## Supported subset

- Transformations: `select`, `filter`, `where`, `withColumn`, `groupBy`,
  `agg`, `join`, and `orderBy` / `sort`
- Aggregates: `collect_set`, `collect_list`, `count`, `sum`, `max`, `min`, and
  `avg`, including `max(struct(...))` with supported column expressions,
  `array_sort(collect_set/list(...))`, and `groupBy(...).count()`
- Column expressions: `col`, `lit`, arithmetic, comparisons, boolean `&` / `|`
  / `~`, `isin`, `between`, `isNull` / `isNotNull`, `array_sort`, and `alias`
- Scalar functions: `length` on string and binary columns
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
- Struct values used by `max(struct(...))` are compared lexicographically by
  field; null fields sort below non-null fields, and later fields break ties.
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