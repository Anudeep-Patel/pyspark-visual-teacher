"""Streamlit interface for safely visualizing a supported PySpark subset."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import streamlit as st

from pyspark_teacher.animation import AnimationScene, build_scene, purpose_for
from pyspark_teacher.csv_io import read_csv, rows_to_csv
from pyspark_teacher.edge_tts_provider import EdgeTTSProvider
from pyspark_teacher.engine import ExecutionResult, execute_pipeline
from pyspark_teacher.explanations import (
    ExplanationLanguage,
    ExplanationStyle,
    ExplanationTopic,
    generate_explanation,
    generate_milestone_explanation,
)
from pyspark_teacher.narration import (
    CaptionCue,
    NarrationSegment,
    NarrationTimeline,
    SpeechProviderError,
    SpeechRequest,
    build_narration_timeline,
)
from pyspark_teacher.parser import Operation, Pipeline, PipelineError, parse_pipeline
from pyspark_teacher.renderer import (
    dataframe_change_summary,
    render_operation_code,
    render_scene,
)
from pyspark_teacher.video_renderer import (
    VIDEO_FPS,
    VideoConfig,
    VideoRenderError,
    animation_frame_repeat_counts,
    measure_audio_duration,
    render_video,
)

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


def _build_scenes(result: ExecutionResult, pipeline: Pipeline) -> list[AnimationScene]:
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
    return scenes


def _render_walkthrough(result: ExecutionResult, pipeline: Pipeline) -> None:
    if not result.steps:
        st.info("The parsed pipeline has no transformations.")
        return
    signature = hashlib.sha256(
        json.dumps(result.history, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    scenes = _build_scenes(result, pipeline)

    _render_player(scenes, pipeline.operations, signature)


def _expression_kinds(expression: Any) -> set[str]:
    if expression is None:
        return set()
    kind = getattr(expression, "kind", None)
    kinds = {kind} if isinstance(kind, str) else set()
    for argument in getattr(expression, "arguments", ()):
        kinds.update(_expression_kinds(argument))
    return kinds


def _scene_expression_kinds(scene: AnimationScene) -> set[str]:
    parameters = scene.parameters
    if scene.operation == "withColumn" and isinstance(parameters, (tuple, list)):
        expressions = parameters[1:2]
    elif scene.operation == "select":
        expressions = tuple(getattr(item, "expression", None) for item in parameters or ())
    else:
        expressions = ()
    return set().union(*(_expression_kinds(item) for item in expressions)) if expressions else set()


def _narration_milestones(
    scene: AnimationScene,
    *,
    windowed: bool,
    array_sort: bool,
    max_milestone_spacing_frames: int = 3,
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    by_frame: dict[int, list[str]] = {}

    def add(frame_index: int | None, milestone: str) -> None:
        if frame_index is None:
            return
        milestones = by_frame.setdefault(frame_index, [])
        if milestone not in milestones:
            milestones.append(milestone)

    def indices(phase: str) -> list[int]:
        return [index for index, frame in enumerate(scene.frames) if frame.phase == phase]

    def first(phase: str, milestone: str) -> None:
        matches = indices(phase)
        add(matches[0] if matches else None, milestone)

    def last(phase: str, milestone: str) -> None:
        matches = indices(phase)
        add(matches[-1] if matches else None, milestone)

    def sampled(phase: str, first_milestone: str, progress_prefix: str) -> None:
        matches = indices(phase)
        if not matches:
            return
        sample_indices = matches[::max(1, max_milestone_spacing_frames)]
        if sample_indices[-1] != matches[-1]:
            sample_indices.append(matches[-1])
        progress_index = 0
        for sample_index, frame_index in enumerate(sample_indices):
            if sample_index == 0:
                add(frame_index, first_milestone)
            else:
                progress_index += 1
                add(frame_index, f"{progress_prefix}_{(progress_index - 1) % 2 + 1}")

    if windowed:
        first("Partitioning", "window_partition")
        first("Partition and order", "window_order")
        value_indices = [
            index for index, frame in enumerate(scene.frames)
            if frame.phase.endswith(" value")
        ]
        if value_indices:
            sample_indices = value_indices[::max(1, max_milestone_spacing_frames)]
            if sample_indices[-1] != value_indices[-1]:
                sample_indices.append(value_indices[-1])
            for sample_index, frame_index in enumerate(sample_indices):
                add(
                    frame_index,
                    "window_value" if sample_index == 0
                    else f"window_value_progress_{(sample_index - 1) % 2 + 1}",
                )
            add(value_indices[-1], "window_result")
    elif scene.operation == "filter":
        first("Ready", "filter_check")
        sampled("Matches", "filter_keep", "filter_keep_progress")
        sampled("Discarded", "filter_drop", "filter_drop_progress")
        add(len(scene.frames) - 1, "result")
    elif scene.operation == "groupBy":
        first("Ready", "group_purpose")
        sampled("Grouping rows", "group_rows", "group_progress")
        last("Grouping rows", "group_result")
    elif scene.operation == "agg":
        first("Ready", "agg_purpose")
        sampled("Collecting values", "agg_collect", "agg_collect_progress")
        sampled("Duplicate removed", "agg_duplicate", "agg_duplicate_progress")
        sampled("Collected array", "agg_array", "agg_array_progress")
        sampled("Comparing structs", "agg_compare", "agg_compare_progress")
        sampled("Selected maximum struct", "agg_maximum", "agg_maximum_progress")
        sampled("Combining values", "agg_values", "agg_values_progress")
        if array_sort:
            sampled("Sorting array elements", "select_sort", "select_sort_progress")
        add(len(scene.frames) - 1, "result")
    elif scene.operation == "join":
        first("Ready", "join_purpose")
        sampled("Key match", "join_match", "join_match_progress")
        sampled("No matching key", "join_unmatched", "join_unmatched_progress")
        add(len(scene.frames) - 1, "join_result")
    elif scene.operation == "orderBy":
        first("Ready", "order_purpose")
        sampled("Ordering rows", "order_rows", "order_progress")
        last("Ordering rows", "order_result")
    elif scene.operation == "select":
        if array_sort:
            first("Ready", "select_project")
            sampled("Sorting array elements", "select_sort", "select_sort_progress")
            last("Sorting array elements", "select_result")
        else:
            first("Selected DataFrame", "select_project")
            last("Selected DataFrame", "select_result")
    elif scene.operation == "withColumn":
        first("Ready", "with_column_start")
        sampled("Updating record", "with_column_change", "with_column_progress")
        last("Updating record", "with_column_result")
    elif scene.operation in {"count", "collect", "first", "take", "show"}:
        add(0, "action")
    else:
        add(0, "fallback")
        add(len(scene.frames) - 1, "result")

    if not by_frame:
        add(0, "fallback")
    return tuple(
        (frame_index, tuple(milestones))
        for frame_index, milestones in sorted(by_frame.items())
    )


def _curated_text_for_milestones(
    scene: AnimationScene,
    language: ExplanationLanguage | str,
    style: ExplanationStyle | str,
    expression_kinds: set[str],
    array_sort: bool,
) -> dict[str, str]:
    curated: dict[str, str] = {}
    if scene.operation == "groupBy":
        columns = scene.parameters if isinstance(scene.parameters, (tuple, list)) else ()
        if "player_id" in columns:
            curated["group_rows"] = generate_explanation(
                ExplanationTopic.GROUP_ROWS,
                language=language,
                style=style,
            )
    if scene.operation == "agg":
        aggregates = (
            scene.parameters.get("aggregates", ())
            if isinstance(scene.parameters, dict)
            else scene.parameters or ()
        )
        functions = {getattr(aggregate, "function", "") for aggregate in aggregates}
        if "max_struct" in functions and functions <= {"max_struct"}:
            curated["agg_compare"] = generate_explanation(
                ExplanationTopic.COMPARE_STRUCTS,
                language=language,
                style=style,
            )
            curated["agg_maximum"] = generate_explanation(
                ExplanationTopic.SELECT_MAXIMUM,
                language=language,
                style=style,
            )
        collect_columns = {
            column
            for aggregate in aggregates
            if getattr(aggregate, "function", None) == "collect_set"
            for column in getattr(aggregate, "columns", ())
        }
        if collect_columns & {"name", "names", "player_name"}:
            curated["agg_duplicate"] = generate_explanation(
                ExplanationTopic.REMOVE_DUPLICATES,
                language=language,
                style=style,
            )
            if array_sort:
                curated["agg_array"] = generate_explanation(
                    ExplanationTopic.COLLECT_UNIQUE_NAMES,
                    language=language,
                    style=style,
                )
    if scene.operation == "select":
        if array_sort and expression_kinds:
            curated_text = generate_explanation(
                ExplanationTopic.SORT_NAMES,
                language=language,
                style=style,
            )
            curated["select_sort"] = (
                curated_text
                if "array_sort()" in curated_text
                else f"array_sort(): {curated_text}"
            )
        elif not expression_kinds:
            curated["select_project"] = generate_explanation(
                ExplanationTopic.PROJECT_RESULT,
                language=language,
                style=style,
            )
    return curated


def _narration_segments_for_scenes(
    scenes: list[AnimationScene],
    language: ExplanationLanguage | str,
    style: ExplanationStyle | str,
    config: VideoConfig = VideoConfig(),
) -> tuple[
    tuple[str, ...],
    dict[str, tuple[tuple[int, NarrationSegment], ...]],
]:
    scene_ids = tuple(
        f"scene-{index:04d}-{scene.operation}"
        for index, scene in enumerate(scenes)
    )
    narration_by_scene: dict[str, tuple[tuple[int, NarrationSegment], ...]] = {}
    for scene_index, (scene_id, scene) in enumerate(zip(scene_ids, scenes)):
        parameters = scene.parameters
        aggregates = (
            parameters.get("aggregates", ())
            if isinstance(parameters, dict)
            else parameters or ()
        ) if scene.operation == "agg" else ()
        aggregate_functions = tuple(
            dict.fromkeys(
                getattr(aggregate, "function", "")
                for aggregate in aggregates
                if getattr(aggregate, "function", "")
            )
        )
        expression_kinds = _scene_expression_kinds(scene)
        array_sort = "array_sort" in expression_kinds or any(
            getattr(aggregate, "sort_array", False) for aggregate in aggregates
        )
        windowed = "window" in expression_kinds
        milestone_texts = _curated_text_for_milestones(
            scene,
            language,
            style,
            expression_kinds,
            array_sort,
        )
        subtitle_milestone_texts = (
            milestone_texts
            if ExplanationLanguage(language) == ExplanationLanguage.ENGLISH
            else _curated_text_for_milestones(
                scene,
                ExplanationLanguage.ENGLISH,
                style,
                expression_kinds,
                array_sort,
            )
        )
        milestones = _narration_milestones(
            scene,
            windowed=windowed,
            array_sort=array_sort,
            max_milestone_spacing_frames=max(
                1,
                math.floor(3 * VIDEO_FPS / config.repeated_frames),
            ),
        )
        entries = []
        for milestone_index, (frame_index, event_names) in enumerate(milestones):
            text = generate_milestone_explanation(
                event_names,
                aggregate_functions=aggregate_functions + (("array_sort",) if array_sort else ()),
                milestone_texts=milestone_texts,
                include_input=scene_index == 0 and milestone_index == 0,
                include_transition=scene_index > 0 and milestone_index == 0,
                include_final=(
                    scene_index == len(scenes) - 1
                    and milestone_index == len(milestones) - 1
                ),
                language=language,
                style=style,
            )
            subtitle_text = (
                text
                if ExplanationLanguage(language) == ExplanationLanguage.ENGLISH
                else generate_milestone_explanation(
                    event_names,
                    aggregate_functions=aggregate_functions + (("array_sort",) if array_sort else ()),
                    milestone_texts=subtitle_milestone_texts,
                    include_input=scene_index == 0 and milestone_index == 0,
                    include_transition=scene_index > 0 and milestone_index == 0,
                    include_final=(
                        scene_index == len(scenes) - 1
                        and milestone_index == len(milestones) - 1
                    ),
                    language=ExplanationLanguage.ENGLISH,
                    style=style,
                )
            )
            entries.append((
                frame_index,
                NarrationSegment(
                    text=text,
                    expected_duration_seconds=1,
                    captions=(CaptionCue(subtitle_text, 0, 1),),
                    language=ExplanationLanguage(language).value,
                    explanation_style=ExplanationStyle(style).value,
                ),
            ))
        narration_by_scene[scene_id] = tuple(entries)
    return scene_ids, narration_by_scene


async def _prepare_narration_timeline(
    scenes: list[AnimationScene],
    *,
    config: VideoConfig,
    language: ExplanationLanguage | str,
    style: ExplanationStyle | str,
    voice: str,
    rate: str,
    transition_duration_seconds: float,
    output_directory: Path,
) -> NarrationTimeline:
    scene_ids, segment_targets = _narration_segments_for_scenes(
        scenes, language, style, config
    )
    provider = EdgeTTSProvider()
    measured_segments: dict[str, list[tuple[int, NarrationSegment]]] = {}
    audio_durations: dict[str, dict[int, float]] = {}
    for scene_index, scene_id in enumerate(scene_ids):
        for segment_index, (frame_index, segment) in enumerate(
            segment_targets.get(scene_id, ())
        ):
            audio_path = output_directory / (
                f"narration-{scene_index:04d}-{segment_index:04d}.mp3"
            )
            await provider.synthesize(
                SpeechRequest(segment.text, voice=voice, rate=rate),
                audio_path,
            )
            measured_duration = measure_audio_duration(audio_path)
            measured_segments.setdefault(scene_id, []).append(
                (
                    frame_index,
                    replace(
                        segment,
                        expected_duration_seconds=measured_duration,
                        captions=(
                            CaptionCue(
                                segment.captions[0].text,
                                0,
                                measured_duration,
                            ),
                        ),
                        audio_file=audio_path,
                    ),
                )
            )
            audio_durations.setdefault(scene_id, {})[frame_index] = measured_duration

    narration_by_scene = {}
    animation_durations = []
    for scene_id, scene in zip(scene_ids, scenes):
        frame_repeats = animation_frame_repeat_counts(
            scene,
            config,
            audio_duration_by_frame=audio_durations.get(scene_id),
        )
        animation_durations.append(sum(frame_repeats) / VIDEO_FPS)
        frame_starts = []
        cursor = 0
        for repeat_count in frame_repeats:
            frame_starts.append(cursor / VIDEO_FPS)
            cursor += repeat_count
        narration_by_scene[scene_id] = tuple(
            replace(segment, start_offset_seconds=frame_starts[frame_index])
            for frame_index, segment in measured_segments.get(scene_id, ())
        )
    return build_narration_timeline(
        scene_ids,
        animation_durations,
        narration_by_scene,
        transition_duration_seconds=transition_duration_seconds,
    )


def _render_video_export(
    scenes: list[AnimationScene],
    source_code: str,
    title: str,
    signature: str,
    final_dataframe: tuple[dict[str, Any], ...],
) -> None:
    if not scenes:
        return
    st.subheader("Export lesson as MP4")
    narration_enabled = st.checkbox("Include spoken narration", value=False)
    resolutions = {
        "480p · 854 × 480": (854, 480),
        "720p · 1280 × 720": (1280, 720),
        "1080p · 1920 × 1080": (1920, 1080),
    }
    controls = st.columns(5)
    resolution = controls[0].selectbox("Resolution", tuple(resolutions), index=1)
    frame_duration = controls[1].select_slider(
        "Frame duration",
        options=(0.5, 0.75, 1.0, 1.5, 2.0),
        value=1.0,
        format_func=lambda value: f"{value:g} s",
    )
    playback_speed = controls[2].selectbox(
        "Playback speed",
        options=(0.5, 1.0, 1.5, 2.0),
        index=1,
        format_func=lambda value: f"{value:g}×",
    )
    quality = controls[3].selectbox(
        "Video quality",
        options=(18, 23, 28),
        index=1,
        format_func=lambda value: {
            18: "High",
            23: "Balanced",
            28: "Smaller file",
        }[value],
    )
    transition_duration = controls[4].select_slider(
        "Scene transition",
        options=(0.0, 0.25, 0.35, 0.5, 0.75),
        value=0.5,
        format_func=lambda value: "Off" if value == 0 else f"{value:g} s",
    )
    subtitle_modes = {
        "Embedded selectable subtitles": "embedded",
        "Burned-in subtitles": "burned_in",
        "No subtitles": "none",
    }
    subtitle_mode = st.selectbox(
        "Subtitle mode",
        options=tuple(subtitle_modes),
        index=0,
    )
    narration_language = ExplanationLanguage.ENGLISH
    narration_style = ExplanationStyle.NATIVE
    narration_voice = "en-US-AriaNeural"
    narration_rate = "+0%"
    if narration_enabled:
        narration_options = st.columns(4)
        language_labels = {
            "English": ExplanationLanguage.ENGLISH,
            "Telugu": ExplanationLanguage.TELUGU,
            "Hindi": ExplanationLanguage.HINDI,
        }
        selected_language = narration_options[0].selectbox(
            "Narration language", tuple(language_labels)
        )
        narration_language = language_labels[selected_language]
        narration_style = ExplanationStyle(
            narration_options[1].selectbox(
                "Explanation style",
                tuple(style.value.title() for style in ExplanationStyle),
                index=0,
            ).lower()
        )
        voices = {
            ExplanationLanguage.ENGLISH: (
                "en-US-AriaNeural",
                "en-US-GuyNeural",
            ),
            ExplanationLanguage.TELUGU: (
                "te-IN-ShrutiNeural",
                "te-IN-MohanNeural",
            ),
            ExplanationLanguage.HINDI: (
                "hi-IN-SwaraNeural",
                "hi-IN-MadhurNeural",
            ),
        }
        narration_voice = narration_options[2].selectbox(
            "Narration voice", voices[narration_language]
        )
        narration_rate = narration_options[3].select_slider(
            "Speech rate",
            options=("-15%", "-10%", "+0%", "+10%", "+15%"),
            value="+0%",
        )
    config = VideoConfig(
        resolution=resolutions[resolution],
        frame_duration=frame_duration,
        playback_speed=playback_speed,
        quality=quality,
        transition_duration=transition_duration,
        subtitle_mode=subtitle_modes[subtitle_mode],
    )
    video_signature = hashlib.sha256(
        (
            f"{signature}:{source_code}:{config}:{narration_enabled}:"
            f"{narration_language}:{narration_style}:{narration_voice}:{narration_rate}"
        ).encode("utf-8")
    ).hexdigest()[:16]
    saved_video = st.session_state.get("video_export")
    if isinstance(saved_video, dict) and saved_video.get("signature") != video_signature:
        st.session_state.pop("video_export", None)
        saved_video = None

    if st.button("Generate MP4", key=f"generate_video_{video_signature}"):
        progress = st.progress(0.0, text="Preparing video renderer...")
        try:
            with tempfile.TemporaryDirectory(prefix="pyspark-visual-teacher-") as directory:
                output_directory = Path(directory)
                output_path = output_directory / "lesson.mp4"
                narration_timeline = None
                if narration_enabled:
                    progress.progress(0.0, text="Synthesizing narration...")
                    narration_timeline = asyncio.run(
                        _prepare_narration_timeline(
                            scenes,
                            config=config,
                            language=narration_language,
                            style=narration_style,
                            voice=narration_voice,
                            rate=narration_rate,
                            transition_duration_seconds=(
                                config.transition_frame_count / VIDEO_FPS
                            ),
                            output_directory=output_directory,
                        )
                    )
                    if not any(
                        scene.segments for scene in narration_timeline.scenes
                    ):
                        narration_timeline = None
                        st.info(
                            "No curated narration is available for these "
                            "transformations; exporting without spoken audio."
                        )
                result = render_video(
                    scenes,
                    output_path,
                    title=title,
                    source_code=source_code,
                    config=config,
                    final_dataframe=final_dataframe,
                    narration_timeline=narration_timeline,
                    progress_callback=lambda completed, total: progress.progress(
                        completed / total,
                        text=f"Rendering animation frame {completed} of {total}...",
                    ),
                )
                if output_path.stat().st_size > 200 * 1024 * 1024:
                    raise VideoRenderError(
                        "The video exceeds the 200 MB download limit. "
                        "Choose a lower resolution or shorter frame duration."
                    )
                video_bytes = output_path.read_bytes()
                subtitle_bytes = result.subtitle_path.read_bytes()
            saved_video = {
                "signature": video_signature,
                "data": video_bytes,
                "subtitles": subtitle_bytes,
                "duration": result.duration_seconds,
            }
            st.session_state.video_export = saved_video
            st.success(
                f"MP4 ready · {result.duration_seconds:.1f} seconds · "
                f"{len(video_bytes) / (1024 * 1024):.1f} MB. "
                + (
                    "Spoken narration is included. "
                    if narration_timeline is not None
                    else "No audio track is included. "
                )
                + "The SRT file is available separately."
            )
        except SpeechProviderError as error:
            st.session_state.pop("video_export", None)
            saved_video = None
            st.error(f"Narration synthesis failed: {error}")
        except (OSError, VideoRenderError) as error:
            st.error(f"Video rendering failed: {error}")

    if isinstance(saved_video, dict) and saved_video.get("signature") == video_signature:
        _render_video_download(saved_video["data"], video_signature)
        _render_subtitle_download(saved_video["subtitles"], video_signature)


def _render_video_download(video_bytes: bytes, signature: str) -> None:
    st.download_button(
        "Download MP4",
        data=video_bytes,
        file_name="pyspark-visual-lesson.mp4",
        mime="video/mp4",
        key=f"download_video_{signature}",
    )


def _render_subtitle_download(subtitle_bytes: bytes, signature: str) -> None:
    st.download_button(
        "Download subtitles (SRT)",
        data=subtitle_bytes,
        file_name="pyspark-visual-lesson.srt",
        mime="application/x-subrip",
        key=f"download_subtitles_{signature}",
    )


def _update_player(action: str, signature: str, frame_counts: tuple[int, ...]) -> None:
    state = st.session_state.get("visual_player")
    if not isinstance(state, dict) or state.get("signature") != signature:
        return
    scene_index = state["scene"]
    if action == "previous":
        if state["frame"] > 0:
            state["frame"] -= 1
        elif scene_index > 0:
            state["scene"] -= 1
            state["frame"] = frame_counts[state["scene"]] - 1
        state["playing"] = False
    elif action == "next":
        if state["frame"] + 1 < frame_counts[scene_index]:
            state["frame"] += 1
        elif scene_index + 1 < len(frame_counts):
            state["scene"] += 1
            state["frame"] = 0
        state["playing"] = False
    elif action == "toggle":
        state["playing"] = not state["playing"]
        state["last_advance"] = time.monotonic()
    elif action == "replay":
        state.update(scene=0, frame=0, playing=True, last_advance=time.monotonic())
    else:
        raise ValueError(f"Unknown animation player action: {action}")
    st.rerun(scope="app")


def _player_refresh_interval(state: Any, signature: str) -> float | None:
    if (
        isinstance(state, dict)
        and state.get("signature") == signature
        and state.get("playing") is True
    ):
        return 0.2
    return None


def _render_player(
    scenes: list[AnimationScene],
    operations: tuple[Operation, ...],
    signature: str,
) -> None:
    state = st.session_state.get("visual_player")
    player_fragment = st.fragment(
        run_every=_player_refresh_interval(state, signature)
    )(_render_player_fragment)
    player_fragment(scenes, operations, signature)


def _render_player_fragment(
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
    at_start = scene_index == 0 and state["frame"] == 0
    at_end = scene_index == len(scenes) - 1 and state["frame"] == len(scene.frames) - 1
    frame_counts = tuple(len(item.frames) for item in scenes)

    controls = st.columns([1, 1, 1, 1, 1, 1.3])
    controls[0].button(
        "← Previous",
        disabled=at_start,
        use_container_width=True,
        on_click=_update_player,
        args=("previous", signature, frame_counts),
    )
    controls[1].button(
        "⏸ Pause" if state["playing"] else "▶ Play",
        use_container_width=True,
        on_click=_update_player,
        args=("toggle", signature, frame_counts),
    )
    controls[2].button(
        "Next →",
        disabled=at_end,
        use_container_width=True,
        on_click=_update_player,
        args=("next", signature, frame_counts),
    )
    controls[3].button(
        "↺ Replay",
        use_container_width=True,
        on_click=_update_player,
        args=("replay", signature, frame_counts),
    )
    speed = controls[4].selectbox(
        "Speed",
        options=(0.5, 1.0, 1.5, 2.0),
        index=1,
        format_func=lambda value: f"{value:g}×",
        label_visibility="collapsed",
        key=f"visual_speed_{signature}",
    )
    controls[5].caption(
        f"Step {state['scene'] + 1} / {len(scenes)} · "
        f"Frame {state['frame'] + 1} / {len(scenes[state['scene']].frames)}"
    )

    if state["playing"] and time.monotonic() - state["last_advance"] >= 0.8 / speed:
        if state["frame"] + 1 < len(scene.frames):
            state["frame"] += 1
        elif state["scene"] + 1 < len(scenes):
            state["scene"] += 1
            state["frame"] = 0
        else:
            state["playing"] = False
        state["last_advance"] = time.monotonic()
        if not state["playing"]:
            st.session_state.visual_player = state
            st.rerun(scope="app")

    scene_index = state["scene"]
    scene = scenes[scene_index]
    frame_index = state["frame"]
    code_column, explanation_column = st.columns([1, 1.4])
    with code_column:
        st.caption("Transformation code")
        render_operation_code(
            tuple(operation.source_code or operation.name for operation in operations),
            scene_index,
        )
    with explanation_column:
        st.caption("Why it is used")
        st.write(purpose_for(scene.operation))
        st.caption("What changes in the DataFrame")
        st.write(dataframe_change_summary(scene))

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
    render_scene(scene, frame_index)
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
        _render_video_export(
            _build_scenes(result, pipeline),
            code,
            f"{pipeline.source_name} · PySpark visual lesson",
            hashlib.sha256(
                json.dumps(result.history, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()[:16],
            result.rows,
        )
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
