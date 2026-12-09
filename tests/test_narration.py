import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from edge_tts.exceptions import NoAudioReceived

from app import (
    DEFAULT_CODE,
    SAMPLE_ROWS,
    _build_scenes,
    _narration_segments_for_scenes,
    _prepare_narration_timeline,
)
from pyspark_teacher.animation import build_scene
from pyspark_teacher.engine import execute_pipeline
from pyspark_teacher.explanations import (
    ExplanationLanguage,
    ExplanationSettings,
    ExplanationStyle,
    ExplanationTopic,
    generate_explanation,
    narration_segment_for_explanation,
)
from pyspark_teacher.narration import (
    CaptionCue,
    NarrationSegment,
    SpeechRequest,
    SpeechProviderError,
    SpeechProviderUnavailable,
    build_narration_timeline,
)
from pyspark_teacher.edge_tts_provider import EdgeTTSProvider
from pyspark_teacher.video_renderer import VIDEO_FPS, VideoConfig, _subtitle_cues
from pyspark_teacher.parser import parse_pipeline


class NarrationTimelineTests(unittest.TestCase):
    def test_speech_extends_scene_and_timeline_carries_captions_and_pauses(self):
        segments = (
            NarrationSegment(
                text="Rows are grouped by player id.",
                expected_duration_seconds=1,
                captions=(CaptionCue("Grouped by player id.", 0.1, 0.9),),
                audio_file=Path("/tmp/grouping.mp3"),
                pause_after_seconds=0.5,
            ),
            NarrationSegment(
                text="The group keeps each player's unique names.",
                expected_duration_seconds=2.5,
                captions=(
                    CaptionCue("Collecting each player's unique names.", 0, 2.2),
                ),
                start_offset_seconds=1.5,
                pause_after_seconds=0.25,
            ),
        )
        timeline = build_narration_timeline(
            ("group-by", "collect-set"),
            (2, 3),
            {"group-by": segments},
            transition_duration_seconds=0.4,
        )

        first_scene, second_scene = timeline.scenes
        self.assertEqual(first_scene.scene_id, "group-by")
        self.assertEqual(first_scene.start_seconds, 0)
        self.assertEqual(first_scene.animation_duration_seconds, 2)
        self.assertEqual(first_scene.narration_duration_seconds, 4)
        self.assertEqual(first_scene.duration_seconds, 4)
        self.assertEqual(first_scene.transition_after_seconds, 0.4)
        self.assertEqual(second_scene.start_seconds, 4.4)
        self.assertEqual(second_scene.duration_seconds, 3)
        self.assertEqual(second_scene.transition_after_seconds, 0)
        self.assertEqual(timeline.duration_seconds, 7.4)
        self.assertEqual(len(first_scene.caption_cues()), 2)
        self.assertEqual(
            [
                (cue.scene_id, cue.text, cue.start_seconds, cue.end_seconds)
                for cue in first_scene.caption_cues()
            ],
            [
                ("group-by", "Grouped by player id.", 0.1, 0.9),
                ("group-by", "Collecting each player's unique names.", 1.5, 3.7),
            ],
        )
        self.assertEqual(segments[0].audio_file, Path("/tmp/grouping.mp3"))

    def test_short_narration_does_not_shorten_animation_and_empty_track_is_valid(self):
        narration = NarrationSegment(
            text="Sort names alphabetically.",
            expected_duration_seconds=0.8,
            captions=(CaptionCue("Sort the names.", 0, 0.8),),
        )
        timeline = build_narration_timeline(
            ("sort", "summary"),
            (2.5, 1),
            {"sort": (narration,)},
            transition_duration_seconds=0.25,
        )
        self.assertEqual(timeline.scenes[0].duration_seconds, 2.5)
        self.assertEqual(timeline.scenes[1].start_seconds, 2.75)
        self.assertEqual(timeline.scenes[1].segments, ())
        self.assertEqual(timeline.duration_seconds, 3.75)
        self.assertEqual(build_narration_timeline((), (), {}).duration_seconds, 0)

    def test_timeline_rejects_invalid_or_unassociated_segments(self):
        segment = NarrationSegment(
            text="Explain the current step.",
            expected_duration_seconds=1,
            captions=(CaptionCue("Current step.", 0, 1),),
        )
        with self.assertRaisesRegex(ValueError, "cannot overlap"):
            build_narration_timeline(
                ("scene",),
                (3,),
                {
                    "scene": (
                        segment,
                        NarrationSegment(
                            text="Continue the explanation.",
                            expected_duration_seconds=1,
                            captions=(),
                            start_offset_seconds=0.5,
                        ),
                    )
                },
            )
        with self.assertRaisesRegex(ValueError, "unknown scene id"):
            build_narration_timeline(("scene",), (1,), {"missing": (segment,)})
        with self.assertRaisesRegex(ValueError, "Caption timing"):
            NarrationSegment(
                text="A brief line.",
                expected_duration_seconds=0.5,
                captions=(CaptionCue("Too long.", 0, 0.75),),
            )

    def test_speech_request_carries_provider_voice_rate_and_pitch_settings(self):
        request = SpeechRequest(
            "Explain the grouping step.",
            voice="en-US-GuyNeural",
            rate="+10%",
            pitch="-2Hz",
        )
        self.assertEqual(request.voice, "en-US-GuyNeural")
        self.assertEqual(request.rate, "+10%")
        self.assertEqual(request.pitch, "-2Hz")
        with self.assertRaisesRegex(ValueError, "voice cannot be empty"):
            SpeechRequest("Hello", voice=" ")


class EdgeTTSProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_synthesizes_mp3_with_request_voice_rate_and_pitch(self):
        request = SpeechRequest(
            "తెలుగు narration",
            voice="te-IN-ShrutiNeural",
            rate="+10%",
            pitch="-2Hz",
        )
        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "nested" / "narration.mp3"

            class FakeCommunicate:
                def __init__(self, text, voice, *, rate, pitch):
                    self.arguments = (text, voice, rate, pitch)

                async def save(self, path):
                    Path(path).write_bytes(b"mock mp3 data")

            with patch(
                "pyspark_teacher.edge_tts_provider.edge_tts.Communicate",
                side_effect=FakeCommunicate,
            ) as communicate:
                result = await EdgeTTSProvider().synthesize(request, output_path)

            self.assertEqual(result, output_path)
            self.assertEqual(output_path.read_bytes(), b"mock mp3 data")
            self.assertEqual(
                communicate.call_args.args,
                ("తెలుగు narration", "te-IN-ShrutiNeural"),
            )
            self.assertEqual(
                communicate.call_args.kwargs,
                {"rate": "+10%", "pitch": "-2Hz"},
            )
            self.assertEqual(list(output_path.parent.iterdir()), [output_path])

    async def test_synthesis_failure_is_reported_and_partial_file_removed(self):
        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "narration.mp3"

            class FailingCommunicate:
                def __init__(self, *args, **kwargs):
                    pass

                async def save(self, path):
                    Path(path).write_bytes(b"incomplete")
                    raise OSError("service disconnected")

            with patch(
                "pyspark_teacher.edge_tts_provider.edge_tts.Communicate",
                FailingCommunicate,
            ):
                with self.assertRaisesRegex(
                    SpeechProviderError,
                    "Edge TTS synthesis failed: service disconnected",
                ):
                    await EdgeTTSProvider().synthesize(
                        SpeechRequest("Hello"), output_path
                    )

            self.assertFalse(output_path.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])

    async def test_empty_synthesis_result_is_reported_and_removed(self):
        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "narration.mp3"

            class EmptyCommunicate:
                def __init__(self, *args, **kwargs):
                    pass

                async def save(self, path):
                    Path(path).write_bytes(b"")

            with patch(
                "pyspark_teacher.edge_tts_provider.edge_tts.Communicate",
                EmptyCommunicate,
            ):
                with self.assertRaisesRegex(
                    SpeechProviderError,
                    "Edge TTS produced an empty MP3 file",
                ):
                    await EdgeTTSProvider().synthesize(
                        SpeechRequest("Hello"), output_path
                    )

            self.assertFalse(output_path.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])

    async def test_service_unavailable_error_uses_provider_unavailable_contract(self):
        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "narration.mp3"

            class UnavailableCommunicate:
                def __init__(self, *args, **kwargs):
                    pass

                async def save(self, path):
                    raise NoAudioReceived("no audio received")

            with patch(
                "pyspark_teacher.edge_tts_provider.edge_tts.Communicate",
                UnavailableCommunicate,
            ):
                with self.assertRaisesRegex(
                    SpeechProviderUnavailable,
                    "Edge TTS service is unavailable: no audio received",
                ):
                    await EdgeTTSProvider().synthesize(
                        SpeechRequest("Hello"), output_path
                    )

            self.assertFalse(output_path.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])

    async def test_empty_narration_is_rejected_before_provider_call(self):
        with self.assertRaisesRegex(ValueError, "Speech request text cannot be empty"):
            SpeechRequest(" ")


class NarrationExportIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_audio_languages_generate_english_subtitles(self):
        pipeline = parse_pipeline('result = df.filter("score > 0")')
        result = execute_pipeline(pipeline, [{"score": 2}, {"score": -1}])
        scenes = _build_scenes(result, pipeline)
        voices = {
            ExplanationLanguage.ENGLISH: "en-US-AriaNeural",
            ExplanationLanguage.TELUGU: "te-IN-ShrutiNeural",
            ExplanationLanguage.HINDI: "hi-IN-SwaraNeural",
        }

        for language, voice in voices.items():
            with self.subTest(language=language):
                requests = []

                class FakeProvider:
                    async def synthesize(self, request, output_path):
                        requests.append(request)
                        output_path.write_bytes(b"mock audio")
                        return output_path

                with TemporaryDirectory() as directory:
                    with (
                        patch("app.EdgeTTSProvider", return_value=FakeProvider()),
                        patch("app.measure_audio_duration", return_value=1.1),
                    ):
                        timeline = await _prepare_narration_timeline(
                            scenes,
                            config=VideoConfig(frame_duration=0.5),
                            language=language,
                            style=ExplanationStyle.CONVERSATIONAL,
                            voice=voice,
                            rate="+0%",
                            transition_duration_seconds=0,
                            output_directory=Path(directory),
                        )

                segments = [
                    segment
                    for scene in timeline.scenes
                    for segment in scene.segments
                ]
                self.assertEqual(len(requests), len(segments))
                self.assertTrue(all(segment.language == language.value for segment in segments))
                self.assertTrue(all(request.voice == voice for request in requests))
                self.assertTrue(
                    all(request.text == segment.text for request, segment in zip(requests, segments))
                )
                captions = [
                    cue
                    for scene in timeline.scenes
                    for cue in scene.caption_cues()
                ]
                self.assertEqual(len(captions), len(segments))
                for cue, segment in zip(captions, segments):
                    self.assertTrue(
                        any(
                            term in cue.text.lower()
                            for term in ("filter", "condition", "row", "output", "step")
                        )
                    )
                    if language != ExplanationLanguage.ENGLISH:
                        self.assertNotEqual(cue.text, segment.text)
                    self.assertFalse(
                        any(
                            "\u0c00" <= character <= "\u0c7f"
                            or "\u0900" <= character <= "\u097f"
                            for character in cue.text
                        )
                    )
                    self.assertAlmostEqual(
                        cue.end_seconds - cue.start_seconds,
                        1.1,
                    )
                config = VideoConfig(frame_duration=0.5)
                render_cues = tuple(
                    _subtitle_cues(scenes, (), config, timeline)
                )
                for caption in captions:
                    expected_start = config.repeated_frames + round(
                        caption.start_seconds * VIDEO_FPS
                    )
                    expected_end = config.repeated_frames + math.ceil(
                        caption.end_seconds * VIDEO_FPS - 1e-9
                    )
                    pieces = tuple(
                        cue
                        for cue in render_cues
                        if cue.start_frame >= expected_start
                        and cue.end_frame <= expected_end
                    )
                    self.assertTrue(pieces)
                    self.assertEqual(
                        pieces[0].start_frame,
                        expected_start,
                    )
                    self.assertEqual(pieces[-1].end_frame, expected_end)
                    actual_words = [
                        word
                        for piece in pieces
                        for word in piece.text.replace("\n", " ").split()
                    ]
                    self.assertEqual(actual_words, caption.text.split())

    async def test_sample_lesson_has_multiple_milestones_and_short_speech_gaps(self):
        pipeline = parse_pipeline(DEFAULT_CODE)
        result = execute_pipeline(pipeline, SAMPLE_ROWS)
        scenes = _build_scenes(result, pipeline)
        requests = []

        class FakeProvider:
            async def synthesize(self, request, output_path):
                requests.append(request)
                output_path.write_bytes(b"mock audio")
                return output_path

        with TemporaryDirectory() as directory:
            with (
                patch("app.EdgeTTSProvider", return_value=FakeProvider()),
                patch("app.measure_audio_duration", return_value=1.234),
            ):
                timeline = await _prepare_narration_timeline(
                    scenes,
                    config=VideoConfig(frame_duration=1.0, transition_duration=0.5),
                    language=ExplanationLanguage.ENGLISH,
                    style=ExplanationStyle.CONVERSATIONAL,
                    voice="en-US-AriaNeural",
                    rate="+0%",
                    transition_duration_seconds=0.5,
                    output_directory=Path(directory),
                )

        self.assertEqual(len(requests), sum(len(scene.segments) for scene in timeline.scenes))
        for scene in timeline.scenes:
            with self.subTest(scene=scene.scene_id):
                self.assertGreaterEqual(len(scene.segments), 2)
                self.assertGreaterEqual(scene.duration_seconds, scene.animation_duration_seconds)
                speech_ranges = sorted(
                    (segment.start_offset_seconds, segment.end_offset_seconds)
                    for segment in scene.segments
                )
                maximum_gap = max(
                    (
                        next_start - end
                        for (_, end), (next_start, _) in zip(
                            speech_ranges,
                            speech_ranges[1:],
                        )
                    ),
                    default=0,
                )
                self.assertLessEqual(maximum_gap, 3)
        spoken_text = " ".join(request.text for request in requests)
        for sample_value in ("pear", "apple", "oat", "rice"):
            self.assertNotIn(sample_value, spoken_text.split())

    async def test_scene_association_uses_curated_text_and_synthesizes_with_settings(self):
        rows = ({"player_id": 1, "name": "private sample value"},)
        group_scene = build_scene(
            rows, "groupBy", ("player_id",), rows, "Group the rows."
        )
        filter_scene = build_scene(
            rows, "filter", ("private predicate",), rows, "Filter rows."
        )
        scene_ids, narration_by_scene = _narration_segments_for_scenes(
            [group_scene, filter_scene],
            ExplanationLanguage.TELUGU,
            ExplanationStyle.CONVERSATIONAL,
        )
        self.assertEqual(
            scene_ids,
            ("scene-0000-groupBy", "scene-0001-filter"),
        )
        self.assertEqual(tuple(narration_by_scene), scene_ids)
        group_segments = [segment for _, segment in narration_by_scene[scene_ids[0]]]
        filter_segments = [segment for _, segment in narration_by_scene[scene_ids[1]]]
        self.assertGreaterEqual(len(group_segments), 2)
        self.assertGreaterEqual(len(filter_segments), 2)
        for segment in group_segments + filter_segments:
            self.assertEqual(segment.language, "te-IN")
            self.assertEqual(segment.explanation_style, "conversational")
            self.assertNotIn("private sample value", segment.text)
            self.assertNotIn("private predicate", segment.text)
        self.assertIn("condition", " ".join(segment.text for segment in filter_segments))
        self.assertIn("group", " ".join(segment.text for segment in group_segments).lower())
        for segments in (group_segments, filter_segments):
            speech_ranges = sorted(
                (segment.start_offset_seconds, segment.end_offset_seconds)
                for segment in segments
            )
            self.assertLessEqual(
                max(
                    (
                        next_start - end
                        for (_, end), (next_start, _) in zip(
                            speech_ranges,
                            speech_ranges[1:],
                        )
                    ),
                    default=0,
                ),
                3,
            )

        requests = []

        class FakeProvider:
            async def synthesize(self, request, output_path):
                requests.append(request)
                output_path.write_bytes(b"mock mp3")
                return output_path

        with TemporaryDirectory() as directory:
            with (
                patch("app.EdgeTTSProvider", return_value=FakeProvider()),
                patch("app.measure_audio_duration", return_value=1.234),
            ):
                timeline = await _prepare_narration_timeline(
                    [group_scene, filter_scene],
                    config=VideoConfig(
                        frame_duration=0.5,
                        transition_duration=0.25,
                    ),
                    language=ExplanationLanguage.TELUGU,
                    style=ExplanationStyle.CONVERSATIONAL,
                    voice="te-IN-ShrutiNeural",
                    rate="+10%",
                    transition_duration_seconds=0.25,
                    output_directory=Path(directory),
                )

        self.assertEqual(len(requests), len(group_segments) + len(filter_segments))
        self.assertEqual(requests[0].voice, "te-IN-ShrutiNeural")
        self.assertEqual(requests[0].rate, "+10%")
        self.assertEqual(requests[0].text, group_segments[0].text)
        self.assertEqual(
            timeline.scenes[0].segments[0].expected_duration_seconds,
            1.234,
        )
        self.assertEqual(
            timeline.scenes[0].segments[0].audio_file.name,
            "narration-0000-0000.mp3",
        )
        self.assertEqual(
            timeline.scenes[1].segments[0].text,
            filter_segments[0].text,
        )
        self.assertIn(
            "filter condition",
            timeline.scenes[1].caption_cues()[0].text.lower(),
        )
        self.assertNotEqual(
            timeline.scenes[1].caption_cues()[0].text,
            timeline.scenes[1].segments[0].text,
        )
        self.assertAlmostEqual(
            timeline.scenes[1].caption_cues()[0].end_seconds
            - timeline.scenes[1].caption_cues()[0].start_seconds,
            1.234,
        )
        self.assertGreaterEqual(timeline.scenes[1].start_seconds, 1.234 + 0.25)

    def test_supported_operations_receive_data_independent_narration(self):
        rows = [
            {"id": 1, "team": "private-team", "item": "private-item", "score": 2},
            {"id": 2, "team": "private-team", "item": "private-item", "score": 1},
        ]
        cases = (
            (
                'result = df.filter("score > 0")',
                {},
                ("filter condition",),
            ),
            (
                'result = df.select("score")',
                {},
                ("select()",),
            ),
            (
                'result = df.withColumn("double", F.col("score") * 2)',
                {},
                ("withColumn()",),
            ),
            (
                'result = df.join(df2, on="id", how="left")',
                {"df2": [{"id": 1, "right": "private-right"}]},
                ("join()",),
            ),
            (
                'result = df.orderBy("score")',
                {},
                ("orderBy()",),
            ),
            (
                'result = df.withColumn("rank", F.row_number().over('
                'Window.partitionBy("team").orderBy("score")))',
                {},
                ("partitionBy()", "orderBy()"),
            ),
            (
                'result = df.groupBy("team").agg('
                'F.collect_set("item").alias("unique"), '
                'F.sum("score").alias("total"))',
                {},
                ("groupBy()", "agg()", "collect_set()", "sum()"),
            ),
            (
                'result = df.agg(F.collect_set("item").alias("unique"), '
                'F.collect_list("item").alias("all"), F.count("*").alias("rows"), '
                'F.sum("score").alias("total"), '
                'F.max(F.struct("score", "item")).alias("best"), '
                'F.array_sort(F.collect_set("item")).alias("sorted"))',
                {},
                (
                    "collect_set()",
                    "collect_list()",
                    "count()",
                    "sum()",
                    "max(struct(...))",
                    "F.struct()",
                    "array_sort()",
                ),
            ),
        )
        for code, dataframes, expected_terms in cases:
            with self.subTest(code=code):
                pipeline = parse_pipeline(code)
                result = execute_pipeline(pipeline, rows, dataframes)
                scenes = _build_scenes(result, pipeline)
                scene_ids, narration = _narration_segments_for_scenes(
                    scenes,
                    ExplanationLanguage.ENGLISH,
                    ExplanationStyle.NATIVE,
                )
                self.assertEqual(tuple(narration), scene_ids)
                for scene, entries in zip(scenes, narration.values()):
                    self.assertGreaterEqual(len(entries), 1)
                    if scene.operation in {
                        "filter", "groupBy", "agg", "join", "orderBy", "withColumn"
                    }:
                        self.assertGreaterEqual(len(entries), 2)
                    self.assertEqual(
                        [frame for frame, _ in entries],
                        sorted(set(frame for frame, _ in entries)),
                    )
                    self.assertEqual(
                        len({segment.text for _, segment in entries}),
                        len(entries),
                    )
                text = " ".join(
                    segment.text
                    for entries in narration.values()
                    for _, segment in entries
                )
                for term in expected_terms:
                    self.assertIn(term, text)
                for private_value in ("private-team", "private-item", "private-right"):
                    self.assertNotIn(private_value, text)

    def test_input_and_final_output_are_explained_once(self):
        pipeline = parse_pipeline(
            'result = df.filter("score > 0").select("score")'
        )
        result = execute_pipeline(pipeline, [{"score": 7}])
        scenes = _build_scenes(result, pipeline)
        _, narration = _narration_segments_for_scenes(
            scenes,
            ExplanationLanguage.ENGLISH,
            ExplanationStyle.NATIVE,
        )
        first_text = narration["scene-0000-filter"][0][1].text
        final_text = narration["scene-0001-select"][0][1].text
        self.assertIn("input DataFrame", first_text)
        self.assertNotIn("input DataFrame", final_text)
        self.assertIn("final DataFrame", final_text)
        self.assertNotIn("7", first_text + final_text)

    def test_array_narration_uses_dynamic_one_based_position_for_each_element(self):
        pipeline = parse_pipeline(
            'result = df.select(F.array_sort("items").alias("items"))'
        )
        result = execute_pipeline(
            pipeline,
            [{"items": ["third", "first", "second"]}],
        )
        scenes = [
            build_scene(
                step.before,
                step.operation,
                pipeline.operations[index].arguments,
                step.after,
                step.explanation,
            )
            for index, step in enumerate(result.steps)
        ]
        expected_terms = {
            ExplanationLanguage.ENGLISH: "array_sort()",
            ExplanationLanguage.TELUGU: "array_sort()",
            ExplanationLanguage.HINDI: "array_sort()",
        }
        for language, expected_term in expected_terms.items():
            with self.subTest(language=language):
                _, narration_by_scene = _narration_segments_for_scenes(
                    scenes,
                    language,
                    ExplanationStyle.NATIVE,
                )
                segments = narration_by_scene["scene-0000-select"]
                self.assertGreaterEqual(len(segments), 2)
                self.assertEqual(
                    [frame for frame, _ in segments],
                    sorted(set(frame for frame, _ in segments)),
                )
                self.assertIn(
                    expected_term,
                    " ".join(segment.text for _, segment in segments),
                )


class MultilingualExplanationTests(unittest.TestCase):
    def test_requested_languages_and_styles_have_deterministic_explanations(self):
        topic = ExplanationTopic.COLLECT_UNIQUE_NAMES
        expected = (
            (
                "en-US",
                "native",
                "Collects unique player names and sorts them alphabetically.",
            ),
            (
                "en-US",
                "conversational",
                "We collect each player's unique names, then sort them alphabetically.",
            ),
            (
                "te-IN",
                "native",
                "ప్రతి ప్లేయర్‌కు సంబంధించిన ప్రత్యేకమైన పేర్లను సేకరించి, వాటిని అక్షర క్రమంలో అమర్చుతుంది.",
            ),
            (
                "te-IN",
                "conversational",
                "ప్రతి player కి సంబంధించిన unique names ని collect చేసి, వాటిని alphabetical order లో sort చేస్తుంది.",
            ),
            (
                "te-IN",
                "technical",
                "collect_set() ద్వారా unique player names తీసుకుని, array_sort() తో alphabetical ordering apply చేస్తాం.",
            ),
            (
                "hi-IN",
                "native",
                "हर खिलाड़ी के अलग-अलग नाम इकट्ठा करके उन्हें वर्णमाला के क्रम में रखा जाता है।",
            ),
            (
                "hi-IN",
                "conversational",
                "Har player ke unique names collect karke, unko alphabetical order mein sort karte hain.",
            ),
            (
                "hi-IN",
                "technical",
                "collect_set() से unique player names लेते हैं और array_sort() से alphabetical order में sort करते हैं।",
            ),
        )
        for language, style, text in expected:
            with self.subTest(language=language, style=style):
                self.assertEqual(
                    generate_explanation(topic, language=language, style=style),
                    text,
                )

    def test_language_and_style_are_independent_and_missing_style_defaults_native(self):
        telugu_conversational = ExplanationSettings(
            language="te-IN",
            style="conversational",
        )
        self.assertEqual(telugu_conversational.language, ExplanationLanguage.TELUGU)
        self.assertEqual(
            telugu_conversational.style,
            ExplanationStyle.CONVERSATIONAL,
        )
        self.assertEqual(
            ExplanationSettings(language="te-IN").style,
            ExplanationStyle.NATIVE,
        )
        self.assertEqual(
            generate_explanation(
                ExplanationTopic.COLLECT_UNIQUE_NAMES,
                language="te-IN",
            ),
            generate_explanation(
                ExplanationTopic.COLLECT_UNIQUE_NAMES,
                language="te-IN",
                style="native",
            ),
        )

    def test_technical_terminology_is_preserved_and_explanation_fills_narration_segment(self):
        text = generate_explanation(
            ExplanationTopic.COLLECT_UNIQUE_NAMES,
            language="te-IN",
            style="technical",
        )
        self.assertIn("collect_set()", text)
        self.assertIn("array_sort()", text)
        code_terms = generate_explanation(
            ExplanationTopic.GROUP_ROWS,
            language="hi-IN",
            style="technical",
        )
        self.assertIn('groupBy("player_id")', code_terms)

        conversational_text = generate_explanation(
            ExplanationTopic.COLLECT_UNIQUE_NAMES,
            language="te-IN",
            style="conversational",
        )
        segment = narration_segment_for_explanation(
            ExplanationTopic.COLLECT_UNIQUE_NAMES,
            expected_duration_seconds=3,
            captions=(CaptionCue(conversational_text, 0, 3),),
            language="te-IN",
            style="conversational",
        )
        self.assertEqual(segment.text, conversational_text)
        self.assertEqual(segment.language, "te-IN")
        self.assertEqual(segment.explanation_style, "conversational")
        self.assertEqual(segment.captions[0].text, conversational_text)

    def test_unknown_locale_style_or_explanation_topic_is_reported(self):
        with self.assertRaisesRegex(ValueError, "Unsupported explanation language"):
            ExplanationSettings(language="fr-FR")
        with self.assertRaisesRegex(ValueError, "Unsupported explanation style"):
            ExplanationSettings(language="hi-IN", style="casual")
        with self.assertRaisesRegex(ValueError, "Unsupported explanation topic"):
            generate_explanation("not_a_topic")


if __name__ == "__main__":
    unittest.main()
