import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from edge_tts.exceptions import NoAudioReceived

from app import _narration_segments_for_scenes, _prepare_narration_timeline
from pyspark_teacher.animation import build_scene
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
from pyspark_teacher.video_renderer import VideoConfig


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
        self.assertEqual(tuple(narration_by_scene), ("scene-0000-groupBy",))
        segment = narration_by_scene["scene-0000-groupBy"][0]
        self.assertEqual(segment.language, "te-IN")
        self.assertEqual(segment.explanation_style, "conversational")
        self.assertNotIn("private sample value", segment.text)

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

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].voice, "te-IN-ShrutiNeural")
        self.assertEqual(requests[0].rate, "+10%")
        self.assertEqual(requests[0].text, segment.text)
        self.assertEqual(
            timeline.scenes[0].segments[0].expected_duration_seconds,
            1.234,
        )
        self.assertEqual(timeline.scenes[0].segments[0].audio_file.name, "narration-0000.mp3")
        self.assertEqual(timeline.scenes[1].segments, ())
        self.assertGreaterEqual(timeline.scenes[1].start_seconds, 1.234 + 0.25)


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
