import unittest
from pathlib import Path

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
    build_narration_timeline,
)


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
