import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
