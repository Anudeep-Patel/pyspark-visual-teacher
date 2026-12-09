import math
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
from PIL import Image, ImageChops, ImageDraw, ImageStat
from streamlit.testing.v1 import AppTest

from app import (
    _build_scenes,
    _render_subtitle_download,
    _render_video_download,
    _render_video_export,
)
from pyspark_teacher.animation import build_scene
from pyspark_teacher.engine import execute_pipeline
from pyspark_teacher.narration import (
    NarrationSegment,
    SpeechProviderUnavailable,
    build_narration_timeline,
)
from pyspark_teacher.parser import parse_pipeline
from pyspark_teacher.video_renderer import (
    VIDEO_FPS,
    VideoConfig,
    VideoRenderError,
    _code_tokens,
    _embed_subtitles,
    _format_srt_timestamp,
    _iter_transition_frames,
    _mux_narration_audio,
    _draw_subtitle,
    _font,
    _render_summary_frame,
    _render_title_frame,
    _subtitle_cues,
    _subtitle_font,
    _subtitle_font_size,
    _subtitle_lines,
    _subtitle_pieces,
    _SubtitleCue,
    _wrapped_code_rows,
    _write_srt,
    animation_frame_repeat_counts,
    _visible_columns,
    _visible_row_indices,
    measure_audio_duration,
    render_animation_frame,
    render_video,
)


DIM_PLAYER_CODE = '''result = (
    dim_player_df.filter(F.col("games") > 0)
      .groupBy("team")
      .agg(
          F.collect_set("player_name").alias("players"),
          F.collect_list("player_name").alias("appearances"),
          F.max(F.struct("points", "player_name")).alias("leader"),
      )
      .select(
          "team",
          F.array_sort("players").alias("players"),
          "appearances",
          "leader",
      )
)'''

DIM_PLAYER_ROWS = [
    {"team": "red", "player_name": "Ari", "points": 8, "games": 2},
    {"team": "red", "player_name": "Bo", "points": 12, "games": 3},
    {"team": "red", "player_name": "Ari", "points": 15, "games": 1},
    {"team": "blue", "player_name": "Cy", "points": 9, "games": 0},
]


def _render_video_export_test(scenes, source_code):
    from app import _render_video_export

    final_dataframe = scenes[-1].output_dataframe
    _render_video_export(
        scenes,
        source_code,
        "Test lesson",
        "test-signature",
        final_dataframe,
    )


class VideoRendererTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.output_path = Path(self.temporary_directory.name) / "lesson.mp4"
        self.config = VideoConfig(
            resolution=(320, 180),
            frame_duration=0.25,
            playback_speed=1.0,
            quality=28,
            transition_duration=0.25,
        )

    def _render_pipeline(self, code, input_rows, dataframes=None):
        pipeline = parse_pipeline(code)
        result = execute_pipeline(pipeline, input_rows, dataframes)
        return pipeline, result, _build_scenes(result, pipeline)

    def test_dim_player_lesson_generates_valid_ordered_mp4_with_expected_duration(self):
        pipeline, _, scenes = self._render_pipeline(DIM_PLAYER_CODE, DIM_PLAYER_ROWS)
        self.assertEqual(
            [scene.operation for scene in scenes],
            ["filter", "groupBy", "agg", "select"],
        )
        self.assertTrue(any(frame.phase == "Discarded" for frame in scenes[0].frames))
        self.assertTrue(any(frame.phase == "Duplicate removed" for frame in scenes[2].frames))
        self.assertTrue(any(frame.phase == "Comparing structs" for frame in scenes[2].frames))
        self.assertTrue(any(frame.phase == "Sorting array elements" for frame in scenes[3].frames))

        progress = []
        rendered = render_video(
            scenes,
            self.output_path,
            title="dim_player_df lesson",
            source_code=DIM_PLAYER_CODE,
            config=self.config,
            final_dataframe=(
                {"team": "red", "players": ["Ari", "Bo"], "appearances": ["Ari", "Bo", "Ari"],
                 "leader": {"points": 15, "player_name": "Ari"}},
                {"team": "blue", "players": ["Cy"], "appearances": ["Cy"],
                 "leader": {"points": 9, "player_name": "Cy"}},
            ),
            progress_callback=lambda completed, total: progress.append((completed, total)),
        )

        semantic_frame_count = sum(len(scene.frames) for scene in scenes)
        self.assertEqual(rendered.animation_frames, semantic_frame_count)
        expected_transitions = len(scenes) * self.config.transition_frame_count
        self.assertEqual(rendered.transition_frames, expected_transitions)
        expected_animation_repeats = sum(
            sum(animation_frame_repeat_counts(scene, self.config))
            for scene in scenes
        )
        self.assertEqual(
            rendered.encoded_frames,
            expected_animation_repeats
            + 2 * self.config.repeated_frames
            + expected_transitions,
        )
        self.assertEqual(rendered.duration_seconds, rendered.encoded_frames / VIDEO_FPS)
        self.assertEqual(progress[0], (self.config.repeated_frames, rendered.encoded_frames))
        self.assertEqual(progress[-1], (rendered.encoded_frames, rendered.encoded_frames))
        self.assertTrue(self.output_path.is_file())
        self.assertGreater(self.output_path.stat().st_size, 1000)
        self.assertEqual(self.output_path.read_bytes()[4:8], b"ftyp")

        frame_count, measured_duration = imageio_ffmpeg.count_frames_and_secs(
            str(self.output_path)
        )
        self.assertEqual(frame_count, rendered.encoded_frames)
        self.assertAlmostEqual(measured_duration, rendered.duration_seconds, delta=1 / VIDEO_FPS)

        frames = imageio_ffmpeg.read_frames(str(self.output_path), pix_fmt="rgb24")
        metadata = next(frames)
        first_frame = next(frames)
        for _ in range(self.config.repeated_frames - 1):
            next(frames)
        second_animation_frame = next(frames)
        frames.close()
        self.assertEqual(metadata["size"], self.config.resolution)
        self.assertEqual(metadata["fps"], VIDEO_FPS)
        self.assertEqual(metadata["codec"], "h264")
        self.assertTrue(metadata["pix_fmt"].startswith("yuv420p"))
        self.assertNotEqual(first_frame, second_animation_frame)
        self.assertTrue(rendered.subtitle_path.is_file())
        subtitle_text = rendered.subtitle_path.read_text(encoding="utf-8")
        self.assertIn("Interactive PySpark visual lesson", subtitle_text)
        self.assertIn("Duplicate removed", subtitle_text)
        self.assertIn("Comparing structs", subtitle_text)
        self.assertIn("Final DataFrame: 2 rows, 4 columns", subtitle_text)
        self.assertIn(" --> ", subtitle_text)
        self.assertIn(
            _format_srt_timestamp(rendered.encoded_frames),
            subtitle_text.splitlines()[-3],
        )

    def test_join_lesson_generates_mp4(self):
        code = 'result = df.join(df2, on="id", how="left")'
        _, _, scenes = self._render_pipeline(
            code,
            [{"id": 1, "left_value": "a"}, {"id": 2, "left_value": "b"}],
            {"df2": [{"id": 1, "right_value": "x"}]},
        )
        rendered = render_video(
            scenes,
            self.output_path,
            title="Join lesson",
            source_code=code,
            config=self.config,
        )
        self.assertEqual(rendered.animation_frames, len(scenes[0].frames))
        self.assertEqual(rendered.transition_frames, self.config.transition_frame_count)
        self.assertGreater(self.output_path.stat().st_size, 0)
        self.assertTrue(rendered.subtitle_path.exists())

    def test_intro_to_first_step_uses_a_hard_cut(self):
        code = 'result = df.filter("score > 0")'
        _, _, scenes = self._render_pipeline(code, [{"score": 1}])
        rendered = render_video(
            scenes,
            self.output_path,
            title="Filter lesson",
            source_code=code,
            config=self.config,
        )
        decoded = imageio_ffmpeg.read_frames(str(self.output_path), pix_fmt="rgb24")
        next(decoded)
        frames = [next(decoded) for _ in range(rendered.encoded_frames)]
        decoded.close()
        first_step = render_animation_frame(
            scenes,
            0,
            0,
            title="Filter lesson",
            source_code=code,
            resolution=self.config.resolution,
        )
        difference = ImageChops.difference(
            Image.frombytes("RGB", self.config.resolution, frames[self.config.repeated_frames]),
            first_step,
        )
        self.assertLess(sum(ImageStat.Stat(difference).mean) / 3, 8)

    def test_unicode_subtitles_render_and_round_trip_as_utf8(self):
        captions = (
            "Readable English captions",
            "తెలుగు ఉపశీర్షిక",
            "हिन्दी उपशीर्षक",
        )
        for caption in captions:
            with self.subTest(caption=caption):
                self.assertNotIn("\ufffd", caption)
                font = _subtitle_font(caption, 24)
                self.assertTrue(font.getmask(caption).getbbox())
                self.assertTrue(_subtitle_lines(caption, self.config))
                blank = Image.new("RGB", self.config.resolution, "#102030")
                rendered = _draw_subtitle(blank.copy(), caption)
                self.assertIsNotNone(ImageChops.difference(blank, rendered).getbbox())

        subtitle_path = Path(self.temporary_directory.name) / "captions.srt"
        _write_srt(
            subtitle_path,
            iter(
                _SubtitleCue(index * 24, (index + 1) * 24, caption)
                for index, caption in enumerate(captions)
            ),
        )
        srt_bytes = subtitle_path.read_bytes()
        srt_text = srt_bytes.decode("utf-8")
        self.assertNotIn(b"?", srt_bytes)
        self.assertNotIn("\ufffd", srt_text)
        for caption in captions:
            self.assertIn(caption, srt_text)

        code = 'result = df.filter("score > 0")'
        _, _, scenes = self._render_pipeline(code, [{"score": 1}])
        video_path = Path(self.temporary_directory.name) / "unicode.mp4"
        render_video(
            scenes,
            video_path,
            title="Unicode subtitle test",
            source_code=code,
            config=replace(self.config, subtitle_mode="none"),
        )
        _embed_subtitles(video_path, subtitle_path)
        extracted_path = Path(self.temporary_directory.name) / "extracted.srt"
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-i",
                str(video_path),
                "-map",
                "0:s:0",
                "-c:s",
                "srt",
                str(extracted_path),
            ],
            check=True,
            capture_output=True,
        )
        extracted_text = extracted_path.read_bytes().decode("utf-8")
        self.assertNotIn("\ufffd", extracted_text)
        for caption in captions:
            self.assertIn(caption, extracted_text)

    def test_subtitle_font_scales_and_burned_caption_uses_bottom_safe_area(self):
        sizes = {
            resolution: _subtitle_font_size(VideoConfig(resolution=resolution))
            for resolution in ((854, 480), (1280, 720), (1920, 1080))
        }
        self.assertEqual(sizes[(1920, 1080)], 28)
        self.assertEqual(sizes[(1280, 720)], 19)
        self.assertEqual(sizes[(854, 480)], 13)

        config = VideoConfig(resolution=(1920, 1080))
        pieces = _subtitle_pieces(
            "A long explanation should wrap safely over several lines without "
            "producing oversized text. Captions need to stay readable throughout "
            "the lesson and must never show an entire paragraph at once. "
            "Additional details should appear in their own timed caption.",
            config,
        )
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(piece.splitlines()) <= 2 for piece in pieces))

        image = Image.new("RGB", config.resolution, "#203040")
        burned = _draw_subtitle(image.copy(), "Filter · Matches\nThe row is retained.")
        changed = ImageChops.difference(image, burned).convert("L").point(
            lambda value: 255 if value > 20 else 0
        )
        bounds = changed.getbbox()
        self.assertIsNotNone(bounds)
        left, top, right, bottom = bounds
        self.assertGreater(top, config.resolution[1] * 0.8)
        self.assertLessEqual(bottom, config.resolution[1])
        self.assertLess(abs((left + right) / 2 - config.resolution[0] / 2), 20)

    def test_embedded_burned_and_clean_subtitle_modes(self):
        code = 'result = df.filter("score > 0")'
        _, _, scenes = self._render_pipeline(code, [{"score": 1}, {"score": -1}])
        embedded_path = self.output_path
        burned_path = self.output_path.with_name("burned.mp4")
        clean_path = self.output_path.with_name("clean.mp4")

        rendered = render_video(
            scenes,
            embedded_path,
            title="Filter lesson",
            source_code=code,
            config=self.config,
        )
        render_video(
            scenes,
            burned_path,
            title="Filter lesson",
            source_code=code,
            config=replace(self.config, subtitle_mode="burned_in"),
        )
        clean = render_video(
            scenes,
            clean_path,
            title="Filter lesson",
            source_code=code,
            config=replace(self.config, subtitle_mode="none"),
        )

        def has_subtitle_stream(path):
            probe = subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-map",
                    "0:s:0",
                    "-c:s",
                    "copy",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
            )
            return probe.returncode == 0

        self.assertTrue(has_subtitle_stream(embedded_path))
        self.assertFalse(has_subtitle_stream(burned_path))
        self.assertFalse(has_subtitle_stream(clean_path))
        for path in (embedded_path, burned_path, clean_path):
            probe = subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-map",
                    "0:a:0",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(probe.returncode, 0)
        self.assertTrue(rendered.subtitle_path.is_file())
        self.assertTrue(clean.subtitle_path.is_file())
        embedded_probe = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(embedded_path)],
            capture_output=True,
            text=True,
        )
        subtitle_streams = [
            line
            for line in embedded_probe.stderr.splitlines()
            if "Subtitle:" in line
        ]
        self.assertEqual(len(subtitle_streams), 1)
        self.assertNotIn("(default)", subtitle_streams[0])

        def first_frame(path):
            frames = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
            next(frames)
            frame = next(frames)
            frames.close()
            return Image.frombytes("RGB", self.config.resolution, frame)

        clean_frame = first_frame(clean_path)
        burned_frame = first_frame(burned_path)
        changed = ImageChops.difference(clean_frame, burned_frame).convert("L").point(
            lambda value: 255 if value > 40 else 0
        )
        bottom_change = changed.crop(
            (0, round(self.config.resolution[1] * 0.75), *self.config.resolution)
        )
        self.assertIsNotNone(bottom_change.getbbox())

        subtitle_text = rendered.subtitle_path.read_text(encoding="utf-8")
        blocks = subtitle_text.strip().split("\n\n")
        self.assertTrue(
            all(len(block.splitlines()[2:]) <= 2 for block in blocks)
        )
        first_scene_start = self.config.repeated_frames
        first_scene_end = first_scene_start + sum(
            animation_frame_repeat_counts(scenes[0], self.config)
        )
        first_scene_cues = [
            cue
            for cue in _subtitle_cues(scenes, (), self.config)
            if "filter ·" in cue.text.lower()
        ]
        self.assertTrue(first_scene_cues)
        self.assertTrue(
            all(
                first_scene_start <= cue.start_frame < cue.end_frame <= first_scene_end
                for cue in first_scene_cues
            )
        )

    def test_multiple_narration_segments_have_matching_timed_subtitle_cues(self):
        code = 'result = df.filter("score > 0")'
        _, _, scenes = self._render_pipeline(
            code,
            [{"score": 1}, {"score": -1}],
        )
        scene = scenes[0]
        durations = {0: 0.6, 1: 1.2}
        repeats = animation_frame_repeat_counts(
            scene,
            self.config,
            audio_duration_by_frame=durations,
        )
        frame_starts = []
        cursor = 0
        for repeat_count in repeats:
            frame_starts.append(cursor / VIDEO_FPS)
            cursor += repeat_count
        segments = (
            NarrationSegment(
                text="Check each row.",
                expected_duration_seconds=durations[0],
                captions=(),
                start_offset_seconds=frame_starts[0],
            ),
            NarrationSegment(
                text="Keep rows that pass.",
                expected_duration_seconds=durations[1],
                captions=(),
                start_offset_seconds=frame_starts[1],
            ),
        )
        timeline = build_narration_timeline(
            ("scene-0-filter",),
            (sum(repeats) / VIDEO_FPS,),
            {"scene-0-filter": segments},
            transition_duration_seconds=0,
        )
        cues = {
            cue.text: cue
            for cue in _subtitle_cues(scenes, (), self.config, timeline)
            if cue.text in {segment.text for segment in segments}
        }
        self.assertEqual(set(cues), {segment.text for segment in segments})
        for segment in segments:
            cue = cues[segment.text]
            expected_start = self.config.repeated_frames + round(
                segment.start_offset_seconds * VIDEO_FPS
            )
            expected_end = self.config.repeated_frames + math.ceil(
                (segment.start_offset_seconds + segment.expected_duration_seconds)
                * VIDEO_FPS
                - 1e-9
            )
            self.assertEqual(cue.start_frame, expected_start)
            self.assertEqual(cue.end_frame, expected_end)

    def test_narration_audio_is_synchronized_and_preserved_in_all_subtitle_modes(self):
        code = 'result = df.filter("score > 0")'
        _, _, scenes = self._render_pipeline(code, [{"score": 1}, {"score": 2}])
        scenes = [
            replace(
                scenes[0],
                frames=tuple(
                    replace(frame, explanation="Brief.")
                    for frame in scenes[0].frames
                ),
            )
        ]
        audio_path = Path(self.temporary_directory.name) / "speech.wav"
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-c:a",
                "pcm_s16le",
                str(audio_path),
            ],
            check=True,
            capture_output=True,
        )
        audio_duration = measure_audio_duration(audio_path)
        self.assertAlmostEqual(audio_duration, 1, delta=0.01)
        repeats_with_audio = animation_frame_repeat_counts(
            scenes[0],
            self.config,
            audio_duration_by_frame={0: audio_duration},
        )
        self.assertGreaterEqual(
            repeats_with_audio[0],
            math.ceil(audio_duration * VIDEO_FPS - 1e-9),
        )
        animation_duration = sum(repeats_with_audio) / VIDEO_FPS
        segment = NarrationSegment(
            text="The rows are grouped.",
            expected_duration_seconds=audio_duration,
            captions=(),
            audio_file=audio_path,
        )
        timeline = build_narration_timeline(
            ("scene-0-filter",),
            (animation_duration,),
            {"scene-0-filter": (segment,)},
            transition_duration_seconds=0,
        )
        narration_cue = next(
            cue
            for cue in _subtitle_cues(scenes, (), self.config, timeline)
            if cue.text == segment.text
        )
        expected_start = self.config.repeated_frames + round(
            timeline.scenes[0].segments[0].start_offset_seconds * VIDEO_FPS
        )
        self.assertEqual(narration_cue.start_frame, expected_start)
        self.assertEqual(
            narration_cue.end_frame - narration_cue.start_frame,
            math.ceil(audio_duration * VIDEO_FPS - 1e-9),
        )
        frame_repeats = animation_frame_repeat_counts(
            scenes[0],
            self.config,
            timeline.scenes[0],
        )
        expected_encoded_frames = (
            sum(frame_repeats)
            + 2 * self.config.repeated_frames
            + self.config.transition_frame_count
        )

        outputs = {}
        for mode in ("none", "embedded", "burned_in"):
            output_path = Path(self.temporary_directory.name) / f"{mode}.mp4"
            rendered = render_video(
                scenes,
                output_path,
                title="Filter lesson",
                source_code=code,
                config=replace(self.config, subtitle_mode=mode),
                narration_timeline=timeline,
            )
            outputs[mode] = (output_path, rendered)
            self.assertEqual(rendered.encoded_frames, expected_encoded_frames)
            self.assertTrue(rendered.subtitle_path.is_file())
            audio_probe = subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-v",
                    "error",
                    "-i",
                    str(output_path),
                    "-map",
                    "0:a:0",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(audio_probe.returncode, 0, audio_probe.stderr)
            measured_output_audio = measure_audio_duration(output_path)
            self.assertAlmostEqual(
                measured_output_audio,
                rendered.duration_seconds,
                delta=0.08,
            )

        embedded_path, embedded = outputs["embedded"]
        embedded_probe = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(embedded_path)],
            capture_output=True,
            text=True,
        )
        self.assertIn("Subtitle:", embedded_probe.stderr)
        self.assertIn("Audio:", embedded_probe.stderr)
        subtitle_streams = [
            line
            for line in embedded_probe.stderr.splitlines()
            if "Subtitle:" in line
        ]
        self.assertEqual(len(subtitle_streams), 1)
        self.assertNotIn("(default)", subtitle_streams[0])
        for mode in ("none", "burned_in"):
            path, _ = outputs[mode]
            probe = subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-map",
                    "0:s:0",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(probe.returncode, 0)

        decoded = imageio_ffmpeg.read_frames(
            str(outputs["none"][0]), pix_fmt="rgb24"
        )
        next(decoded)
        frames = [next(decoded) for _ in range(expected_encoded_frames)]
        decoded.close()
        intro_end = self.config.repeated_frames
        held_frame_difference = ImageChops.difference(
            Image.frombytes("RGB", self.config.resolution, frames[intro_end]),
            Image.frombytes(
                "RGB",
                self.config.resolution,
                frames[intro_end + frame_repeats[0] - 1],
            ),
        )
        self.assertLess(sum(ImageStat.Stat(held_frame_difference).mean) / 3, 2)
        next_frame_difference = ImageChops.difference(
            Image.frombytes(
                "RGB",
                self.config.resolution,
                frames[intro_end + frame_repeats[0] - 1],
            ),
            Image.frombytes(
                "RGB",
                self.config.resolution,
                frames[intro_end + frame_repeats[0]],
            ),
        )
        self.assertGreater(sum(ImageStat.Stat(next_frame_difference).mean) / 3, 1)
        self.assertEqual(
            list(Path(self.temporary_directory.name).glob(".*.audio.mp4")),
            [],
        )

    def test_frame_reading_time_scales_with_text_and_speech(self):
        short_scene = build_scene(
            ({"score": 1},),
            "filter",
            (),
            ({"score": 1},),
            "A short explanation.",
        )
        short_scene = replace(
            short_scene,
            frames=(replace(short_scene.frames[0], explanation="Keep it."),),
        )
        long_text = " ".join(
            ["Explain"] + ["this transformation carefully"] * 8
        )
        long_scene = replace(
            short_scene,
            frames=(replace(short_scene.frames[0], explanation=long_text),),
        )
        short_repeats = animation_frame_repeat_counts(short_scene, self.config)
        long_repeats = animation_frame_repeat_counts(long_scene, self.config)
        self.assertLessEqual(short_repeats[0] / VIDEO_FPS, 2)
        self.assertGreater(long_repeats[0], short_repeats[0])

        long_scene_context = replace(short_scene, explanation=long_text)
        context_repeats = animation_frame_repeat_counts(
            long_scene_context,
            self.config,
        )
        self.assertGreater(context_repeats[0], short_repeats[0])

        speech_repeats = animation_frame_repeat_counts(
            short_scene,
            self.config,
            audio_duration_by_frame={0: 2},
        )
        self.assertGreaterEqual(speech_repeats[0], 2 * VIDEO_FPS)

    def test_hard_cut_intro_audio_offset_excludes_scene_transition(self):
        config = replace(self.config, frame_duration=0.25, transition_duration=0.5)
        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "video.mp4"
            audio_path = Path(directory) / "speech.mp3"
            video_path.write_bytes(b"video")
            audio_path.write_bytes(b"audio")
            segment = NarrationSegment(
                text="This is the spoken explanation.",
                expected_duration_seconds=1,
                captions=(),
                audio_file=audio_path,
            )
            timeline = build_narration_timeline(
                ("scene-0",),
                (1,),
                {"scene-0": (segment,)},
                transition_duration_seconds=0,
            )
            commands = []

            def fake_run(command, **kwargs):
                commands.append(command)
                Path(command[-1]).write_bytes(b"muxed")

            with (
                patch("pyspark_teacher.video_renderer.imageio_ffmpeg.get_ffmpeg_exe", return_value="ffmpeg"),
                patch("pyspark_teacher.video_renderer.subprocess.run", side_effect=fake_run),
            ):
                _mux_narration_audio(video_path, timeline, config, 2)

            filter_complex = commands[0][commands[0].index("-filter_complex") + 1]
            expected_delay_ms = round(config.repeated_frames * 1000 / VIDEO_FPS)
            self.assertIn(f"adelay=delays={expected_delay_ms}", filter_complex)
            self.assertNotIn(
                f"adelay=delays={expected_delay_ms + config.transition_frame_count * 1000 // VIDEO_FPS}",
                filter_complex,
            )

    def test_narration_normalization_levels_unequal_segments_without_clipping(self):
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            high_path = directory_path / "high.wav"
            low_path = directory_path / "low.wav"
            video_path = directory_path / "lesson.mp4"
            for audio_path, volume in ((high_path, "0.8"), (low_path, "0.08")):
                subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        f"sine=frequency=440:duration=1:sample_rate=48000,volume={volume}",
                        "-c:a",
                        "pcm_s16le",
                        str(audio_path),
                    ],
                    check=True,
                    capture_output=True,
                )
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=320x180:d=4:r=24",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(video_path),
                ],
                check=True,
                capture_output=True,
            )
            segments = (
                NarrationSegment(
                    text="First synthetic spoken segment.",
                    expected_duration_seconds=1,
                    captions=(),
                    audio_file=high_path,
                    start_offset_seconds=0.5,
                ),
                NarrationSegment(
                    text="Second synthetic spoken segment.",
                    expected_duration_seconds=1,
                    captions=(),
                    audio_file=low_path,
                    start_offset_seconds=2.5,
                ),
            )
            timeline = build_narration_timeline(
                ("scene-0",),
                (4,),
                {"scene-0": segments},
                transition_duration_seconds=0,
            )
            config = replace(self.config, frame_duration=0.25)
            _mux_narration_audio(video_path, timeline, config, 4)
            self.assertAlmostEqual(measure_audio_duration(video_path), 4, delta=0.08)

            mean_levels = []
            peak_levels = []
            for start in (1, 3):
                measured = subprocess.run(
                    [
                        ffmpeg,
                        "-hide_banner",
                        "-ss",
                        str(start),
                        "-i",
                        str(video_path),
                        "-t",
                        "0.75",
                        "-af",
                        "volumedetect",
                        "-f",
                        "null",
                        "-",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                mean_levels.append(
                    float(measured.stderr.split("mean_volume: ", 1)[1].split(" dB", 1)[0])
                )
                peak_levels.append(
                    float(measured.stderr.split("max_volume: ", 1)[1].split(" dB", 1)[0])
                )
            self.assertLessEqual(abs(mean_levels[0] - mean_levels[1]), 2.5)
            self.assertTrue(all(-25 < level < -12 for level in mean_levels))
            self.assertTrue(all(level < -1 for level in peak_levels))

    def test_subtitles_track_first_second_and_third_array_positions(self):
        code = 'result = df.select(F.array_sort("items").alias("items"))'
        _, _, scenes = self._render_pipeline(
            code,
            [{"items": ["third", "first", "second"]}],
        )
        subtitle_config = replace(self.config, resolution=(1280, 720))
        sorting_cues = [
            cue.text
            for cue in _subtitle_cues(scenes, (), subtitle_config)
            if "Output position" in cue.text
        ]
        self.assertEqual(
            sorting_cues,
            [
                "select · Sorting array elements: "
                "Output position 1 contains a value from the actual sorted result.",
                "select · Sorting array elements: "
                "Output position 2 contains a value from the actual sorted result.",
                "select · Sorting array elements: "
                "Output position 3 contains a value from the actual sorted result.",
            ],
        )

    def test_long_active_code_line_wraps_without_dropping_alias(self):
        code = 'F.max(F.struct("score", "item")).alias("top_item")'
        prefix = "04  "
        tokens = [
            (start + len(prefix), end + len(prefix), color)
            for start, end, color in _code_tokens(code)[0]
        ]
        image = Image.new("RGB", (200, 80))
        rows = _wrapped_code_rows(
            ImageDraw.Draw(image),
            prefix + code,
            _font(15, mono=True),
            100,
            tokens,
        )
        self.assertGreater(len(rows), 1)
        self.assertEqual("".join(row for row, _ in rows), prefix + code)
        self.assertTrue(any("top_item" in row for row, _ in rows))

    def test_download_button_receives_mp4_bytes_and_mime_type(self):
        payload = b"\x00\x00\x00\x18ftypisom"
        with patch("app.st.download_button") as download_button:
            _render_video_download(payload, "test")

        self.assertEqual(download_button.call_args.kwargs["data"], payload)
        self.assertEqual(download_button.call_args.kwargs["mime"], "video/mp4")
        self.assertEqual(
            download_button.call_args.kwargs["file_name"],
            "pyspark-visual-lesson.mp4",
        )

    def test_subtitle_download_uses_srt_file_type_and_mime(self):
        payload = b"1\n00:00:00,000 --> 00:00:01,000\nLesson intro\n"
        with patch("app.st.download_button") as download_button:
            _render_subtitle_download(payload, "test")

        self.assertEqual(download_button.call_args.kwargs["data"], payload)
        self.assertEqual(
            download_button.call_args.kwargs["mime"],
            "application/x-subrip",
        )
        self.assertEqual(
            download_button.call_args.kwargs["file_name"],
            "pyspark-visual-lesson.srt",
        )

    def test_streamlit_export_generates_and_exposes_download_button(self):
        code = 'result = df.filter("score > 0")'
        _, _, scenes = self._render_pipeline(code, [{"score": 1}, {"score": -1}])
        app = AppTest.from_function(
            _render_video_export_test,
            args=(scenes, code),
            default_timeout=30,
        ).run()
        self.assertEqual(app.exception, [])
        app.button[0].click().run()
        self.assertEqual(app.exception, [])
        self.assertEqual(
            [button.label for button in app.get("download_button")],
            ["Download MP4", "Download subtitles (SRT)"],
        )

    def test_streamlit_reports_tts_failure_without_exporting_partial_files(self):
        scene = build_scene(
            ({"player_id": 1},),
            "groupBy",
            ("player_id",),
            ({"player_id": 1},),
            "Group rows.",
        )

        class UnavailableProvider:
            async def synthesize(self, request, output_path):
                output_path.write_bytes(b"partial")
                raise SpeechProviderUnavailable("service offline")

        temporary_directory_factory = tempfile.TemporaryDirectory
        temporary_directories = []

        def create_temporary_directory(*args, **kwargs):
            directory = temporary_directory_factory(*args, **kwargs)
            temporary_directories.append(Path(directory.name))
            return directory

        with (
            patch("app.EdgeTTSProvider", return_value=UnavailableProvider()),
            patch("app.tempfile.TemporaryDirectory", create_temporary_directory),
        ):
            app = AppTest.from_function(
                _render_video_export_test,
                args=([scene], "groupBy"),
                default_timeout=30,
            ).run()
            app.checkbox[0].check().run()
            app.button[0].click().run()

        self.assertEqual(app.exception, [])
        self.assertIn("Narration synthesis failed: service offline", app.error[0].value)
        self.assertEqual(app.get("download_button"), [])
        self.assertTrue(temporary_directories)
        self.assertTrue(all(not directory.exists() for directory in temporary_directories))

    def test_dataframe_row_and_column_visibility_preserves_focused_row(self):
        rows = tuple(
            {"id": index, "name": f"player-{index}", "score": index, "team": "red", "games": 1, "hidden": True}
            for index in range(10)
        )
        visible_columns, hidden_columns = _visible_columns(rows, 4)
        self.assertEqual(visible_columns, ("id", "name", "score", "team"))
        self.assertEqual(hidden_columns, ("games", "hidden"))

        pipeline, _, scenes = self._render_pipeline(
            'result = df.filter("score >= 0")', list(rows)
        )
        self.assertEqual(pipeline.operations[0].name, "filter")
        all_rows_frame = next(
            index for index, frame in enumerate(scenes[0].frames)
            if frame.highlighted_input == (8,)
        )
        visible_rows = _visible_row_indices(
            tuple(range(len(rows))),
            scenes[0],
            all_rows_frame,
            "input",
            5,
        )
        self.assertEqual(len(visible_rows), 5)
        self.assertIn(8, visible_rows)

    def test_intro_summary_and_crossfade_frames_are_landscape_and_distinct(self):
        start = Image.new("RGB", (16, 9), "#000000").tobytes()
        end = Image.new("RGB", (16, 9), "#ffffff").tobytes()
        transitions = list(_iter_transition_frames(start, end, (16, 9), 2))
        self.assertEqual(len(transitions), 2)
        self.assertNotEqual(transitions[0], start)
        self.assertNotEqual(transitions[-1], end)

        _, _, scenes = self._render_pipeline(DIM_PLAYER_CODE, DIM_PLAYER_ROWS)
        from pyspark_teacher.video_renderer import _render_summary_frame, _render_title_frame

        intro = _render_title_frame("A PySpark lesson", DIM_PLAYER_CODE, (320, 180), len(scenes))
        summary = _render_summary_frame(
            "A PySpark lesson",
            ({"id": 1, "value": "a"}, {"id": 2, "value": "b"}),
            (320, 180),
        )
        self.assertEqual(intro.size, (320, 180))
        self.assertEqual(summary.size, (320, 180))
        self.assertNotEqual(intro.tobytes(), summary.tobytes())

    def test_mp4_starts_with_intro_and_ends_with_final_dataframe_summary(self):
        code = 'result = df.filter("score > 0")'
        _, result, scenes = self._render_pipeline(
            code, [{"score": 1}, {"score": -1}]
        )
        rendered = render_video(
            scenes,
            self.output_path,
            title="Filter lesson",
            source_code=code,
            config=self.config,
            final_dataframe=result.rows,
        )
        decoded = imageio_ffmpeg.read_frames(str(self.output_path), pix_fmt="rgb24")
        next(decoded)
        first_frame = next(decoded)
        last_frame = first_frame
        for _ in range(rendered.encoded_frames - 1):
            frame = next(decoded)
            last_frame = frame
        decoded.close()

        expected_intro = _render_title_frame(
            "Filter lesson", code, self.config.resolution, len(scenes)
        ).tobytes()
        expected_summary = _render_summary_frame(
            "Filter lesson", result.rows, self.config.resolution
        ).tobytes()

        def image_error(actual, expected):
            difference = ImageChops.difference(
                Image.frombytes("RGB", self.config.resolution, actual),
                Image.frombytes("RGB", self.config.resolution, expected),
            )
            return sum(ImageStat.Stat(difference).mean) / 3

        self.assertLess(image_error(first_frame, expected_intro), 8)
        self.assertLess(image_error(last_frame, expected_summary), 8)
        self.assertEqual(rendered.encoded_frames, rendered.duration_seconds * VIDEO_FPS)

    def test_code_tokenizer_identifies_syntax_for_highlighted_source(self):
        tokens = _code_tokens('result = df.filter(F.col("score") > 1)  # keep rows')
        self.assertTrue(tokens[0])
        token_colors = {color for _, _, color in tokens[0]}
        self.assertIn("#86efac", token_colors)
        self.assertIn("#94a3b8", token_colors)

    def test_failed_encoder_removes_partial_output(self):
        with patch(
            "pyspark_teacher.video_renderer.imageio_ffmpeg.write_frames",
            side_effect=RuntimeError("encoder unavailable"),
        ):
            with self.assertRaisesRegex(VideoRenderError, "encoder unavailable"):
                render_video(
                    self._render_pipeline(
                        'result = df.filter("score > 0")', [{"score": 1}]
                    )[2],
                    self.output_path,
                    title="Filter",
                    source_code='result = df.filter("score > 0")',
                    config=self.config,
                )
        self.assertFalse(self.output_path.exists())

    def test_existing_destination_is_not_overwritten(self):
        self.output_path.write_bytes(b"keep this file")
        scenes = self._render_pipeline(
            'result = df.filter("score > 0")', [{"score": 1}]
        )[2]
        with self.assertRaises(FileExistsError):
            render_video(
                scenes,
                self.output_path,
                title="Filter",
                source_code='result = df.filter("score > 0")',
                config=self.config,
            )
        self.assertEqual(self.output_path.read_bytes(), b"keep this file")

    def test_subtitle_write_failure_removes_mp4_and_temporary_files(self):
        scenes = self._render_pipeline(
            'result = df.filter("score > 0")', [{"score": 1}]
        )[2]
        with patch(
            "pyspark_teacher.video_renderer._write_srt",
            side_effect=OSError("cannot write subtitles"),
        ):
            with self.assertRaisesRegex(VideoRenderError, "cannot write subtitles"):
                render_video(
                    scenes,
                    self.output_path,
                    title="Filter",
                    source_code='result = df.filter("score > 0")',
                    config=self.config,
                )
        self.assertFalse(self.output_path.exists())
        self.assertFalse(self.output_path.with_suffix(".srt").exists())
        self.assertEqual(list(Path(self.temporary_directory.name).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
