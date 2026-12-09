import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
from PIL import Image, ImageChops, ImageStat
from streamlit.testing.v1 import AppTest

from app import (
    _build_scenes,
    _render_subtitle_download,
    _render_video_download,
    _render_video_export,
)
from pyspark_teacher.engine import execute_pipeline
from pyspark_teacher.parser import parse_pipeline
from pyspark_teacher.video_renderer import (
    VIDEO_FPS,
    VideoConfig,
    VideoRenderError,
    _code_tokens,
    _format_srt_timestamp,
    _iter_transition_frames,
    _render_summary_frame,
    _render_title_frame,
    _visible_columns,
    _visible_row_indices,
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
        expected_transitions = (len(scenes) + 1) * self.config.transition_frame_count
        self.assertEqual(rendered.transition_frames, expected_transitions)
        self.assertEqual(
            rendered.encoded_frames,
            semantic_frame_count * 6 + 12 + expected_transitions,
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
        self.assertEqual(rendered.transition_frames, 2 * self.config.transition_frame_count)
        self.assertGreater(self.output_path.stat().st_size, 0)
        self.assertTrue(rendered.subtitle_path.exists())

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
