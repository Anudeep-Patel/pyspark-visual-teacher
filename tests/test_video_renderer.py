import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
from streamlit.testing.v1 import AppTest

from app import _build_scenes, _render_video_download, _render_video_export
from pyspark_teacher.engine import execute_pipeline
from pyspark_teacher.parser import parse_pipeline
from pyspark_teacher.video_renderer import (
    VIDEO_FPS,
    VideoConfig,
    VideoRenderError,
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

    _render_video_export(scenes, source_code, "Test lesson", "test-signature")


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
            progress_callback=lambda completed, total: progress.append((completed, total)),
        )

        semantic_frame_count = sum(len(scene.frames) for scene in scenes)
        self.assertEqual(rendered.animation_frames, semantic_frame_count)
        self.assertEqual(rendered.encoded_frames, semantic_frame_count * 6)
        self.assertEqual(rendered.duration_seconds, rendered.encoded_frames / VIDEO_FPS)
        self.assertEqual(
            progress,
            [(number, semantic_frame_count) for number in range(1, semantic_frame_count + 1)],
        )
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
        self.assertGreater(self.output_path.stat().st_size, 0)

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
            ["Download MP4"],
        )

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


if __name__ == "__main__":
    unittest.main()
