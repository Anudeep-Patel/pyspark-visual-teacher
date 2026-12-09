"""Render animation scenes as streamed, mobile-compatible MP4 video."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from .animation import AnimationScene


VIDEO_FPS = 24
_CANVAS_WIDTH = 1280
_CANVAS_HEIGHT = 720
_BACKGROUND = "#0b1220"
_PANEL = "#111827"
_MUTED = "#94a3b8"
_TEXT = "#f1f5f9"


class VideoRenderError(RuntimeError):
    """Raised when an MP4 cannot be rendered or finalized."""


@dataclass(frozen=True)
class VideoConfig:
    resolution: tuple[int, int] = (1280, 720)
    frame_duration: float = 0.75
    playback_speed: float = 1.0
    quality: int = 23

    def validate(self) -> None:
        width, height = self.resolution
        if (
            not isinstance(width, int)
            or not isinstance(height, int)
            or width < 160
            or height < 90
            or width > 3840
            or height > 2160
            or width % 2
            or height % 2
        ):
            raise ValueError("Video resolution must be even and between 160x90 and 3840x2160.")
        if (
            not math.isfinite(self.frame_duration)
            or not 0.1 <= self.frame_duration <= 10
        ):
            raise ValueError("Frame duration must be between 0.1 and 10 seconds.")
        if not math.isfinite(self.playback_speed) or not 0.1 <= self.playback_speed <= 8:
            raise ValueError("Playback speed must be between 0.1× and 8×.")
        if not isinstance(self.quality, int) or not 0 <= self.quality <= 51:
            raise ValueError("Video quality must be an integer between 0 and 51.")

    @property
    def repeated_frames(self) -> int:
        return max(1, round(self.frame_duration * VIDEO_FPS / self.playback_speed))


@dataclass(frozen=True)
class VideoRenderResult:
    animation_frames: int
    encoded_frames: int
    duration_seconds: float
    fps: int


def _font(size: int, *, mono: bool = False) -> ImageFont.ImageFont:
    font_name = "DejaVuSansMono.ttf" if mono else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(font_name, size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, width: int) -> str:
    if draw.textlength(text, font=font) <= width:
        return text
    suffix = "..."
    while text and draw.textlength(text + suffix, font=font) > width:
        text = text[:-1]
    return text.rstrip() + suffix


def _wrap(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    width: int,
    max_lines: int,
) -> list[str]:
    result: list[str] = []
    for paragraph in text.splitlines() or [""]:
        words = paragraph.split()
        line = ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if line and draw.textlength(candidate, font=font) > width:
                result.append(line)
                line = word
            else:
                line = candidate
        result.append(line)
    if len(result) > max_lines:
        result = result[:max_lines]
        while result[-1] and draw.textlength(result[-1] + "...", font=font) > width:
            result[-1] = result[-1][:-1]
        result[-1] = result[-1].rstrip() + "..."
    return result


def _draw_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    position: tuple[int, int],
    font: ImageFont.ImageFont,
    fill: str,
    width: int,
    max_lines: int,
    line_height: int,
) -> None:
    x, y = position
    for line in _wrap(draw, text, font, width, max_lines):
        draw.text((x, y), line, font=font, fill=fill)
        y += line_height


def _draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    heading: str,
    heading_font: ImageFont.ImageFont,
) -> None:
    draw.rounded_rectangle(box, radius=14, fill=_PANEL, outline="#293548", width=2)
    draw.text((box[0] + 20, box[1] + 14), heading, font=heading_font, fill="#7dd3fc")


def _operation_line(code_lines: list[str], operation: str) -> int:
    pattern = re.compile(rf"(?:\.|\b){re.escape(operation)}\s*\(")
    return next(
        (index for index, line in enumerate(code_lines) if pattern.search(line)),
        0,
    )


def _draw_code(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    source_code: str,
    operation: str,
    scale: float,
) -> None:
    heading_font = _font(max(10, round(19 * scale)))
    code_font = _font(max(8, round(15 * scale)), mono=True)
    _draw_panel(draw, box, "PySpark source code", heading_font)
    lines = source_code.splitlines() or [operation]
    active = _operation_line(lines, operation)
    available_lines = max(1, int((box[3] - box[1] - round(58 * scale)) / (22 * scale)))
    start = min(max(active - available_lines // 2, 0), max(0, len(lines) - available_lines))
    end = min(start + available_lines, len(lines))
    y = box[1] + round(47 * scale)
    line_height = max(11, round(22 * scale))
    for index in range(start, end):
        if index == active:
            draw.rounded_rectangle(
                (box[0] + 10, y - 2, box[2] - 10, y + line_height - 1),
                radius=4,
                fill="#143047",
            )
        line = _fit_text(
            draw,
            f"{index + 1:02}  {lines[index]}",
            code_font,
            box[2] - box[0] - round(40 * scale),
        )
        draw.text((box[0] + 18, y), line, font=code_font, fill=_TEXT if index == active else "#cbd5e1")
        y += line_height
    if len(lines) > available_lines:
        draw.text(
            (box[0] + 18, box[3] - round(25 * scale)),
            f"Showing lines {start + 1}–{end} of {len(lines)}",
            font=_font(max(8, round(12 * scale))),
            fill=_MUTED,
        )


def _draw_explanation(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    scene: AnimationScene,
    frame_index: int,
    scene_index: int,
    scene_count: int,
    scale: float,
) -> None:
    heading_font = _font(max(10, round(19 * scale)))
    text_font = _font(max(9, round(16 * scale)))
    frame = scene.frames[frame_index]
    _draw_panel(
        draw,
        box,
        f"Step {scene_index + 1}/{scene_count} · {scene.operation} · "
        f"Frame {frame_index + 1}/{len(scene.frames)}",
        heading_font,
    )
    y = box[1] + round(52 * scale)
    line_height = max(12, round(23 * scale))
    width = box[2] - box[0] - round(40 * scale)
    draw.text((box[0] + 20, y), frame.phase, font=heading_font, fill="#fbbf24")
    y += line_height + round(8 * scale)
    max_lines = max(2, int((box[3] - y - round(15 * scale)) / line_height))
    _draw_wrapped(
        draw,
        f"{scene.explanation} {frame.explanation}",
        (box[0] + 20, y),
        text_font,
        _TEXT,
        width,
        max_lines,
        line_height,
    )


def _row_status(scene: AnimationScene, frame_index: int, side: str, index: int) -> tuple[str, str]:
    frame = scene.frames[frame_index]
    if side == "input":
        if index in frame.discarded_input:
            return "Discarded", "#351c25"
        if index in frame.duplicate_input:
            return "Duplicate", "#352d17"
        if index in frame.highlighted_input:
            return "Active", "#0c2b3c"
    elif index in frame.generated_output:
        return "Generated", "#241d3c"
    elif index in frame.highlighted_output:
        return "Active", "#0c2b3c"
    return f"Row {index + 1}", "#1b2636"


def _draw_dataframe(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    heading: str,
    rows: tuple[dict, ...],
    indices: tuple[int, ...],
    scene: AnimationScene,
    frame_index: int,
    side: str,
    scale: float,
) -> None:
    heading_font = _font(max(10, round(17 * scale)))
    row_font = _font(max(8, round(13 * scale)))
    _draw_panel(draw, box, f"{heading} · {len(rows)} rows", heading_font)
    if not indices:
        draw.text(
            (box[0] + 18, box[1] + round(60 * scale)),
            "No rows in this frame.",
            font=row_font,
            fill=_MUTED,
        )
        return
    top = box[1] + round(48 * scale)
    row_height = max(20, int((box[3] - top - round(12 * scale)) / min(4, len(indices))))
    visible = indices[:4]
    for position, row_index in enumerate(visible):
        y = top + position * row_height
        status, fill = _row_status(scene, frame_index, side, row_index)
        draw.rounded_rectangle(
            (box[0] + 10, y, box[2] - 10, y + row_height - 4),
            radius=6,
            fill=fill,
        )
        row = rows[row_index]
        fields = "  ·  ".join(f"{key}: {value!r}" for key, value in row.items())
        fields = _fit_text(
            draw,
            f"{status}  {fields}",
            row_font,
            box[2] - box[0] - round(38 * scale),
        )
        draw.text((box[0] + 18, y + round(5 * scale)), fields, font=row_font, fill=_TEXT)
    if len(indices) > len(visible):
        draw.text(
            (box[0] + 18, box[3] - round(21 * scale)),
            f"Showing {len(visible)} of {len(indices)} rows",
            font=row_font,
            fill=_MUTED,
        )


def render_animation_frame(
    scenes: Sequence[AnimationScene],
    scene_index: int,
    frame_index: int,
    *,
    title: str,
    source_code: str,
    resolution: tuple[int, int],
) -> Image.Image:
    """Render one AnimationFrame to a landscape RGB image."""
    if not scenes:
        raise ValueError("At least one animation scene is required.")
    if not 0 <= scene_index < len(scenes):
        raise IndexError("Scene index is outside the animation.")
    scene = scenes[scene_index]
    if not 0 <= frame_index < len(scene.frames):
        raise IndexError("Frame index is outside the animation scene.")

    width, height = resolution
    sx, sy = width / _CANVAS_WIDTH, height / _CANVAS_HEIGHT
    scale = min(sx, sy)
    image = Image.new("RGB", resolution, _BACKGROUND)
    draw = ImageDraw.Draw(image)
    x = lambda value: round(value * sx)
    y = lambda value: round(value * sy)
    title_font = _font(max(12, round(25 * scale)))
    subtitle_font = _font(max(9, round(14 * scale)))
    draw.text((x(42), y(25)), title, font=title_font, fill=_TEXT)
    draw.text(
        (x(44), y(62)),
        f"Interactive PySpark lesson · {scene.operation} · "
        f"Transformation {scene_index + 1} of {len(scenes)}",
        font=subtitle_font,
        fill=_MUTED,
    )

    top = y(94)
    bottom = y(370)
    left = x(42)
    gap = x(20)
    left_width = x(570)
    right_width = width - left - left_width - gap - x(42)
    _draw_code(
        draw,
        (left, top, left + left_width, bottom),
        source_code,
        scene.operation,
        scale,
    )
    _draw_explanation(
        draw,
        (left + left_width + gap, top, left + left_width + gap + right_width, bottom),
        scene,
        frame_index,
        scene_index,
        len(scenes),
        scale,
    )

    data_top = y(388)
    data_bottom = height - y(34)
    data_width = width - x(84)
    data_gap = x(16)
    columns = 3 if scene.operation == "join" else 2
    panel_width = (data_width - data_gap * (columns - 1)) // columns
    input_box = (x(42), data_top, x(42) + panel_width, data_bottom)
    if columns == 3:
        output_box = (
            input_box[2] + data_gap,
            data_top,
            input_box[2] + data_gap + panel_width,
            data_bottom,
        )
        right_box = (
            output_box[2] + data_gap,
            data_top,
            width - x(42),
            data_bottom,
        )
    else:
        output_box = (input_box[2] + data_gap, data_top, width - x(42), data_bottom)

    frame = scene.frames[frame_index]
    _draw_dataframe(
        draw,
        input_box,
        "Input DataFrame",
        scene.input_dataframe,
        frame.input_indices,
        scene,
        frame_index,
        "input",
        scale,
    )
    _draw_dataframe(
        draw,
        output_box,
        "Output DataFrame",
        scene.output_dataframe,
        frame.output_indices,
        scene,
        frame_index,
        "output",
        scale,
    )
    if columns == 3:
        _draw_dataframe(
            draw,
            right_box,
            "Right DataFrame",
            scene.right_dataframe,
            frame.right_indices,
            scene,
            frame_index,
            "right",
            scale,
        )
    return image


def render_video(
    scenes: Sequence[AnimationScene],
    output_path: str | Path,
    *,
    title: str,
    source_code: str,
    config: VideoConfig = VideoConfig(),
    progress_callback: Callable[[int, int], None] | None = None,
) -> VideoRenderResult:
    """Encode all scene frames to MP4 without retaining rendered frames in memory."""
    config.validate()
    if not scenes or any(not scene.frames for scene in scenes):
        raise ValueError("Video generation requires non-empty animation scenes.")
    destination = Path(output_path)
    if destination.exists():
        raise FileExistsError(f"Video output already exists: {destination}")
    if not destination.parent.is_dir():
        raise FileNotFoundError(f"Video output directory does not exist: {destination.parent}")

    animation_frames = sum(len(scene.frames) for scene in scenes)
    encoded_frames = animation_frames * config.repeated_frames
    writer = None
    try:
        writer = imageio_ffmpeg.write_frames(
            str(destination),
            config.resolution,
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            fps=VIDEO_FPS,
            codec="libx264",
            macro_block_size=1,
            output_params=[
                "-preset",
                "medium",
                "-crf",
                str(config.quality),
                "-profile:v",
                "main",
                "-movflags",
                "+faststart",
            ],
        )
        writer.send(None)
        completed = 0
        for scene_index, scene in enumerate(scenes):
            for frame_index in range(len(scene.frames)):
                pixels = render_animation_frame(
                    scenes,
                    scene_index,
                    frame_index,
                    title=title,
                    source_code=source_code,
                    resolution=config.resolution,
                ).tobytes()
                for _ in range(config.repeated_frames):
                    writer.send(pixels)
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, animation_frames)
        writer.close()
        writer = None
        if not destination.is_file() or destination.stat().st_size == 0:
            raise VideoRenderError("The MP4 encoder produced an empty output file.")
    except Exception as error:
        if writer is not None:
            try:
                writer.close()
            except Exception as close_error:
                error.add_note(f"Closing the failed MP4 encoder also failed: {close_error}")
        destination.unlink(missing_ok=True)
        if isinstance(error, VideoRenderError):
            raise
        raise VideoRenderError(f"Could not render MP4 video: {error}") from error

    return VideoRenderResult(
        animation_frames,
        encoded_frames,
        encoded_frames / VIDEO_FPS,
        VIDEO_FPS,
    )
