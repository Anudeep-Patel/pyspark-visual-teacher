"""Render animation scenes as streamed, mobile-compatible MP4 video."""

from __future__ import annotations

import io
import math
import re
import tempfile
import token
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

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
    transition_duration: float = 0.35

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
        if (
            not math.isfinite(self.transition_duration)
            or not 0 <= self.transition_duration <= 2
        ):
            raise ValueError("Transition duration must be between 0 and 2 seconds.")

    @property
    def repeated_frames(self) -> int:
        return max(1, round(self.frame_duration * VIDEO_FPS / self.playback_speed))

    @property
    def transition_frame_count(self) -> int:
        return round(self.transition_duration * VIDEO_FPS / self.playback_speed)


@dataclass(frozen=True)
class VideoRenderResult:
    animation_frames: int
    encoded_frames: int
    duration_seconds: float
    fps: int
    subtitle_path: Path
    transition_frames: int


@dataclass(frozen=True)
class _SubtitleCue:
    start_frame: int
    end_frame: int
    text: str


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
    if not operation:
        return -1
    pattern = re.compile(rf"(?:\.|\b){re.escape(operation)}\s*\(")
    return next(
        (index for index, line in enumerate(code_lines) if pattern.search(line)),
        0,
    )


def _code_tokens(source_code: str) -> dict[int, list[tuple[int, int, str]]]:
    colors = {
        token.NAME: "#c4b5fd",
        token.STRING: "#86efac",
        token.NUMBER: "#fda4af",
        token.COMMENT: "#94a3b8",
        token.OP: "#7dd3fc",
    }
    result: dict[int, list[tuple[int, int, str]]] = {}
    try:
        for item in tokenize.generate_tokens(io.StringIO(source_code).readline):
            color = colors.get(item.type)
            if color is None or item.start[0] != item.end[0]:
                continue
            result.setdefault(item.start[0] - 1, []).append(
                (item.start[1], item.end[1], color)
            )
    except (IndentationError, tokenize.TokenError):
        return {}
    return result


def _draw_code_line(
    draw: ImageDraw.ImageDraw,
    position: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    tokens: list[tuple[int, int, str]],
    max_width: int,
    base_color: str,
) -> None:
    x, y = position
    for start, end, color in tokens:
        if start >= len(text):
            break
        prefix = text[:start]
        draw.text((x, y), prefix, font=font, fill=base_color)
        x += round(draw.textlength(prefix, font=font))
        value = text[start:min(end, len(text))]
        draw.text((x, y), value, font=font, fill=color)
        x += round(draw.textlength(value, font=font))
        text = text[min(end, len(text)):]
        tokens = [(max(0, token_start - end), token_end - end, token_color)
                  for token_start, token_end, token_color in tokens
                  if token_end > end]
        if x - position[0] >= max_width:
            return
    if text and x - position[0] < max_width:
        draw.text((x, y), text, font=font, fill=base_color)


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
    code_tokens = _code_tokens(source_code)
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
            draw.rounded_rectangle(
                (box[0] + 10, y - 2, box[0] + 14, y + line_height - 1),
                radius=2,
                fill="#38bdf8",
            )
        line = f"{index + 1:02}  {lines[index]}"
        max_width = box[2] - box[0] - round(40 * scale)
        if draw.textlength(line, font=code_font) > max_width:
            line = _fit_text(draw, line, code_font, max_width)
            line_tokens = []
        else:
            line_tokens = [
                (start + 4, end + 4, color)
                for start, end, color in code_tokens.get(index, ())
            ]
        _draw_code_line(
            draw,
            (box[0] + 18, y),
            line,
            code_font,
            list(line_tokens),
            max_width,
            _TEXT if index == active else "#cbd5e1",
        )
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


def _row_status(
    scene: AnimationScene,
    frame_index: int,
    side: str,
    index: int,
) -> tuple[str, str]:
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


def _visible_columns(
    rows: Sequence[dict],
    limit: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    columns = tuple(rows[0]) if rows else ()
    return columns[:limit], columns[limit:]


def _visible_row_indices(
    indices: tuple[int, ...],
    scene: AnimationScene,
    frame_index: int,
    side: str,
    limit: int,
) -> tuple[int, ...]:
    if len(indices) <= limit:
        return indices
    active = (
        scene.frames[frame_index].highlighted_input
        if side == "input"
        else scene.frames[frame_index].highlighted_output
    )
    chosen = list(indices[:limit])
    focused = next((index for index in active if index in indices), None)
    if focused is not None and focused not in chosen:
        chosen[-1] = focused
    chosen_set = set(chosen)
    return tuple(index for index in indices if index in chosen_set)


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
    row_font = _font(max(8, round(12 * scale)))
    header_font = _font(max(8, round(11 * scale)))
    _draw_panel(draw, box, f"{heading} · {len(rows)} rows", heading_font)
    visible_rows = _visible_row_indices(indices, scene, frame_index, side, 5)
    all_columns = tuple(rows[0]) if rows else ()
    visible_columns, hidden_columns = _visible_columns(rows, 4)
    left = box[0] + 14
    content_width = box[2] - box[0] - 28
    label_width = min(round(72 * scale), content_width // 4)
    cell_width = max(1, (content_width - label_width) // max(1, len(visible_columns)))
    table_top = box[1] + round(48 * scale)
    header_height = max(18, round(27 * scale))
    footer_height = max(20, round(34 * scale))
    available_height = box[3] - table_top - footer_height - header_height - round(8 * scale)
    row_height = max(18, available_height // max(1, len(visible_rows)))
    draw.text((left, table_top), "Status", font=header_font, fill="#7dd3fc")
    for column_index, column in enumerate(visible_columns):
        x = left + label_width + column_index * cell_width
        draw.text(
            (x, table_top),
            _fit_text(draw, str(column), header_font, cell_width - 5),
            font=header_font,
            fill="#7dd3fc",
        )
    if not indices:
        draw.text(
            (left, table_top + header_height + round(4 * scale)),
            "No rows in this frame.",
            font=row_font,
            fill=_MUTED,
        )
    for position, row_index in enumerate(visible_rows):
        row_y = table_top + header_height + position * row_height
        status, fill = _row_status(scene, frame_index, side, row_index)
        draw.rounded_rectangle(
            (left - 4, row_y, box[2] - 12, row_y + row_height - 2),
            radius=6,
            fill=fill,
        )
        row = rows[row_index]
        draw.text(
            (left, row_y + max(2, round(4 * scale))),
            _fit_text(draw, status, row_font, label_width - 8),
            font=row_font,
            fill=_TEXT,
        )
        for column_index, column in enumerate(visible_columns):
            x = left + label_width + column_index * cell_width
            value = row.get(column)
            text = "null" if value is None else str(value)
            draw.text(
                (x, row_y + max(2, round(4 * scale))),
                _fit_text(draw, text, row_font, cell_width - 6),
                font=row_font,
                fill=_TEXT,
            )
    footer_y = box[3] - footer_height + round(3 * scale)
    row_summary = f"Rows shown: {len(visible_rows)} of {len(rows)}"
    column_summary = f"Columns: {len(visible_columns)} of {len(all_columns)}"
    draw.text((left, footer_y), row_summary, font=header_font, fill=_MUTED)
    draw.text(
        (left, footer_y + round(15 * scale)),
        column_summary,
        font=header_font,
        fill=_MUTED,
    )
    if hidden_columns:
        hidden = ", ".join(hidden_columns)
        draw.text(
            (left + label_width + cell_width * len(visible_columns), footer_y),
            _fit_text(draw, f"Hidden: {hidden}", header_font, box[2] - left - 12),
            font=header_font,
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


def _render_title_frame(
    title: str,
    source_code: str,
    resolution: tuple[int, int],
    scene_count: int,
) -> Image.Image:
    width, height = resolution
    sx, sy = width / _CANVAS_WIDTH, height / _CANVAS_HEIGHT
    scale = min(sx, sy)
    image = Image.new("RGB", resolution, _BACKGROUND)
    draw = ImageDraw.Draw(image)
    x = lambda value: round(value * sx)
    y = lambda value: round(value * sy)
    draw.text((x(64), y(70)), "PYSPARK VISUAL TEACHER", font=_font(max(10, round(16 * scale))), fill="#7dd3fc")
    _draw_wrapped(
        draw,
        title,
        (x(64), y(112)),
        _font(max(20, round(42 * scale))),
        _TEXT,
        width - x(128),
        2,
        max(24, round(54 * scale)),
    )
    draw.text(
        (x(66), y(225)),
        f"A guided walkthrough across {scene_count} transformation"
        f"{'' if scene_count == 1 else 's'}",
        font=_font(max(10, round(21 * scale))),
        fill=_MUTED,
    )
    _draw_code(
        draw,
        (x(64), y(285), width - x(64), height - y(76)),
        source_code,
        "",
        scale,
    )
    return image


def _render_summary_frame(
    title: str,
    rows: Sequence[dict],
    resolution: tuple[int, int],
) -> Image.Image:
    width, height = resolution
    sx, sy = width / _CANVAS_WIDTH, height / _CANVAS_HEIGHT
    scale = min(sx, sy)
    image = Image.new("RGB", resolution, _BACKGROUND)
    draw = ImageDraw.Draw(image)
    x = lambda value: round(value * sx)
    y = lambda value: round(value * sy)
    draw.text((x(54), y(35)), "LESSON COMPLETE", font=_font(max(11, round(17 * scale))), fill="#34d399")
    draw.text((x(54), y(70)), title, font=_font(max(16, round(30 * scale))), fill=_TEXT)
    columns, hidden_columns = _visible_columns(rows, 8)
    draw.text(
        (x(56), y(122)),
        f"Final DataFrame  ·  {len(rows)} rows  ·  "
        f"{len(columns)} of {len(columns) + len(hidden_columns)} columns",
        font=_font(max(10, round(17 * scale))),
        fill="#7dd3fc",
    )
    panel = (x(54), y(162), width - x(54), height - y(44))
    _draw_panel(draw, panel, "Final DataFrame", _font(max(10, round(17 * scale))))
    if not rows:
        draw.text(
            (panel[0] + x(20), panel[1] + y(70)),
            "No rows in the final DataFrame.",
            font=_font(max(10, round(16 * scale))),
            fill=_MUTED,
        )
        return image

    content_x = panel[0] + x(18)
    content_width = panel[2] - content_x - x(18)
    header_y = panel[1] + y(52)
    row_limit = 10
    visible_rows = rows[:row_limit]
    header_height = max(20, round(34 * scale))
    row_height = max(
        16,
        (panel[3] - header_y - y(18) - header_height) // max(1, len(visible_rows)),
    )
    cell_width = content_width // max(1, len(columns))
    for column_index, column in enumerate(columns):
        cell_x = content_x + column_index * cell_width
        draw.text(
            (cell_x + x(4), header_y),
            _fit_text(draw, str(column), _font(max(8, round(13 * scale))), cell_width - x(8)),
            font=_font(max(8, round(13 * scale))),
            fill="#7dd3fc",
        )
    for row_index, row in enumerate(visible_rows):
        row_y = header_y + header_height + row_index * row_height
        draw.rounded_rectangle(
            (content_x, row_y, panel[2] - x(14), row_y + row_height - 2),
            radius=4,
            fill="#142334" if row_index % 2 == 0 else "#101a29",
        )
        for column_index, column in enumerate(columns):
            cell_x = content_x + column_index * cell_width
            value = row.get(column)
            draw.text(
                (cell_x + x(4), row_y + max(1, round(3 * scale))),
                _fit_text(
                    draw,
                    "null" if value is None else str(value),
                    _font(max(8, round(12 * scale))),
                    cell_width - x(8),
                ),
                font=_font(max(8, round(12 * scale))),
                fill=_TEXT,
            )
    footnotes = []
    if len(rows) > row_limit:
        footnotes.append(f"Showing {len(visible_rows)} of {len(rows)} rows")
    if hidden_columns:
        footnotes.append(f"Hidden columns: {', '.join(hidden_columns)}")
    if footnotes:
        draw.text(
            (content_x, panel[3] - y(28)),
            _fit_text(
                draw,
                "  ·  ".join(footnotes),
                _font(max(8, round(12 * scale))),
                content_width,
            ),
            font=_font(max(8, round(12 * scale))),
            fill=_MUTED,
        )
    return image


def _iter_transition_frames(
    first: bytes,
    second: bytes,
    resolution: tuple[int, int],
    frame_count: int,
) -> Iterator[bytes]:
    if frame_count <= 0:
        return
    first_image = Image.frombytes("RGB", resolution, first)
    second_image = Image.frombytes("RGB", resolution, second)
    for frame_index in range(1, frame_count + 1):
        yield Image.blend(
            first_image,
            second_image,
            frame_index / (frame_count + 1),
        ).tobytes()


def _format_srt_timestamp(frame_index: int) -> str:
    milliseconds = round(frame_index * 1000 / VIDEO_FPS)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def _subtitle_text(text: str) -> str:
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def _subtitle_cues(
    scenes: Sequence[AnimationScene],
    title: str,
    final_dataframe: Sequence[dict],
    config: VideoConfig,
) -> Iterator[_SubtitleCue]:
    yield _SubtitleCue(
        0,
        config.repeated_frames,
        f"{title}\nInteractive PySpark visual lesson",
    )
    cursor = config.repeated_frames + config.transition_frame_count
    for scene_index, scene in enumerate(scenes):
        for frame in scene.frames:
            caption = _subtitle_text(
                f"{scene.operation} · {frame.phase}\n"
                f"{scene.explanation} {frame.explanation}"
            )
            yield _SubtitleCue(cursor, cursor + config.repeated_frames, caption)
            cursor += config.repeated_frames
        if scene_index + 1 < len(scenes):
            cursor += config.transition_frame_count
    cursor += config.transition_frame_count
    column_count = len(tuple(final_dataframe[0])) if final_dataframe else 0
    yield _SubtitleCue(
        cursor,
        cursor + config.repeated_frames,
        f"Lesson complete\nFinal DataFrame: {len(final_dataframe)} rows, "
        f"{column_count} columns",
    )


def _write_srt(path: Path, cues: Iterator[_SubtitleCue]) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".srt.tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            for index, cue in enumerate(cues, start=1):
                if index > 1:
                    temporary_file.write("\n\n")
                temporary_file.write(
                    f"{index}\n{_format_srt_timestamp(cue.start_frame)} --> "
                    f"{_format_srt_timestamp(cue.end_frame)}\n{cue.text}"
                )
            temporary_file.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def render_video(
    scenes: Sequence[AnimationScene],
    output_path: str | Path,
    *,
    title: str,
    source_code: str,
    config: VideoConfig = VideoConfig(),
    progress_callback: Callable[[int, int], None] | None = None,
    final_dataframe: Sequence[dict] | None = None,
) -> VideoRenderResult:
    """Encode intro, scene frames, and final summary to MP4 plus timed SRT."""
    config.validate()
    if not scenes or any(not scene.frames for scene in scenes):
        raise ValueError("Video generation requires non-empty animation scenes.")
    destination = Path(output_path)
    if destination.exists():
        raise FileExistsError(f"Video output already exists: {destination}")
    if not destination.parent.is_dir():
        raise FileNotFoundError(f"Video output directory does not exist: {destination.parent}")
    subtitle_path = destination.with_suffix(".srt")
    if subtitle_path.exists():
        raise FileExistsError(f"Subtitle output already exists: {subtitle_path}")
    final_rows = tuple(
        final_dataframe if final_dataframe is not None else scenes[-1].output_dataframe
    )

    animation_frames = sum(len(scene.frames) for scene in scenes)
    transition_frames = config.transition_frame_count * (len(scenes) + 1)
    encoded_frames = (
        (animation_frames + 2) * config.repeated_frames + transition_frames
    )
    cues = _subtitle_cues(scenes, title, final_rows, config)
    writer = None
    completed_frames = 0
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

        def send_frame(pixels: bytes) -> None:
            nonlocal completed_frames
            writer.send(pixels)
            completed_frames += 1

        def send_transition(first: bytes, second: bytes) -> None:
            for pixels in _iter_transition_frames(
                first,
                second,
                config.resolution,
                config.transition_frame_count,
            ):
                send_frame(pixels)
                if progress_callback is not None:
                    progress_callback(completed_frames, encoded_frames)

        def send_repeated(pixels: bytes) -> None:
            for _ in range(config.repeated_frames):
                send_frame(pixels)
            if progress_callback is not None:
                progress_callback(completed_frames, encoded_frames)

        intro = _render_title_frame(
            title, source_code, config.resolution, len(scenes)
        ).tobytes()
        send_repeated(intro)
        previous_pixels = intro
        started_scene = False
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
                if not started_scene:
                    started_scene = True
                    send_transition(previous_pixels, pixels)
                elif frame_index == 0:
                    send_transition(previous_pixels, pixels)
                send_repeated(pixels)
                previous_pixels = pixels
        summary = _render_summary_frame(title, final_rows, config.resolution).tobytes()
        send_transition(previous_pixels, summary)
        send_repeated(summary)
        writer.close()
        writer = None
        if not destination.is_file() or destination.stat().st_size == 0:
            raise VideoRenderError("The MP4 encoder produced an empty output file.")
        _write_srt(subtitle_path, cues)
    except Exception as error:
        if writer is not None:
            try:
                writer.close()
            except Exception as close_error:
                error.add_note(f"Closing the failed MP4 encoder also failed: {close_error}")
        destination.unlink(missing_ok=True)
        subtitle_path.unlink(missing_ok=True)
        if isinstance(error, VideoRenderError):
            raise
        raise VideoRenderError(f"Could not render MP4 video: {error}") from error

    return VideoRenderResult(
        animation_frames,
        encoded_frames,
        encoded_frames / VIDEO_FPS,
        VIDEO_FPS,
        subtitle_path,
        transition_frames,
    )
