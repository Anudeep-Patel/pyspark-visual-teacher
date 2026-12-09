"""Render animation scenes as streamed, mobile-compatible MP4 video."""

from __future__ import annotations

import io
import math
import re
import struct
import subprocess
import tempfile
import token
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Iterator, Sequence

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, features

from .animation import AnimationScene
from .narration import NarratedScene, NarrationTimeline


VIDEO_FPS = 24
_CANVAS_WIDTH = 1280
_CANVAS_HEIGHT = 720
_BACKGROUND = "#0b1220"
_PANEL = "#111827"
_MUTED = "#94a3b8"
_TEXT = "#f1f5f9"
_SUBTITLE_SAFE_AREA = 86


class VideoRenderError(RuntimeError):
    """Raised when an MP4 cannot be rendered or finalized."""


@dataclass(frozen=True)
class VideoConfig:
    resolution: tuple[int, int] = (1280, 720)
    frame_duration: float = 0.75
    playback_speed: float = 1.0
    quality: int = 23
    transition_duration: float = 0.35
    subtitle_mode: str = "embedded"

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
        if self.subtitle_mode not in {"none", "embedded", "burned_in"}:
            raise ValueError("Subtitle mode must be none, embedded, or burned_in.")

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


def _subtitle_font(text: str, size: int) -> ImageFont.ImageFont:
    has_telugu = any("\u0c00" <= character <= "\u0c7f" for character in text)
    has_devanagari = any("\u0900" <= character <= "\u097f" for character in text)
    if has_telugu and has_devanagari:
        script = "Telugu and Devanagari"
        candidates = (
            "/usr/share/fonts/opentype/unifont/unifont.otf",
            "/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansTelugu-Regular.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
            "unifont.otf",
        )
    elif has_telugu:
        script = "Telugu"
        candidates = (
            "/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansTelugu-Regular.ttf",
            "/usr/share/fonts/opentype/unifont/unifont.otf",
            "NotoSansTelugu-Regular.ttf",
            "unifont.otf",
        )
    elif has_devanagari:
        script = "Devanagari"
        candidates = (
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
            "NotoSansDevanagari-Regular.ttf",
            "FreeSans.ttf",
            "FreeSerif.ttf",
        )
    else:
        return _font(size)

    if not features.check_feature("raqm"):
        raise VideoRenderError(
            f"Pillow needs RAQM shaping support to render {script} subtitles."
        )
    for candidate in candidates:
        try:
            return ImageFont.truetype(
                candidate,
                size=size,
                layout_engine=ImageFont.Layout.RAQM,
            )
        except OSError:
            continue
    raise VideoRenderError(
        f"No Unicode subtitle font is installed for {script}. Install Noto Sans "
        "for the required script or GNU FreeFont/Unifont fallback fonts."
    )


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


def _wrapped_code_rows(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    tokens: list[tuple[int, int, str]],
) -> list[tuple[str, list[tuple[int, int, str]]]]:
    rows = []
    start = 0
    while start < len(text):
        end = start + 1
        while end < len(text) and draw.textlength(text[start:end + 1], font=font) <= max_width:
            end += 1
        row_tokens = [
            (max(token_start - start, 0), min(token_end - start, end - start), color)
            for token_start, token_end, color in tokens
            if token_start < end and token_end > start
        ]
        rows.append((text[start:end], row_tokens))
        start = end
    return rows or [("", [])]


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
    available_rows = max(1, int((box[3] - box[1] - round(58 * scale)) / (22 * scale)))
    line_height = max(11, round(22 * scale))
    max_width = box[2] - box[0] - round(40 * scale)
    display_rows = []
    active_start = 0
    active_end = 0
    for index, source_line in enumerate(lines):
        prefix = f"{index + 1:02}  "
        text = prefix + source_line
        tokens = [
            (start + len(prefix), end + len(prefix), color)
            for start, end, color in code_tokens.get(index, ())
        ]
        wrapped = _wrapped_code_rows(draw, text, code_font, max_width, tokens)
        if index == active:
            active_start = len(display_rows)
            active_end = active_start + len(wrapped)
        display_rows.extend((index, row, row_tokens) for row, row_tokens in wrapped)
    start = min(
        max(active_start - max(0, available_rows - (active_end - active_start)) // 2, 0),
        max(0, len(display_rows) - available_rows),
    )
    end = min(max(start + available_rows, active_end), len(display_rows))
    y = box[1] + round(47 * scale)
    for index, line, line_tokens in display_rows[start:end]:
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
    if len(display_rows) > available_rows:
        draw.text(
            (box[0] + 18, box[3] - round(25 * scale)),
            f"Showing code lines {display_rows[start][0] + 1}–"
            f"{display_rows[end - 1][0] + 1} of {len(lines)}",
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
    data_bottom = height - y(_SUBTITLE_SAFE_AREA)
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
        (x(64), y(285), width - x(64), height - y(_SUBTITLE_SAFE_AREA)),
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
    panel = (
        x(54),
        y(162),
        width - x(54),
        height - y(_SUBTITLE_SAFE_AREA),
    )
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


def _subtitle_font_size(config: VideoConfig) -> int:
    width, height = config.resolution
    scale = min(width / _CANVAS_WIDTH, height / _CANVAS_HEIGHT)
    return max(12, round(19 * scale))


def _subtitle_lines(text: str, config: VideoConfig) -> list[str]:
    width, height = config.resolution
    font = _subtitle_font(text, _subtitle_font_size(config))
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    return _wrap(draw, text, font, round(width * 0.9), 10_000)


def _subtitle_pieces(text: str, config: VideoConfig) -> list[str]:
    lines = _subtitle_lines(text, config)
    return [
        "\n".join(lines[index:index + 2])
        for index in range(0, len(lines), 2)
    ] or [text]


def _subtitle_cues(
    scenes: Sequence[AnimationScene],
    final_dataframe: Sequence[dict],
    config: VideoConfig,
    narration_timeline: NarrationTimeline | None = None,
) -> Iterator[_SubtitleCue]:
    yield _SubtitleCue(
        0,
        config.repeated_frames,
        "Interactive PySpark visual lesson",
    )
    cursor = config.repeated_frames
    hold_frames = _narration_hold_frames(scenes, config, narration_timeline)
    for scene_index, scene in enumerate(scenes):
        frame_repeats = animation_frame_repeat_counts(
            scene,
            config,
            narration_timeline.scenes[scene_index]
            if narration_timeline is not None
            else None,
        )
        run_start = cursor
        run_end = cursor
        previous_caption: str | None = None

        def emit_caption(caption: str, start: int, end: int) -> Iterator[_SubtitleCue]:
            pieces = _subtitle_pieces(caption, config)
            for index, piece in enumerate(pieces):
                piece_start = start + (end - start) * index // len(pieces)
                piece_end = start + (end - start) * (index + 1) // len(pieces)
                if piece_end > piece_start:
                    yield _SubtitleCue(piece_start, piece_end, piece)

        if narration_timeline is not None:
            for caption in narration_timeline.scenes[scene_index].caption_cues():
                start = config.repeated_frames + round(caption.start_seconds * VIDEO_FPS)
                end = config.repeated_frames + math.ceil(
                    caption.end_seconds * VIDEO_FPS - 1e-9
                )
                yield from emit_caption(caption.text, start, end)

        for frame_index, frame in enumerate(scene.frames):
            frame_end = cursor + frame_repeats[frame_index]
            if narration_timeline is None:
                caption = _subtitle_text(
                    f"{scene.operation} · {frame.phase}: {frame.explanation}"
                )
                if previous_caption is None:
                    previous_caption = caption
                    run_start = cursor
                elif caption != previous_caption:
                    yield from emit_caption(previous_caption, run_start, cursor)
                    previous_caption = caption
                    run_start = cursor
            cursor = frame_end
            run_end = cursor
        if narration_timeline is None and previous_caption is not None:
            run_end += hold_frames[scene_index]
            cursor += hold_frames[scene_index]
        elif narration_timeline is not None:
            cursor += hold_frames[scene_index]
        if narration_timeline is None and previous_caption is not None:
            yield from emit_caption(previous_caption, run_start, run_end)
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


def _draw_subtitle(image: Image.Image, text: str) -> Image.Image:
    width, height = image.size
    scale = min(width / _CANVAS_WIDTH, height / _CANVAS_HEIGHT)
    font = _subtitle_font(text, _subtitle_font_size(VideoConfig(resolution=image.size)))
    draw = ImageDraw.Draw(image, "RGBA")
    lines = text.splitlines()
    line_height = max(1, round(25 * scale))
    padding_x = max(6, round(14 * scale))
    padding_y = max(4, round(9 * scale))
    text_width = max(
        (draw.textbbox((0, 0), line, font=font)[2] for line in lines),
        default=0,
    )
    box_width = min(width - 2 * padding_x, text_width + 2 * padding_x)
    box_height = line_height * len(lines) + 2 * padding_y
    left = (width - box_width) // 2
    top = height - round(12 * scale) - box_height
    draw.rounded_rectangle(
        (left, top, left + box_width, top + box_height),
        radius=max(3, round(8 * scale)),
        fill=(4, 10, 20, 175),
    )
    text_y = top + padding_y
    for line in lines:
        line_width = draw.textbbox((0, 0), line, font=font)[2]
        draw.text(
            ((width - line_width) // 2, text_y),
            line,
            font=font,
            fill=(255, 255, 255, 255),
        )
        text_y += line_height
    return image


def _mp4_boxes(
    file: BinaryIO,
    start: int,
    end: int,
) -> Iterator[tuple[int, int, bytes, int]]:
    offset = start
    while offset + 8 <= end:
        file.seek(offset)
        header = file.read(8)
        size, box_type = struct.unpack(">I4s", header)
        header_size = 8
        if size == 1:
            extended_size = file.read(8)
            if len(extended_size) != 8:
                raise VideoRenderError("The MP4 contains an incomplete extended box.")
            size = struct.unpack(">Q", extended_size)[0]
            header_size = 16
        elif size == 0:
            size = end - offset
        if size < header_size or offset + size > end:
            raise VideoRenderError("The MP4 contains an invalid box size.")
        yield offset, size, box_type, header_size
        offset += size


def _disable_mp4_subtitle_track(video_path: Path) -> None:
    with video_path.open("r+b") as video_file:
        video_size = video_path.stat().st_size
        moov = next(
            (
                box
                for box in _mp4_boxes(video_file, 0, video_size)
                if box[2] == b"moov"
            ),
            None,
        )
        if moov is None:
            raise VideoRenderError("The MP4 has no movie metadata box.")
        subtitle_flags_offset: int | None = None
        for trak in _mp4_boxes(
            video_file,
            moov[0] + moov[3],
            moov[0] + moov[1],
        ):
            if trak[2] != b"trak":
                continue
            track_boxes = tuple(
                _mp4_boxes(video_file, trak[0] + trak[3], trak[0] + trak[1])
            )
            track_header = next(
                (box for box in track_boxes if box[2] == b"tkhd"),
                None,
            )
            media = next((box for box in track_boxes if box[2] == b"mdia"), None)
            if track_header is None or media is None:
                continue
            handler = next(
                (
                    box
                    for box in _mp4_boxes(
                        video_file,
                        media[0] + media[3],
                        media[0] + media[1],
                    )
                    if box[2] == b"hdlr"
                ),
                None,
            )
            if handler is None:
                continue
            video_file.seek(handler[0] + handler[3] + 8)
            if video_file.read(4) == b"sbtl":
                subtitle_flags_offset = track_header[0] + track_header[3] + 3
                break
        if subtitle_flags_offset is None:
            raise VideoRenderError("The MP4 has no selectable mov_text subtitle track.")

        # The MOV muxer enables the only subtitle track even when its disposition is cleared.
        video_file.seek(subtitle_flags_offset)
        flags = video_file.read(1)
        if len(flags) != 1:
            raise VideoRenderError("The MP4 subtitle track header is incomplete.")
        video_file.seek(subtitle_flags_offset)
        video_file.write(bytes((flags[0] & ~1,)))


def _embed_subtitles(video_path: Path, subtitle_path: Path) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=video_path.parent,
            prefix=f".{video_path.stem}.",
            suffix=".mux.mp4",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        try:
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-y",
                    "-i",
                    str(video_path),
                    "-sub_charenc",
                    "UTF-8",
                    "-i",
                    str(subtitle_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a?",
                    "-map",
                    "1:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-c:s",
                    "mov_text",
                    "-disposition:s:0",
                    "0",
                    "-metadata:s:0",
                    "language=eng",
                    "-movflags",
                    "+faststart",
                    str(temporary_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as error:
            details = error.stderr.strip() if error.stderr else str(error)
            raise VideoRenderError(
                f"Could not embed selectable subtitles: {details[-2000:]}"
            ) from error
        if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
            raise VideoRenderError("FFmpeg produced an empty subtitled MP4.")
        _disable_mp4_subtitle_track(temporary_path)
        temporary_path.replace(video_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def measure_audio_duration(audio_path: str | Path) -> float:
    """Return decoded audio duration using FFmpeg's output sample count."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Narration audio file does not exist: {path}")
    try:
        result = subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-f",
                "s16le",
                "-ac",
                "1",
                "-ar",
                "8000",
                "pipe:1",
            ],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        details = (
            error.stderr.decode("utf-8", errors="replace").strip()
            if isinstance(error, subprocess.CalledProcessError) and error.stderr
            else str(error)
        )
        raise VideoRenderError(f"Could not measure narration audio duration: {details}") from error
    sample_count = len(result.stdout) // 2
    if sample_count == 0 or len(result.stdout) % 2:
        raise VideoRenderError("Narration audio contains no measurable PCM samples.")
    return sample_count / 8000


def animation_frame_repeat_counts(
    scene: AnimationScene,
    config: VideoConfig,
    narrated_scene: NarratedScene | None = None,
    audio_duration_by_frame: dict[int, float] | None = None,
) -> tuple[int, ...]:
    """Return encoded display frames per semantic frame, including reading/speech time."""
    repeats = []
    elapsed_frames = 0
    segments_by_start: dict[int, list[float]] = {}
    if narrated_scene is not None:
        for segment in narrated_scene.segments:
            start_frame = round(segment.start_offset_seconds * VIDEO_FPS)
            segments_by_start.setdefault(start_frame, []).append(
                segment.expected_duration_seconds
            )
    previous_explanation = None
    for frame_index, frame in enumerate(scene.frames):
        visible_explanation = " ".join(
            text
            for text in (
                scene.explanation if frame_index == 0 else "",
                frame.explanation,
            )
            if text
        )
        words = (
            len(visible_explanation.split())
            if visible_explanation != previous_explanation
            else 0
        )
        previous_explanation = visible_explanation
        reading_seconds = words / (165 / 60)
        audio_duration = (
            audio_duration_by_frame.get(frame_index, 0)
            if audio_duration_by_frame is not None
            else max(segments_by_start.get(elapsed_frames, (0,)), default=0)
        )
        narration_enabled = narrated_scene is not None or audio_duration_by_frame is not None
        display_seconds = (
            max(config.frame_duration, audio_duration)
            if narration_enabled
            else max(config.frame_duration, reading_seconds)
        )
        repeat_count = max(
            config.repeated_frames,
            math.ceil(display_seconds * VIDEO_FPS / config.playback_speed - 1e-9),
        )
        repeats.append(repeat_count)
        elapsed_frames += repeat_count
    return tuple(repeats)


def _narration_hold_frames(
    scenes: Sequence[AnimationScene],
    config: VideoConfig,
    narration_timeline: NarrationTimeline | None,
) -> tuple[int, ...]:
    if narration_timeline is None:
        return (0,) * len(scenes)
    if len(narration_timeline.scenes) != len(scenes):
        raise ValueError("Narration timeline must contain one entry per animation scene.")
    hold_frames = []
    for index, (scene, narrated_scene) in enumerate(
        zip(scenes, narration_timeline.scenes)
    ):
        frame_repeats = animation_frame_repeat_counts(
            scene,
            config,
            narrated_scene,
        )
        animation_duration = sum(frame_repeats) / VIDEO_FPS
        if not math.isclose(
            narrated_scene.animation_duration_seconds,
            animation_duration,
            abs_tol=1e-9,
        ):
            raise ValueError("Narration timeline animation duration does not match the video.")
        expected_transition = (
            config.transition_frame_count / VIDEO_FPS
            if index + 1 < len(scenes)
            else 0
        )
        if not math.isclose(
            narrated_scene.transition_after_seconds,
            expected_transition,
            abs_tol=1e-9,
        ):
            raise ValueError("Narration timeline transition duration does not match the video.")
        hold_frames.append(
            max(
                0,
                math.ceil((narrated_scene.duration_seconds - animation_duration) * VIDEO_FPS - 1e-9),
            )
        )
    return tuple(hold_frames)


def _mux_narration_audio(
    video_path: Path,
    narration_timeline: NarrationTimeline,
    config: VideoConfig,
    video_duration_seconds: float,
) -> None:
    audio_segments = tuple(
        (scene_index, scene, segment)
        for scene_index, scene in enumerate(narration_timeline.scenes)
        for segment in scene.segments
    )
    if not audio_segments:
        return
    for _, _, segment in audio_segments:
        if segment.audio_file is None or not segment.audio_file.is_file():
            raise VideoRenderError("A narration segment is missing its generated audio file.")

    intro_offset = config.repeated_frames / VIDEO_FPS
    scene_offsets = []
    timeline_cursor = 0.0
    for index, scene in enumerate(narration_timeline.scenes):
        scene_offsets.append(timeline_cursor)
        animation_duration = scene.animation_duration_seconds
        hold_frames = max(
            0,
            math.ceil(
                (scene.duration_seconds - animation_duration) * VIDEO_FPS - 1e-9
            ),
        )
        timeline_cursor += animation_duration + hold_frames / VIDEO_FPS
        if index + 1 < len(narration_timeline.scenes):
            timeline_cursor += scene.transition_after_seconds
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=video_path.parent,
            prefix=f".{video_path.stem}.",
            suffix=".audio.mp4",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(video_path)]
        for _, _, segment in audio_segments:
            command.extend(("-i", str(segment.audio_file)))
        filters = []
        labels = []
        for index, (scene_index, _, segment) in enumerate(audio_segments):
            input_index = index + 1
            start_seconds = (
                intro_offset
                + scene_offsets[scene_index]
                + segment.start_offset_seconds
            )
            delay_milliseconds = round(start_seconds * 1000)
            label = f"narration{index}"
            filters.append(
                f"[{input_index}:a:0]loudnorm=I=-18:TP=-2:LRA=11,"
                f"adelay=delays={delay_milliseconds}:all=1[{label}]"
            )
            labels.append(f"[{label}]")
        filters.append(
            "".join(labels)
            + f"amix=inputs={len(labels)}:duration=longest:dropout_transition=0:normalize=0,"
            + "aresample=48000,asetpts=N/SR/TB,"
            + f"apad=whole_dur={video_duration_seconds:.6f},"
            + f"atrim=duration={video_duration_seconds:.6f}[audio]"
        )
        command.extend(
            (
                "-filter_complex",
                ";".join(filters),
                "-map",
                "0:v:0",
                "-map",
                "[audio]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-t",
                f"{video_duration_seconds:.6f}",
                "-movflags",
                "+faststart",
                str(temporary_path),
            )
        )
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as error:
            details = error.stderr.strip() if error.stderr else str(error)
            raise VideoRenderError(
                f"Could not add narration audio to MP4: {details[-2000:]}"
            ) from error
        if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
            raise VideoRenderError("FFmpeg produced an empty narrated MP4.")
        temporary_path.replace(video_path)
    except OSError as error:
        raise VideoRenderError(f"Could not add narration audio to MP4: {error}") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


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
    narration_timeline: NarrationTimeline | None = None,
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

    hold_frames = _narration_hold_frames(scenes, config, narration_timeline)
    scene_frame_repeats = tuple(
        animation_frame_repeat_counts(
            scene,
            config,
            narration_timeline.scenes[scene_index]
            if narration_timeline is not None
            else None,
        )
        for scene_index, scene in enumerate(scenes)
    )
    animation_frames = sum(len(scene.frames) for scene in scenes)
    transition_frames = config.transition_frame_count * len(scenes)
    encoded_frames = (
        sum(sum(repeats) for repeats in scene_frame_repeats)
        + 2 * config.repeated_frames
        + transition_frames
        + sum(hold_frames)
    )
    cues = tuple(_subtitle_cues(scenes, final_rows, config, narration_timeline))
    writer = None
    completed_frames = 0
    cue_index = 0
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
            nonlocal completed_frames, cue_index
            if config.subtitle_mode == "burned_in":
                while (
                    cue_index < len(cues)
                    and cues[cue_index].end_frame <= completed_frames
                ):
                    cue_index += 1
                if (
                    cue_index < len(cues)
                    and cues[cue_index].start_frame <= completed_frames
                ):
                    image = Image.frombytes("RGB", config.resolution, pixels)
                    pixels = _draw_subtitle(image, cues[cue_index].text).tobytes()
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
            for frame_index, repeat_count in enumerate(scene_frame_repeats[scene_index]):
                pixels = render_animation_frame(
                    scenes,
                    scene_index,
                    frame_index,
                    title=title,
                    source_code=source_code,
                    resolution=config.resolution,
                ).tobytes()
                if started_scene and frame_index == 0:
                    send_transition(previous_pixels, pixels)
                for _ in range(repeat_count):
                    send_frame(pixels)
                if progress_callback is not None:
                    progress_callback(completed_frames, encoded_frames)
                started_scene = True
                previous_pixels = pixels
            for _ in range(hold_frames[scene_index]):
                send_frame(previous_pixels)
                if progress_callback is not None:
                    progress_callback(completed_frames, encoded_frames)
        summary = _render_summary_frame(title, final_rows, config.resolution).tobytes()
        send_transition(previous_pixels, summary)
        send_repeated(summary)
        writer.close()
        writer = None
        if not destination.is_file() or destination.stat().st_size == 0:
            raise VideoRenderError("The MP4 encoder produced an empty output file.")
        if narration_timeline is not None:
            _mux_narration_audio(
                destination,
                narration_timeline,
                config,
                encoded_frames / VIDEO_FPS,
            )
        _write_srt(subtitle_path, iter(cues))
        if config.subtitle_mode == "embedded":
            _embed_subtitles(destination, subtitle_path)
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
