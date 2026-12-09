"""Provider-neutral narration data and shared scene timeline planning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence


def _validate_seconds(value: float, name: str, *, allow_zero: bool = True) -> None:
    invalid_range = value < 0 if allow_zero else value <= 0
    if not math.isfinite(value) or invalid_range:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {qualifier} number.")


@dataclass(frozen=True)
class CaptionCue:
    """Caption timing relative to the beginning of its narration segment."""

    text: str
    start_seconds: float
    end_seconds: float

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("Caption text cannot be empty.")
        _validate_seconds(self.start_seconds, "Caption start time")
        _validate_seconds(self.end_seconds, "Caption end time", allow_zero=False)
        if self.end_seconds <= self.start_seconds:
            raise ValueError("Caption end time must be after its start time.")


@dataclass(frozen=True)
class TimedCaption:
    """Caption timing relative to the beginning of the shared timeline."""

    scene_id: str
    text: str
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class NarrationSegment:
    """One speech segment and its captions, timed relative to its scene."""

    text: str
    expected_duration_seconds: float
    captions: tuple[CaptionCue, ...]
    audio_file: Path | None = None
    start_offset_seconds: float = 0
    pause_after_seconds: float = 0
    language: str = "en-US"
    explanation_style: str = "native"

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("Narration text cannot be empty.")
        _validate_seconds(
            self.expected_duration_seconds,
            "Expected narration duration",
            allow_zero=False,
        )
        _validate_seconds(self.start_offset_seconds, "Narration start offset")
        _validate_seconds(self.pause_after_seconds, "Narration pause")
        if not self.language.strip():
            raise ValueError("Narration language cannot be empty.")
        if not self.explanation_style.strip():
            raise ValueError("Narration explanation style cannot be empty.")
        if any(cue.end_seconds > self.expected_duration_seconds for cue in self.captions):
            raise ValueError("Caption timing must fit within its narration segment.")
        if not self.captions:
            object.__setattr__(
                self,
                "captions",
                (CaptionCue(self.text, 0, self.expected_duration_seconds),),
            )
        if self.audio_file is not None and not isinstance(self.audio_file, Path):
            raise TypeError("Narration audio_file must be a pathlib.Path or None.")

    @property
    def end_offset_seconds(self) -> float:
        return self.start_offset_seconds + self.expected_duration_seconds


@dataclass(frozen=True)
class NarratedScene:
    """Narration and animation timing for one existing AnimationScene."""

    scene_id: str
    start_seconds: float
    animation_duration_seconds: float
    narration_duration_seconds: float
    segments: tuple[NarrationSegment, ...]
    transition_after_seconds: float

    @property
    def duration_seconds(self) -> float:
        return max(self.animation_duration_seconds, self.narration_duration_seconds)

    @property
    def end_seconds(self) -> float:
        return self.start_seconds + self.duration_seconds

    def caption_cues(self) -> tuple[TimedCaption, ...]:
        """Return caption text with start/end times on the shared timeline."""
        return tuple(
            TimedCaption(
                self.scene_id,
                cue.text,
                self.start_seconds + segment.start_offset_seconds + cue.start_seconds,
                self.start_seconds + segment.start_offset_seconds + cue.end_seconds,
            )
            for segment in self.segments
            for cue in segment.captions
        )


@dataclass(frozen=True)
class NarrationTimeline:
    """Immutable timing plan consumed by future interactive and video adapters."""

    scenes: tuple[NarratedScene, ...]

    @property
    def duration_seconds(self) -> float:
        if not self.scenes:
            return 0
        return self.scenes[-1].end_seconds


def build_narration_timeline(
    scene_ids: Sequence[str],
    animation_durations_seconds: Sequence[float],
    narration_by_scene: Mapping[str, Sequence[NarrationSegment]],
    *,
    transition_duration_seconds: float = 0,
) -> NarrationTimeline:
    """Plan scene start times without modifying the shared animation scenes.

    Segment start offsets and caption times are scene-relative. A scene lasts
    at least as long as its animation and its complete speech-plus-pause track.
    """
    if len(scene_ids) != len(animation_durations_seconds):
        raise ValueError("Each scene id must have one animation duration.")
    if len(set(scene_ids)) != len(scene_ids):
        raise ValueError("Scene ids must be unique.")
    if any(not scene_id for scene_id in scene_ids):
        raise ValueError("Scene ids cannot be empty.")
    _validate_seconds(transition_duration_seconds, "Scene transition duration")
    unknown_scene_ids = set(narration_by_scene) - set(scene_ids)
    if unknown_scene_ids:
        raise ValueError(
            f"Narration references unknown scene id: {sorted(unknown_scene_ids)[0]}"
        )

    scenes: list[NarratedScene] = []
    start_seconds = 0.0
    for index, (scene_id, animation_duration) in enumerate(
        zip(scene_ids, animation_durations_seconds)
    ):
        _validate_seconds(
            animation_duration,
            "Animation duration",
            allow_zero=False,
        )
        segments = tuple(narration_by_scene.get(scene_id, ()))
        previous_end = 0.0
        narration_duration = 0.0
        for segment_index, segment in enumerate(segments):
            if segment.start_offset_seconds < previous_end:
                raise ValueError("Narration segments in a scene cannot overlap.")
            pause_after = (
                segment.pause_after_seconds
                if segment_index + 1 < len(segments)
                else 0
            )
            previous_end = segment.end_offset_seconds + pause_after
            narration_duration = max(narration_duration, previous_end)
        transition_after = (
            transition_duration_seconds if index + 1 < len(scene_ids) else 0
        )
        scene = NarratedScene(
            scene_id=scene_id,
            start_seconds=start_seconds,
            animation_duration_seconds=animation_duration,
            narration_duration_seconds=narration_duration,
            segments=segments,
            transition_after_seconds=transition_after,
        )
        scenes.append(scene)
        start_seconds = scene.end_seconds + transition_after
    return NarrationTimeline(tuple(scenes))


@dataclass(frozen=True)
class SpeechRequest:
    """Voice options shared by TTS providers; values map to Edge TTS settings."""

    text: str
    voice: str = "en-US-AriaNeural"
    rate: str = "+0%"
    pitch: str = "+0Hz"

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("Speech request text cannot be empty.")
        if not self.voice.strip():
            raise ValueError("Speech voice cannot be empty.")
        if not self.rate.strip() or not self.pitch.strip():
            raise ValueError("Speech rate and pitch cannot be empty.")


class SpeechProviderError(RuntimeError):
    """Raised when speech synthesis fails."""


class SpeechProviderUnavailable(SpeechProviderError):
    """Raised when a provider cannot be reached or is unavailable."""


class SpeechProvider(Protocol):
    """Async provider boundary; the adapter owns writing audio to the target."""

    async def synthesize(self, request: SpeechRequest, output_path: Path) -> Path:
        """Synthesize request text to output_path and return the generated file."""
        ...
