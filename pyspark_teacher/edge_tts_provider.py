"""Edge TTS adapter for the provider-neutral speech interface."""

from __future__ import annotations

import tempfile
from pathlib import Path

import edge_tts
from edge_tts.exceptions import IncompleteAudio, NoAudioReceived, WebSocketError

from .narration import (
    SpeechProvider,
    SpeechProviderError,
    SpeechProviderUnavailable,
    SpeechRequest,
)


class EdgeTTSProvider(SpeechProvider):
    """Synthesize narration as MP3 using the online Edge speech service."""

    async def synthesize(self, request: SpeechRequest, output_path: Path) -> Path:
        if not isinstance(request, SpeechRequest):
            raise TypeError("request must be a SpeechRequest.")
        if not request.text.strip():
            raise ValueError("Narration text cannot be empty.")
        if not isinstance(output_path, Path):
            raise TypeError("output_path must be a pathlib.Path.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=output_path.parent,
                prefix=f".{output_path.stem}.",
                suffix=".mp3",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

            communicator = edge_tts.Communicate(
                request.text,
                request.voice,
                rate=request.rate,
                pitch=request.pitch,
            )
            await communicator.save(str(temporary_path))
            if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
                raise SpeechProviderError("Edge TTS produced an empty MP3 file.")
            temporary_path.replace(output_path)
            return output_path
        except SpeechProviderError:
            raise
        except (IncompleteAudio, NoAudioReceived, WebSocketError, TimeoutError) as error:
            raise SpeechProviderUnavailable(
                f"Edge TTS service is unavailable: {error}"
            ) from error
        except Exception as error:
            raise SpeechProviderError(f"Edge TTS synthesis failed: {error}") from error
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
