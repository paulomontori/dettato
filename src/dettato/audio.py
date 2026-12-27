"""Reading audio files: one decode at the file's own rate, mono, then resampled for each model.

The transcriber, the evidence model and the grouper work on 16 kHz audio; the drum model on 44.1 kHz audio and only when the
source itself was recorded at 40 kHz or more.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np

EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif", ".opus")


class AudioError(RuntimeError):
    """A file that could not be read as audio. The message starts with the path and says what soundfile and ffmpeg reported."""


@dataclass
class Audio:
    samples: np.ndarray  # float32 at `rate`: mono (N,), or (N, 2) when loaded with stereo=True
    rate: int

    @property
    def seconds(self) -> float:
        return len(self.samples) / self.rate

    def at(self, rate: int) -> np.ndarray:
        """The audio resampled to ``rate`` (float32, as many channels)."""
        if rate == self.rate:
            return self.samples
        import soxr

        return soxr.resample(self.samples, self.rate, rate, quality="HQ").astype(np.float32)


def _ffmpeg(path: str, why: Exception, channels: int = 1) -> Audio:
    """Decode with ffmpeg. ``why`` is the error soundfile gave for this file; it goes into the message when ffmpeg fails too."""
    if shutil.which("ffmpeg") is None:
        raise AudioError(f"{path}: soundfile cannot read this file, and ffmpeg is not installed (or not on the PATH). "
                         f"ffmpeg reads the formats soundfile cannot, such as m4a and aac.\n  soundfile: {why}")
    rate = _probe_rate(path) or 44100
    run = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", str(channels), "-ar", str(rate), "-"],
                         capture_output=True)
    if run.returncode:
        said = run.stderr.decode(errors="replace").strip() or f"exit status {run.returncode}"
        raise AudioError(f"{path}: not readable as audio\n  soundfile: {why}\n  ffmpeg: " + said.replace("\n", "\n          "))
    x = np.frombuffer(run.stdout, np.float32).copy()
    return Audio(x if channels == 1 else x.reshape(-1, channels), rate)


def _probe_rate(path: str) -> int | None:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                              "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout
        return int(out.strip().split(",")[0].split()[0])
    except Exception:  # noqa: BLE001
        return None


def load(path: str, stereo: bool = False) -> Audio:
    """Any audio file -> mono float32 at its own sample rate (soundfile first, ffmpeg for anything it cannot read).
    stereo: (N, 2) instead; a mono file gives two equal channels, and only the first two of more channels are kept.

    Raises FileNotFoundError when there is no such file, and AudioError when neither reader can decode it."""
    path = os.fspath(path)
    if os.path.isdir(path):
        raise IsADirectoryError(f"{path} is a folder, not an audio file")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no such file: {path}")
    try:
        import soundfile as sf

        x, rate = sf.read(path, dtype="float32", always_2d=True)
        if stereo:
            return Audio(np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2].copy(), int(rate))
        return Audio(x.mean(1).astype(np.float32), int(rate))
    except Exception as e:  # noqa: BLE001
        why = e
    return _ffmpeg(path, why, 2 if stereo else 1)
