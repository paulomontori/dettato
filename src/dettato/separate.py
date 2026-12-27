"""Source separation in front of the transcription (optional): Demucs splits the recording, and dettato hears the parts.

    vocals   the singing is taken out, the rest is transcribed as one recording
    stems    the singing is taken out; the drums, the bass and everything else are transcribed one by one

Needs the ``separate`` extra: pip install "dettato[separate]". The weights are Demucs' own, downloaded on first use.
"""
from __future__ import annotations

import importlib.util

import numpy as np

MODES = ("vocals", "stems")
RATE = 44100
STEMS = ("drums", "bass", "other", "vocals")
QUIET = 0.01            # a stem below 1% of the recording's level (-40 dB) is leakage: there is nothing in it to transcribe


class SeparationError(RuntimeError):
    """Separation was asked for and cannot run. The message says what to do."""


def check(mode):
    """ValueError for an unknown mode, SeparationError when Demucs is not installed. Loads nothing."""
    if mode not in MODES:
        raise ValueError(f"unknown separation {mode!r} (choose from {', '.join(MODES)})")
    if importlib.util.find_spec("demucs") is None:
        raise SeparationError('separation needs Demucs: pip install "dettato[separate]"')


class Separator:
    """Demucs (htdemucs), loaded once.

    >>> stems = Separator("cpu")(audio)     # audio (N, 2) at 44.1 kHz -> {"drums", "bass", "other", "vocals"}: (N, 2) each
    """

    def __init__(self, device="cpu", name="htdemucs"):
        from demucs.pretrained import get_model

        self.device = device
        self.model = get_model(name)
        self.model.eval()
        if self.model.samplerate != RATE or set(STEMS) - set(self.model.sources):
            raise SeparationError(f"{name} does not give {', '.join(STEMS)} at {RATE} Hz")

    def __call__(self, audio: np.ndarray) -> dict:
        import torch
        from demucs.apply import apply_model

        x = torch.from_numpy(np.ascontiguousarray(audio.T, np.float32))
        mean, std = x.mean(), x.std() + 1e-8
        with torch.no_grad():
            out = apply_model(self.model, ((x - mean) / std)[None], device=self.device, split=True, overlap=0.25)[0].cpu()
        self.model.to("cpu")                            # the GPU memory is for the transcription now
        if str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()
        if not torch.isfinite(out).all():
            raise SeparationError("the separation gave invalid audio (NaN or infinite samples)")
        return {s: (out[self.model.sources.index(s)] * std + mean).numpy().T for s in STEMS}


def level(x) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def parts(audio, stems, mode, bass=True, drums=True):
    """What to transcribe, mono at 44.1 kHz: {"backing"} for "vocals"; {"other", "bass", "drums"} for "stems", without the quiet
    ones. bass / drums = False: the recording is known to have none, so what Demucs put there belongs to another instrument (the
    left hand of a piano ends up in the bass stem) and goes back to "other"."""
    if mode == "vocals":
        return {"backing": (audio - stems["vocals"]).mean(1)}
    out = {"other": stems["other"].mean(1)}
    for name, there in (("bass", bass), ("drums", drums)):
        if there:
            out[name] = stems[name].mean(1)
        else:
            out["other"] = out["other"] + stems[name].mean(1)
    floor = QUIET * level(audio.mean(1))
    return {k: v for k, v in out.items() if level(v) > floor}
