"""Karaoke MIDI (.kar): a type 1 MIDI file with a "Soft Karaoke" header track and a "Words" track of timed text events.

In the text events "\\" starts a new screen and "/" a new line. The notes are those of ``Transcription.to_midi``.
"""
from __future__ import annotations

import io
import os

SCREEN_LINES = 4            # a new screen at least every this many lines ...
SCREEN_GAP_S = 6.0          # ... and after a pause this long


def _track(name, events):
    """events: (tick, text), any order -> a mido track of text events."""
    import mido

    tr, now = mido.MidiTrack(), 0
    tr.append(mido.MetaMessage("track_name", name=name, time=0))
    for tick, text in sorted(events, key=lambda e: e[0]):
        tr.append(mido.MetaMessage("text", text=text, time=tick - now))
        now = tick
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return tr


def to_kar(result, lyrics=None, title=None, artist=None):
    """-> mido.MidiFile. Without ``lyrics`` the file is a valid .kar whose Words track holds the title only."""
    import mido

    pm = result.to_midi()
    buf = io.BytesIO()
    pm.write(buf)
    buf.seek(0)
    mid = mido.MidiFile(file=buf)
    title = title or (lyrics.title if lyrics else "") or os.path.splitext(os.path.basename(result.source))[0]
    artist = artist or (lyrics.artist if lyrics else "")
    words = [(0, "@T" + t) for t in (title, artist) if t]
    on_screen, last = 0, None
    for line in lyrics.lines if lyrics else ():
        new = last is None or on_screen >= SCREEN_LINES or line[0][0] - last > SCREEN_GAP_S
        on_screen = 1 if new else on_screen + 1
        for i, (t, text) in enumerate(line):
            words.append((pm.time_to_tick(t), ("\\" if new else "/") + text if i == 0 else text))
            last = t
    mid.tracks[1:1] = [_track("Soft karaoke", [(0, "@KMIDI KARAOKE FILE"), (0, "@V0100")]), _track("Words", words)]
    try:                                            # players expect a one-byte Western encoding; UTF-8 only when it does not fit
        "".join(t for _, t in words).encode("cp1252")
        mid.charset = "cp1252"
    except UnicodeEncodeError:
        mid.charset = "utf-8"
    return mid


def save_kar(result, path, lyrics=None, title=None, artist=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    to_kar(result, lyrics, title, artist).save(path)
