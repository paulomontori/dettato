"""Sheet music: a Transcription -> MusicXML 4.0 (score-partwise), which MuseScore, Finale, Sibelius and Dorico open.

A transcription has the timing of the recording. A score needs beats, bars and note values, and those are estimated here
(rhythm.py), so the result is a draft to correct, not an engraving. Sounding pitch is written (no transposing parts).
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET

import numpy as np

from . import rhythm as R
from .rhythm import TPQ

MAX_VOICES = 2              # per staff; when more notes overlap the earliest-ending one is cut short, never dropped
JOIN = 6                    # ticks: ends of one chord this close are written as one end; a shorter gap to the next note is closed
TWO_STAVES = {"piano", "electric piano", "harpsichord", "harp", "celesta", "organ", "church organ", "reed organ", "accordion", "marimba"}
SHARPS = [("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0), ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0)]
FLATS = [("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0), ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0)]
VALUES = {3: ("16th", 0), 6: ("eighth", 0), 9: ("eighth", 1), 12: ("quarter", 0), 18: ("quarter", 1), 24: ("half", 0),
          36: ("half", 1), 48: ("whole", 0)}
TRIPLETS = {4: "eighth", 8: "quarter"}
# GM drum key -> staff position, notehead (other keys: the middle line, a cross)
DRUMS = {35: ("F4", ""), 36: ("F4", ""), 37: ("C5", "x"), 38: ("C5", ""), 39: ("C5", "x"), 40: ("C5", ""), 41: ("G4", ""), 42: ("G5", "x"),
         43: ("A4", ""), 44: ("D4", "x"), 45: ("B4", ""), 46: ("G5", "circle-x"), 47: ("D5", ""), 48: ("D5", ""), 49: ("A5", "x"),
         50: ("E5", ""), 51: ("F5", "x"), 52: ("A5", "x"), 53: ("F5", "diamond"), 55: ("A5", "x"), 57: ("A5", "x"), 59: ("F5", "x")}


def _meter(sig):
    m = re.fullmatch(r"(\d+)/(2|4)", str(sig))
    if not m or not 1 <= int(m.group(1)) <= 12:
        raise ValueError(f"time signature {sig!r} is not supported (use N/4 or N/2, such as 4/4 or 3/4)")
    return int(m.group(1)), int(m.group(2))


def check_options(bpm=None, time_signature="4/4"):
    """-> (beats, beat type); ValueError when either option cannot be used."""
    if bpm is not None and not 20 <= float(bpm) <= 400:
        raise ValueError("bpm must be between 20 and 400")
    return _meter(time_signature)


def _sub(parent, tag, text=None, **attr):
    e = ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attr.items()})
    if text is not None:
        e.text = str(text)
    return e


# ----------------------------------------------------------------------------- notes -> voices
def _clean(on, off, pitch):
    """One note per (onset, pitch); a note ends where the next one on its key starts. -> [[on, off, pitch]] by onset"""
    best = {}
    for a, z, p in zip(on, off, pitch):
        best[int(a), int(p)] = max(int(z), best.get((int(a), int(p)), 0))
    rows, nxt = [], {}
    for (a, p), z in sorted(best.items(), reverse=True):
        rows.append([a, min(z, nxt.get(p, z)), p])
        nxt[p] = a
    return rows[::-1]


def _voices(rows, limit=MAX_VOICES):
    """[[on, off, pitch]] -> voices, each a list of non-overlapping chords [on, off, [pitches]]."""
    chords = []
    for a, z, p in sorted(rows, key=lambda r: (r[0], -r[1], r[2])):
        if chords and chords[-1][0] == a and chords[-1][1] - z <= JOIN:
            chords[-1][2].append(p)
        else:
            chords.append([a, z, [p]])
    voices = []
    for c in chords:
        free = next((v for v in voices if v[-1][1] <= c[0]), None)
        if free is None and len(voices) < limit:
            voices.append([c])
            continue
        if free is None:
            free = min(voices, key=lambda v: v[-1][1])
            if free[-1][0] == c[0]:                               # both voices start here already: one more chord note
                free[-1][2] += c[2]
                continue
            free[-1][1] = c[0]
        free.append(c)
    for v in voices:
        for c, d in zip(v, v[1:]):
            if 0 < d[0] - c[1] < JOIN:
                c[1] = d[0]
    return voices


def _drum_voice(rows):
    """Hits have no length: each is written up to the next hit or the end of its beat."""
    at = {}
    for a, _, p in rows:
        at.setdefault(a, set()).add(p)
    ons = sorted(at)
    return [[[a, min(b, (a // TPQ + 1) * TPQ), sorted(at[a])] for a, b in zip(ons, [*ons[1:], 10 ** 9])]] if ons else []


def _pieces(a, z):
    """[a, z) inside one bar (ticks from its start) -> the note values that write it, as (length, is triplet)."""
    out = []
    while a < z:
        r = a % TPQ
        end = min(z, a - r + TPQ)
        if r in (4, 8) or (z < a - r + TPQ and z % TPQ in (4, 8)):
            n, trip = end - a, True
        elif r:
            n, trip = end - a, False
        else:
            left = (z - a) if z % TPQ not in (4, 8) else z - z % TPQ - a      # a triplet end is written inside its own beat
            n, trip = next(v for v in sorted(VALUES, reverse=True) if v <= left and (v < 48 or a % 48 == 0)), False
        out.append((n, trip))
        a += n
    return out


# ----------------------------------------------------------------------------- writing
class _Part:
    def __init__(self, pid, track, rows, fifths):
        self.id, self.name, self.drum, self.program = pid, track.name, track.is_drum, int(track.program)
        self.names = SHARPS if fifths >= 0 else FLATS
        self.keys = sorted({p for _, _, p in rows})
        if self.drum:
            self.staves = [_drum_voice(rows)]
        elif track.name.lower() in TWO_STAVES:
            self.staves = [_voices([r for r in rows if r[2] >= 60]), _voices([r for r in rows if r[2] < 60])]
        else:
            self.staves = [_voices(rows)]
        self.low = bool(rows) and float(np.median([r[2] for r in rows])) < 57
        self.end = max((c[1] for s in self.staves for v in s for c in v), default=0)

    def clef(self, staff):
        if self.drum:
            return "percussion", None
        return ("F", 4) if staff == 1 or (len(self.staves) == 1 and self.low) else ("G", 2)

    def header(self, plist, channel):
        sp = _sub(plist, "score-part", id=self.id)
        _sub(sp, "part-name", self.name)
        if self.drum:
            import pretty_midi

            for k in self.keys:
                _sub(_sub(sp, "score-instrument", id=f"{self.id}-I{k}"), "instrument-name",
                     pretty_midi.note_number_to_drum_name(k) or f"Percussion {k}")
            for k in self.keys:
                mi = _sub(sp, "midi-instrument", id=f"{self.id}-I{k}")
                _sub(mi, "midi-channel", 10)
                _sub(mi, "midi-unpitched", k + 1)
        else:
            _sub(_sub(sp, "score-instrument", id=f"{self.id}-I1"), "instrument-name", self.name)
            mi = _sub(sp, "midi-instrument", id=f"{self.id}-I1")
            _sub(mi, "midi-channel", channel)
            _sub(mi, "midi-program", self.program + 1)

    def note(self, bar, pitch, piece, voice, staff, chord=False, tie=(False, False), tuplet=None, hide=False):
        """pitch None = a rest."""
        n = _sub(bar, "note", **({"print_object": "no"} if hide else {}))
        if chord:
            _sub(n, "chord")
        head = ""
        if pitch is None:
            _sub(n, "rest")
        elif self.drum:
            place, head = DRUMS.get(pitch, ("B4", "x"))
            u = _sub(n, "unpitched")
            _sub(u, "display-step", place[0])
            _sub(u, "display-octave", place[1])
        else:
            step, alter = self.names[pitch % 12]
            q = _sub(n, "pitch")
            _sub(q, "step", step)
            if alter:
                _sub(q, "alter", alter)
            _sub(q, "octave", pitch // 12 - 1)
        length, trip = piece
        _sub(n, "duration", length)
        for on, kind in zip(tie, ("stop", "start")):
            if on:
                _sub(n, "tie", type=kind)
        if self.drum and pitch is not None:
            _sub(n, "instrument", id=f"{self.id}-I{pitch}")
        _sub(n, "voice", voice)
        value, dots = (TRIPLETS[length], 0) if trip else VALUES[length]
        _sub(n, "type", value)
        for _ in range(dots):
            _sub(n, "dot")
        if trip:
            tm = _sub(n, "time-modification")
            _sub(tm, "actual-notes", 3)
            _sub(tm, "normal-notes", 2)
            _sub(tm, "normal-type", "eighth")
        if head:
            _sub(n, "notehead", head)
        if len(self.staves) > 1:
            _sub(n, "staff", staff + 1)
        if any(tie) or (tuplet and not chord):
            nt = _sub(n, "notations")
            for on, kind in zip(tie, ("stop", "start")):
                if on:
                    _sub(nt, "tied", type=kind)
            if tuplet and not chord:
                _sub(nt, "tuplet", type=tuplet)

    def span(self, bar, a, z, t0, t1, pitches, voice, staff, hide=False):
        """The part of a chord (or rest: pitches None) [a, z) that lies in the bar [t0, t1)."""
        t = max(a, t0)
        for piece in _pieces(t - t0, min(z, t1) - t0):
            u = t + piece[0]
            tup = None
            if piece[1]:
                tup = "start" if t % TPQ == 0 else "stop" if u % TPQ == 0 else None
            for i, p in enumerate([None] if pitches is None else sorted(set(pitches))):
                self.note(bar, p, piece, voice, staff, i > 0, (False, False) if p is None else (t > a, u < z), tup, hide)
            t = u

    def bar(self, bar, t0, t1):
        first = True
        for s, voices in enumerate(self.staves):
            for k, v in enumerate(voices or [[]]):
                here = [c for c in v if c[0] < t1 and c[1] > t0]
                if k and not here:
                    continue
                if not first:
                    _sub(_sub(bar, "backup"), "duration", t1 - t0)
                first = False
                number, t = s * MAX_VOICES + k + 1, t0
                if not here:
                    n = _sub(bar, "note")
                    _sub(n, "rest", measure="yes")
                    _sub(n, "duration", t1 - t0)
                    _sub(n, "voice", number)
                    if len(self.staves) > 1:
                        _sub(n, "staff", s + 1)
                    continue
                for a, z, pitches in here:
                    if a > t:
                        self.span(bar, t, a, t0, t1, None, number, s, hide=k > 0)
                    self.span(bar, a, z, t0, t1, pitches, number, s)
                    t = min(z, t1)
                if t < t1:
                    self.span(bar, t, t1, t0, t1, None, number, s, hide=k > 0)


def to_musicxml(result, bpm=None, time_signature="4/4", title=None) -> str:
    """bpm: the tempo of the quarter note, when the estimate is off (typically by half or double)."""
    num, den = check_options(bpm, time_signature)
    per_bar = num * 4 // den
    tracks = [t for t in result.tracks if len(t.notes)]
    root = ET.Element("score-partwise", version="4.0")
    _sub(_sub(root, "work"), "work-title", title or os.path.splitext(os.path.basename(result.source))[0])
    _sub(_sub(_sub(root, "identification"), "encoding"), "software", "dettato")
    plist = _sub(root, "part-list")
    parts, fifths, tempo = [], 0, np.array([float(bpm or 120)])
    if tracks:
        N = np.concatenate([t.notes for t in tracks])
        drum = np.concatenate([np.full(len(t.notes), t.is_drum) for t in tracks])
        beats = R.beat_times(N[:, 0], N[:, 3] / 127, N[:, 1].max(), bpm)
        pos = R.to_beats(N[:, 0], beats)
        bass = np.where(drum, np.isin(N[:, 2], (35, 36)), N[:, 2] < 48)
        phase = R.downbeat(pos, N[:, 3] / 127 * (1 + 3 * bass), per_bar)
        first = int(np.floor(pos.min() + 0.125))
        bar0 = first - (first - phase) % per_bar                  # the bar line at or before the first note
        if (~drum).any():
            fifths = R.key_fifths(N[~drum, 2], np.minimum(N[~drum, 1] - N[~drum, 0], 2.0))
        for i, t in enumerate(tracks):
            on, off = R.quantize(R.to_beats(t.notes[:, 0], beats) - bar0, R.to_beats(t.notes[:, 1], beats) - bar0)
            on = np.maximum(on, 0)
            parts.append(_Part(f"P{i + 1}", t, _clean(on, np.maximum(off, on + 3), t.notes[:, 2]), fifths))
        size = per_bar * TPQ
        n_bars = max(1, -(-max(p.end for p in parts) // size))
        edge = np.interp(bar0 + per_bar * np.arange(n_bars + 1), np.arange(len(beats)), beats)
        n_in = np.diff(edge)
        tempo = np.where(n_in > 0, 60 * per_bar / np.maximum(n_in, 1e-9), np.nan)
        whole = (bar0 + per_bar * np.arange(n_bars) >= 0) & (bar0 + per_bar * np.arange(1, n_bars + 1) <= len(beats) - 1)
        tempo = np.where(whole, tempo, np.nan)
        base = 60 / float(np.median(np.diff(beats)))
        tempo = np.where(np.isfinite(tempo), tempo, base)
    else:                                                         # a score needs a part, even when nothing was heard
        from ..pipeline import Track

        parts, n_bars, size = [_Part("P1", Track("Music", 0, np.zeros((0, 4))), [], 0)], 1, per_bar * TPQ
    channels = [c for c in range(1, 17) if c != 10]
    for i, p in enumerate(parts):
        p.header(plist, channels[sum(not q.drum for q in parts[:i]) % 15])
    for pi, p in enumerate(parts):
        pe, last = _sub(root, "part", id=p.id), None
        for b in range(n_bars):
            bar = _sub(pe, "measure", number=b + 1)
            if b == 0:
                at = _sub(bar, "attributes")
                _sub(at, "divisions", TPQ)
                _sub(_sub(at, "key"), "fifths", 0 if p.drum else fifths)
                ts = _sub(at, "time")
                _sub(ts, "beats", num)
                _sub(ts, "beat-type", den)
                if len(p.staves) > 1:
                    _sub(at, "staves", len(p.staves))
                for s in range(len(p.staves)):
                    sign, line = p.clef(s)
                    cl = _sub(at, "clef", **({"number": s + 1} if len(p.staves) > 1 else {}))
                    _sub(cl, "sign", sign)
                    if line:
                        _sub(cl, "line", line)
            if pi == 0 and (last is None or abs(tempo[b] / last - 1) > 0.03):     # playback follows the performance
                last = float(tempo[b])
                if b == 0:
                    d = _sub(bar, "direction", placement="above")
                    m = _sub(_sub(d, "direction-type"), "metronome")
                    _sub(m, "beat-unit", "quarter")
                    _sub(m, "per-minute", round(last))
                    _sub(d, "sound", tempo=round(last, 2))
                else:
                    _sub(bar, "sound", tempo=round(last, 2))
            p.bar(bar, b * size, (b + 1) * size)
    ET.indent(root)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n' + ET.tostring(root, encoding="unicode") + "\n")


def save_musicxml(result, path, bpm=None, time_signature="4/4", title=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    text = to_musicxml(result, bpm, time_signature, title)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
