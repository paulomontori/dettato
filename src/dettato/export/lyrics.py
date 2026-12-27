"""Timed lyrics from an LRC file. dettato does not hear words, so the text of a karaoke file has to come from here.

    [ti:Title] [ar:Artist] [offset:+250]     tags (offset in ms, positive = the lyrics show earlier)
    [00:12.50]A whole line                   line times: the words are spread over the line
    [00:12.50]<00:12.50>A <00:12.90>line     word times ("enhanced" LRC): used as they are
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

LINE = re.compile(r"\[(\d+):(\d{1,2}(?:[.:]\d+)?)\]")
WORD = re.compile(r"<(\d+):(\d{1,2}(?:[.:]\d+)?)>")
TAG = re.compile(r"^\s*\[([A-Za-z]+):(.*)\]\s*$")
S_PER_CHAR = 0.1            # a line is sung at no less than this pace; the rest of the gap to the next line is a pause


class LyricsError(ValueError):
    """A lyrics file that holds no timed line."""


@dataclass
class Lyrics:
    lines: list[list[tuple[float, str]]]      # per line: (seconds, text piece); the pieces joined give the line
    title: str = ""
    artist: str = ""
    tags: dict = field(default_factory=dict)


def _seconds(m, s):
    return int(m) * 60 + float(s.replace(":", "."))


def _spread(text, t0, t1):
    """The words of a line, each at a time proportional to the characters before it."""
    words = re.findall(r"\S+\s*", text)
    step = min((t1 - t0) / max(len(text), 1), S_PER_CHAR)
    out, n = [], 0
    for w in words:
        out.append((t0 + n * step, w))
        n += len(w)
    return out


def parse_lrc(text: str) -> Lyrics:
    tags, rows = {}, []
    for raw in text.lstrip("\ufeff").splitlines():
        body, stamps = raw.strip(), []
        while (m := LINE.match(body)):
            stamps.append(_seconds(*m.groups()))
            body = body[m.end():].lstrip()
        if stamps:
            rows += [(t, body, stamps[0]) for t in stamps]
        elif (m := TAG.match(raw)):
            tags[m.group(1).lower()] = m.group(2).strip()
    try:
        shift = float(tags.get("offset") or 0) / 1000
    except ValueError:
        raise LyricsError(f"the offset tag is not a number: {tags['offset']!r}") from None
    rows.sort(key=lambda r: r[0])
    lines = []
    for i, (t, body, first) in enumerate(rows):
        end = next((r[0] for r in rows[i + 1:] if r[0] > t), t + 1e9)
        marks = list(WORD.finditer(body))
        if marks:
            pieces = [(t, body[:marks[0].start()])]
            for m, nxt in zip(marks, [*marks[1:], None]):         # a repeated line keeps its word times relative to its start
                pieces.append((_seconds(*m.groups()) + t - first, body[m.end():nxt.start() if nxt else None]))
            pieces = [(a, w) for a, w in pieces if w.strip()]
        else:
            pieces = _spread(body, t, end)
        if pieces:
            lines.append([(max(0.0, a - shift), w) for a, w in pieces])
    if not lines:
        raise LyricsError("no timed lyrics found (expected LRC lines such as [00:12.50]text)")
    return Lyrics(lines, tags.get("ti", ""), tags.get("ar", ""), tags)


def load_lyrics(path) -> Lyrics:
    """An .lrc file (UTF-8, or Windows-1252 when it is not valid UTF-8)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    try:
        return parse_lrc(text)
    except LyricsError as e:
        raise LyricsError(f"{path}: {e}") from None
