"""dettato FILE_OR_FOLDER ... -o OUT_DIR

Writes OUT_DIR/<name>.mid (one track per instrument + a drum track) and OUT_DIR/<name>.json (a summary) for every audio file.
With -f also OUT_DIR/<name>.kar (karaoke) and OUT_DIR/<name>.musicxml (a draft score).
Folders are searched recursively and their structure is kept under OUT_DIR."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .audio import EXTENSIONS, AudioError


def gather(inputs):
    out = []
    for p in inputs:
        if os.path.isdir(p):
            for root, _, files in sorted(os.walk(p)):
                for f in sorted(files):
                    if f.lower().endswith(EXTENSIONS):
                        full = os.path.join(root, f)
                        out.append((os.path.splitext(os.path.relpath(full, p))[0], full))
        else:
            out.append((os.path.splitext(os.path.basename(p))[0], p))
    return out


FORMATS = ("mid", "kar", "musicxml")


def export_options(a, songs):
    """Check the export options before the models load -> (formats, {audio path: Lyrics})."""
    from .export import LyricsError, load_lyrics
    from .export.musicxml import check_options

    formats = [f.strip().lower() for f in a.format.split(",") if f.strip()]
    unknown = [f for f in formats if f not in FORMATS]
    if unknown or not formats:
        sys.exit(f"dettato: unknown format {', '.join(unknown) or a.format!r} (choose from {', '.join(FORMATS)})")
    if a.lyrics and "kar" not in formats:
        sys.exit("dettato: --lyrics needs the kar format (-f kar)")
    if a.lyrics and len(songs) != 1:
        sys.exit("dettato: --lyrics takes one audio file; for several, put <name>.lrc next to each <name>.<audio>")
    lyrics = {}
    try:
        if "musicxml" in formats:
            check_options(a.bpm, a.time_signature)
        if "kar" in formats:
            for _, path in songs:
                lrc = a.lyrics or os.path.splitext(path)[0] + ".lrc"
                if a.lyrics or os.path.exists(lrc):
                    lyrics[path] = load_lyrics(lrc)
                else:
                    print(f"note: no lyrics for {path} (looked for {lrc}): its .kar will have no words", flush=True)
    except (LyricsError, OSError, ValueError) as e:
        sys.exit(f"dettato: {e}")
    return formats, lyrics


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dettato", description="Audio to multi-track MIDI.")
    ap.add_argument("inputs", nargs="+", help="audio files or folders")
    ap.add_argument("-o", "--out", default="dettato_out", help="output folder (default: dettato_out)")
    ap.add_argument("--device", default=None, help="cuda, mps, cpu, cuda:1, ... (default: cuda if available, else mps, else cpu)")
    ap.add_argument("-f", "--format", default="mid", help="formats to write, comma separated: mid, kar, musicxml (default: mid)")
    ap.add_argument("--lyrics", default=None, help="kar: an .lrc file with the timed words (default: <name>.lrc next to the audio)")
    ap.add_argument("--bpm", type=float, default=None, help="musicxml: quarter notes per minute (default: estimated)")
    ap.add_argument("--time-signature", default="4/4", help="musicxml: N/4 or N/2 (default: 4/4; it is not estimated)")
    ap.add_argument("--instruments", default=None, metavar="NAMES",
                    help='the instruments in the recordings, separated by commas, e.g. "piano,electric_bass,drums": tracks are only '
                         "named with these, and drums are left out unless listed (default: any)")
    ap.add_argument("--separate", choices=("vocals", "stems"), default=None,
                    help='split the recording with Demucs first (needs "dettato[separate]"): vocals = take the singing out; '
                         "stems = also transcribe drums, bass and the rest one by one (default: no separation)")
    a = ap.parse_args(argv)
    missing = [p for p in a.inputs if not os.path.exists(p)]
    if missing:                                         # before the models load, so a mistyped path costs nothing
        sys.exit("dettato: no such file or folder: " + ", ".join(missing))
    songs = gather(a.inputs)
    if not songs:
        sys.exit("no audio files found")
    formats, lyrics = export_options(a, songs)
    from . import separate
    from .grouper import parse_instruments
    from .pipeline import Dettato, check_no_voice

    if a.instruments is not None:
        try:
            allowed, _ = parse_instruments(a.instruments)
            if a.separate:
                check_no_voice(allowed)
        except ValueError as e:
            sys.exit(f"dettato: --instruments: {e}")
    if a.separate:
        try:
            separate.check(a.separate)
        except separate.SeparationError as e:
            sys.exit(f"dettato: {e}")
    model = Dettato.from_pretrained(a.device)
    print(f"dettato: {len(songs)} file(s) on {model.device}", flush=True)
    failed = 0
    for name, path in songs:
        t0 = time.time()
        try:
            res = model.transcribe(path, instruments=a.instruments, separate=a.separate)
        except AudioError as e:                         # its message starts with the path and says why
            failed += 1
            print(f"FAILED {e}", flush=True)
            continue
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAILED {path}: {e!r}", flush=True)
            continue
        base = os.path.join(a.out, name)
        os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
        if "mid" in formats:
            res.save_midi(base + ".mid")
        if "kar" in formats:
            res.save_kar(base + ".kar", lyrics.get(path))
        if "musicxml" in formats:
            res.save_musicxml(base + ".musicxml", a.bpm, a.time_signature)
        with open(base + ".json", "w") as fh:
            json.dump(res.summary(), fh, indent=1)
        tracks = ", ".join(f"{t.name} ({len(t.notes)})" for t in res.tracks)
        print(f"{name}: {res.seconds:.0f} s in {time.time() - t0:.0f} s -> {', '.join(base + '.' + f for f in formats)}: {tracks}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
