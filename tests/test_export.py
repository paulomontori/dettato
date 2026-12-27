"""Karaoke and MusicXML export (no weights needed)."""
import json
import xml.etree.ElementTree as ET

import mido
import numpy as np
import pytest

from dettato.export import LyricsError, load_lyrics, parse_lrc, rhythm, to_musicxml
from dettato.pipeline import Track, Transcription


def song(bpm=100.0, bars=8, jitter=0.008, drift=0.0, lead=1.3, drums=True):
    """A C major tune with bass and drums, played with a human's timing. -> (Transcription, seconds of every beat)"""
    rng = np.random.default_rng(0)
    beat = lead + np.concatenate([[0], np.cumsum(60 / (bpm * (1 + drift * np.linspace(0, 1, bars * 4 + 4))))])

    def at(b):
        return float(np.interp(b, np.arange(len(beat)), beat) + rng.normal(0, jitter))

    tune, bass, kit = [], [], []
    for b in range(bars * 4):
        for k, p in enumerate((60, 64, 67, 72) if b % 2 else (72, 67)):
            n = 4 if b % 2 else 2
            tune.append((at(b + k / n), at(b + (k + 1) / n) - 0.02, p, 80))
        if b % 4 == 0:
            bass.append((at(b), at(b + 4) - 0.05, 36, 100))
        kit += [(at(b), 0, 42, 60), (at(b), 0, 38 if b % 2 else 36, 100)]
    kit = [(a, a + 0.1, p, v) for a, _, p, v in kit]
    tracks = [Track("piano", 0, np.array(sorted(tune))), Track("electric bass", 33, np.array(bass))]
    if drums:
        tracks.append(Track("Drums", 0, np.array(sorted(kit)), True))
    return Transcription("folder/my song.wav", beat[-1], tracks), beat


def check_bars(xml):
    """Every voice of every bar fills the bar exactly, and backups return to its start. -> root"""
    root = ET.fromstring(xml.split("\n", 2)[2])
    for part in root.findall("part"):
        size = None
        for bar in part.findall("measure"):
            if (ts := bar.find("attributes/time")) is not None:
                size = int(ts.find("beats").text) * 48 // int(ts.find("beat-type").text)
            fill, open_tuplets = 0, 0
            for e in bar:
                if e.tag == "backup":
                    assert fill == size == int(e.find("duration").text)
                    fill = 0
                elif e.tag == "note" and e.find("chord") is None:
                    fill += int(e.find("duration").text)
                    for t in e.findall("notations/tuplet"):
                        open_tuplets += 1 if t.get("type") == "start" else -1
            assert fill == size and open_tuplets == 0
    return root


def notes(part):
    """(tick, duration, MIDI pitch) of the sounding notes of a part, ties joined."""
    names, out, held, t0, size = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11), [], {}, 0, 48
    for bar in part.findall("measure"):
        t = last = t0
        for e in bar:
            if e.tag == "backup":
                t -= int(e.find("duration").text)
            if e.tag != "note":
                continue
            d = int(e.find("duration").text)
            if e.find("chord") is None:
                last, t = t, t + d
            if (p := e.find("pitch")) is None:
                continue
            m = names[p.find("step").text] + int(p.findtext("alter") or 0) + 12 * (int(p.find("octave").text) + 1)
            ties = {x.get("type") for x in e.findall("tie")}
            if "stop" in ties:
                held[m][1] += d
            else:
                held[m] = [last, d, m]
                out.append(held[m])
        t0 += size
    return sorted(map(tuple, out))


# ----------------------------------------------------------------------------- lyrics and .kar
def test_lrc_lines_words_offset_and_repeats():
    ly = parse_lrc("[ti:Café Song]\n[ar:Zoë]\n[offset:500]\n[00:10.00][00:30.00]Hello world\n[00:20.00]<00:20.00>one <00:21.50>two\n")
    assert (ly.title, ly.artist) == ("Café Song", "Zoë")
    assert [round(line[0][0], 2) for line in ly.lines] == [9.5, 19.5, 29.5]
    assert ["".join(w for _, w in line) for line in ly.lines] == ["Hello world", "one two", "Hello world"]
    assert ly.lines[1][1] == (21.0, "two")
    assert 9.5 < ly.lines[0][1][0] < 11


def test_lyrics_without_times_are_refused(tmp_path):
    (tmp_path / "a.lrc").write_text("only words\n")
    with pytest.raises(LyricsError, match="a.lrc: no timed lyrics"):
        load_lyrics(tmp_path / "a.lrc")


def test_kar_keeps_the_notes_and_times_the_words(tmp_path):
    res, _ = song()
    (tmp_path / "a.lrc").write_bytes("[ti:Déjà Vu]\n[00:01.00]Naïve me\n[00:03.00]café\n[00:20.00]end".encode("cp1252"))
    res.save_kar(tmp_path / "a.kar", lyrics=load_lyrics(tmp_path / "a.lrc"))
    res.save_midi(str(tmp_path / "a.mid"))
    kar, mid = mido.MidiFile(tmp_path / "a.kar", charset="cp1252"), mido.MidiFile(tmp_path / "a.mid")
    assert kar.type == 1 and [t.name for t in kar.tracks[1:3]] == ["Soft karaoke", "Words"]
    assert [m.text for m in kar.tracks[1] if m.type == "text"][0] == "@KMIDI KARAOKE FILE"
    now, words = 0.0, []
    for m in kar.tracks[2]:
        now += mido.tick2second(m.time, kar.ticks_per_beat, 500000)
        if m.type == "text":
            words.append((round(now, 1), m.text))
    assert words[0] == (0.0, "@TDéjà Vu")
    assert [w for _, w in words[1:]] == ["\\Naïve ", "me", "/café", "\\end"]
    assert (words[1][0], words[3][0], words[4][0]) == (1.0, 3.0, 20.0)
    strip = [[m for m in t if m.type.startswith("note")] for t in mid.tracks]
    assert [[m for m in t if m.type.startswith("note")] for t in [kar.tracks[0], *kar.tracks[3:]]] == strip


def test_kar_outside_latin_is_utf8(tmp_path):
    song()[0].save_kar(tmp_path / "a.kar", lyrics=parse_lrc("[00:01.00]こんにちは"))
    assert "こんにちは".encode() in (tmp_path / "a.kar").read_bytes()


# ----------------------------------------------------------------------------- MusicXML
@pytest.mark.parametrize("bpm,drift", [(72, 0.0), (100, 0.0), (100, 0.15), (138, -0.1)])
def test_beats_follow_the_performance(bpm, drift):
    res, true = song(bpm, 16, drift=drift)
    N = np.concatenate([t.notes for t in res.tracks])
    beats = rhythm.beat_times(N[:, 0], N[:, 3], N[:, 1].max())
    err = np.abs(true[:64, None] - beats[None]).min(1)
    assert np.percentile(err, 95) < 0.04
    assert abs(60 / np.median(np.diff(beats)) / (bpm * (1 + drift / 2)) - 1) < 0.08


def test_score_has_the_written_notes():
    res, _ = song(bars=8)
    root = check_bars(to_musicxml(res))
    assert root.find("work/work-title").text == "my song"
    assert [p.text for p in root.findall("part-list/score-part/part-name")] == ["piano", "electric bass", "Drums"]
    parts = root.findall("part")
    assert parts[0].find("measure/attributes/key/fifths").text == "0" and parts[0].find("measure/attributes/staves").text == "2"
    assert notes(parts[1]) == [(48 * b, 48, 36) for b in range(8)]                   # the bass: a whole note on every bar line
    want = sorted((12 * b + k * (3 if b % 2 else 6), p) for b in range(32) for k, p in enumerate((60, 64, 67, 72) if b % 2 else (72, 67)))
    assert sorted((t, p) for t, _, p in notes(parts[0])) == want


def test_triplets_and_three_four():
    beat = 0.6
    tri = [(b * beat + k * beat / 3, b * beat + (k + 1) * beat / 3 - 0.01, 60 + 2 * k, 90 + 30 * (b % 3 == 0)) for b in range(12) for k in range(3)]
    low = [(b * beat, (b + 3) * beat - 0.02, 40, 120) for b in range(0, 12, 3)]
    res = Transcription("w.wav", 8, [Track("flute", 73, np.array(tri)), Track("cello", 42, np.array(low))])
    root = check_bars(to_musicxml(res, bpm=100, time_signature="3/4"))
    flute, cello = root.findall("part")
    assert len(flute.findall("measure")) == 4
    assert len(flute.findall(".//time-modification")) == 36 and len(flute.findall(".//tuplet")) == 24
    assert [n.text for n in cello.findall(".//note/type")] == ["half"] * 4 and len(cello.findall(".//dot")) == 4


def test_bar_lines_start_with_the_music_unless_the_weight_says_otherwise():
    beats = np.arange(1, 33)
    even = np.where(beats % 2 == 1, 1.0, 0.3)                           # the same weight on beats 1 and 3
    even[2] += 0.05
    assert rhythm.downbeat(beats + 0.01, even, 4) == 1
    pickup = np.where(beats % 4 == 2, 1.0, 0.3)                         # one light beat before the first strong one
    assert rhythm.downbeat(beats + 0.01, pickup, 4) == 2


def test_random_music_always_fills_its_bars():
    rng = np.random.default_rng(3)
    for sig in ("4/4", "3/4", "5/4", "2/2"):
        for _ in range(8):
            n = int(rng.integers(1, 200))
            on = np.sort(rng.uniform(0, 30, n))
            a = np.stack([on, on + rng.exponential(0.6, n) + 0.03, rng.integers(21, 109, n), rng.integers(1, 128, n)], 1)
            d = np.stack([on, on + 0.1, rng.integers(27, 88, n), rng.integers(1, 128, n)], 1)
            res = Transcription("r.wav", 31, [Track("piano", 0, a), Track("violin", 40, a[::3]), Track("Drums", 0, d, True)])
            check_bars(to_musicxml(res, time_signature=sig))


def test_nothing_heard_and_bad_arguments():
    empty = Transcription("e.wav", 1, [])
    check_bars(to_musicxml(empty))
    with pytest.raises(ValueError, match="6/8"):
        to_musicxml(empty, time_signature="6/8")
    with pytest.raises(ValueError, match="bpm"):
        to_musicxml(empty, bpm=0)


# ----------------------------------------------------------------------------- command line
def run_cli(monkeypatch, args):
    from dettato import cli, pipeline

    class Model:
        device = "cpu"

        def transcribe(self, path, instruments=None, separate=None):
            return song()[0]

    monkeypatch.setattr(pipeline.Dettato, "from_pretrained", classmethod(lambda cls, device=None: Model()))
    with pytest.raises(SystemExit) as e:
        cli.main(args)
    return e.value.code


def test_cli_writes_the_formats_asked_for(tmp_path, monkeypatch):
    wav, out = tmp_path / "a.wav", tmp_path / "out"
    wav.write_bytes(b"")
    (tmp_path / "a.lrc").write_text("[00:01.00]hello", encoding="utf-8")               # found next to the audio
    assert run_cli(monkeypatch, [str(wav), "-o", str(out), "-f", "mid,kar,musicxml"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["a.json", "a.kar", "a.mid", "a.musicxml"]
    assert b"hello" in (out / "a.kar").read_bytes()
    assert json.loads((out / "a.json").read_text())["tracks"][0]["name"] == "piano"
    only = tmp_path / "only"
    assert run_cli(monkeypatch, [str(wav), "-o", str(only)]) == 0
    assert sorted(p.name for p in only.iterdir()) == ["a.json", "a.mid"]


def test_cli_checks_the_export_options_before_the_models_load(tmp_path, monkeypatch):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"")
    bad = tmp_path / "bad.lrc"
    bad.write_text("no times")
    for extra, said in ((["-f", "pdf"], "pdf"), (["-f", "kar", "--lyrics", str(bad)], "no timed lyrics"),
                        (["-f", "musicxml", "--time-signature", "6/8"], "6/8"), (["-f", "musicxml", "--bpm", "0"], "bpm"),
                        (["--lyrics", str(bad)], "kar")):
        assert said in str(run_cli(monkeypatch, [str(wav), "-o", str(tmp_path / "o"), *extra]))
