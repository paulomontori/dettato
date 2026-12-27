"""The separation in front of the pipeline, with stand-ins for Demucs and the four models."""
import numpy as np
import pytest
import soundfile as sf

from dettato import audio, cli, pipeline
from dettato import separate as S
from dettato.grouper import INSTRUMENTS

N = S.RATE
LEVEL = {"drums": 0.1, "bass": 0.2, "other": 0.3, "vocals": 0.4}        # each stem is a constant, so a mix shows what is in it


def stems(**levels):
    return {k: np.full((N, 2), v, np.float32) for k, v in {**LEVEL, **levels}.items()}


def mix(st):
    return sum(st.values())


@pytest.fixture
def model(monkeypatch):
    """A Dettato whose stages note what they heard: m.heard [(level, allowed names)], m.drum_level [level]."""
    monkeypatch.setattr(S, "check", lambda mode: None)

    class Drums:
        last_info = {}

        def transcribe(self, y):
            m.drum_level.append(round(float(y.mean()), 2))
            return [dict(onset=0.1, offset=0.2, pitch=36, velocity=0.5)]

    def pitched(self, x, batch=2, allowed=None):
        m.heard.append((round(float(x[4000:-4000].mean()), 2), None if allowed is None else [INSTRUMENTS[k] for k in allowed]))
        names = ["voice", "piano"] if allowed is None else [INSTRUMENTS[allowed[0]]]
        groups = [dict(instrument=n, program=0, notes=np.array([[0.1 * len(m.heard), 1.0, 60, 80.0]])) for n in names]
        return None, None, {"transcribed": 1, "dropped": 0, "inserted": 0}, groups, {"tuning_cents": 0.0}

    monkeypatch.setattr(pipeline.Dettato, "pitched", pitched)
    m = pipeline.Dettato(None, None, None, Drums(), "cpu")
    m.heard, m.drum_level, m.st = [], [], stems()
    m._separator = lambda y: m.st
    return m


def names(res):
    return [t.name for t in res.tracks]


def test_vocals_transcribes_everything_but_the_singing(model):
    res = model.transcribe(mix(model.st), N, separate="vocals")
    assert model.heard == [(0.6, None)] and model.drum_level == [0.6]
    assert names(res) == ["piano", "Drums"]
    assert res.info["separate"] == {"mode": "vocals", "parts": ["backing"], "voice_notes_left_out": 1}


def test_stems_are_transcribed_one_by_one(model):
    res = model.transcribe(mix(model.st), N, separate="stems")
    assert model.heard == [(0.3, None), (0.2, ["double_bass", "electric_bass", "synth_bass"])] and model.drum_level == [0.1]
    assert sorted(names(res)) == ["Drums", "double bass", "piano"]
    assert res.info["notes"]["transcribed"] == 2


def test_a_stem_without_its_instrument_on_the_list_goes_back_to_the_rest(model):
    y = mix(model.st)
    res = model.transcribe(y, N, instruments="piano", separate="stems")
    assert model.heard == [(0.6, ["piano"])] and model.drum_level == [] and names(res) == ["piano"]
    model.heard.clear()
    model.transcribe(y, N, instruments="piano,electric_bass", separate="stems")
    assert model.heard == [(0.4, ["piano"]), (0.2, ["electric_bass"])]
    model.heard.clear()
    model.transcribe(y, N, instruments="electric_bass,drums", separate="stems")      # nothing else to name the rest with
    assert model.heard == [(0.5, ["electric_bass"])]


def test_quiet_stems_are_not_transcribed(model):
    model.st = stems(bass=0.0005, drums=0.0005)
    res = model.transcribe(mix(model.st), N, separate="stems")
    assert len(model.heard) == 1 and model.drum_level == [] and res.info["drums"] == "skipped: nothing in the drum stem"
    assert res.info["separate"]["parts"] == ["other"]


def test_the_same_instrument_from_two_parts_is_one_track(model, monkeypatch):
    def pitched(self, x, batch=2, allowed=None):
        t = 0.5 if allowed is None else 0.1
        return None, None, {"transcribed": 1, "dropped": 0, "inserted": 0}, [
            dict(instrument="electric_bass", program=33, notes=np.array([[t, 1.0, 40, 80.0]]))], {}

    monkeypatch.setattr(pipeline.Dettato, "pitched", pitched)
    res = model.transcribe(mix(model.st), N, separate="stems")
    assert names(res) == ["electric bass", "Drums"] and res.tracks[0].notes[:, 0].tolist() == [0.1, 0.5]


def test_without_separation_demucs_is_not_touched(model):
    model._separator = lambda y: pytest.fail("separated")
    assert "separate" not in model.transcribe(np.zeros(N, np.float32), N).info


def test_a_voice_and_an_unknown_mode_are_refused(model, monkeypatch):
    with pytest.raises(ValueError, match="a voice cannot be"):
        model.transcribe(mix(model.st), N, instruments="piano,voice", separate="vocals")
    monkeypatch.undo()
    with pytest.raises(ValueError, match="unknown separation 'karaoke'"):
        S.check("karaoke")


def test_stereo_loading(tmp_path):
    left_right = np.stack([np.full(100, 0.25), np.full(100, -0.5)], 1)
    sf.write(tmp_path / "s.wav", left_right, 8000, subtype="FLOAT")
    sf.write(tmp_path / "m.wav", left_right[:, 0], 8000, subtype="FLOAT")
    assert np.array_equal(audio.load(tmp_path / "s.wav", stereo=True).samples, left_right.astype(np.float32))
    assert audio.load(tmp_path / "m.wav", stereo=True).samples.shape == (100, 2)
    assert audio.load(tmp_path / "s.wav").samples.shape == (100,)
    assert audio.load(tmp_path / "s.wav", stereo=True).at(16000).shape == (200, 2)


def test_missing_demucs_stops_the_run_before_the_models_load(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline.Dettato, "from_pretrained", classmethod(lambda cls, device=None: pytest.fail("the models were loaded")))
    monkeypatch.setattr(S.importlib.util, "find_spec", lambda name: None)
    song = tmp_path / "a.wav"
    song.write_bytes(b"")
    with pytest.raises(SystemExit) as e:
        cli.main([str(song), "--separate", "vocals"])
    assert "dettato[separate]" in str(e.value.code)


def test_demucs_itself_gives_the_stems(monkeypatch):
    """The real Demucs code with an untrained network: shapes, order and level, not quality."""
    pytest.importorskip("demucs")
    import demucs.pretrained
    from demucs.htdemucs import HTDemucs

    net = HTDemucs(sources=["drums", "bass", "other", "vocals"], samplerate=S.RATE, segment=2, t_layers=1, channels=8, bottom_channels=0)
    monkeypatch.setattr(demucs.pretrained, "get_model", lambda name: net)
    y = np.random.default_rng(0).normal(0, 0.1, (3 * S.RATE, 2)).astype(np.float32)
    out = S.Separator("cpu")(y)
    assert set(out) == set(S.STEMS) and all(v.shape == y.shape and np.isfinite(v).all() for v in out.values())
