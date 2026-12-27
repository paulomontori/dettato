# Code review and improvements

A review of all of `src/dettato`, the tests and the workflow, at commit `097b0bd` (2.0.1).

**How to read it:** "reproduced" means the project's code was run and showed the problem (with stand-in models, not the released
weights). "By reading" means it follows from the code and was not run. Nothing here was measured on a Mac or a GPU.
The findings are **documented, not fixed**. Only the export (last section) was implemented.

## High priority

### 1. Memory on Macs (MPS) grows with the length of the song
*Buffer size reproduced; the effect on a Mac by reading.* `pipeline.py` (`Dettato.pitched`), `transcriber/core.py`

- The three tap buffers take **9.7 MB per second of audio**: 2.3 GB at 4 minutes and 3.5 GB at 6 minutes.
- Above 250 s they move to host memory, but only on CUDA. On MPS they always stay on the device.
- Added to the 5.6 GB peak measured on 30 s clips ([upstream issue 3](https://github.com/kobimusic/dettato/issues/3)), the estimate
  is about 7.6 GB for 4 minutes and 8.8 GB for 6 minutes. An 8 GB Mac is unlikely to fit that.
- **Extending the host buffers to MPS is not enough.** On a Mac the CPU and the GPU share the same memory: it gets around the MPS
  allocation limit, but the total stays the same.

Proposed fix, in order:
1. Use `batch=1` on MPS. In the same 30 s test it ran at the same speed and peaked at 3.3 GB instead of 5.6 GB.
2. Call `torch.mps.empty_cache()` where only `torch.cuda.empty_cache()` is called today.
3. Stop holding the hidden state of the whole song: accumulate it only at the notes. `gather_hidden_2pass`
   (`evidence/features.py`) already does this for the repairer, at the cost of a second pass; the grouper has no equivalent.
4. Measure the peak with 4 and 6 minute songs on an 8 GB Mac before releasing.

The attention in the drum model (`SongAttention` and `OrchestralExpert`) spans the whole song and is worth checking too. If MPS
materialises the attention matrix, its cost grows with the square of the length. This is a guess, not a measurement.

### 2. Long recordings exhaust memory on every device
*Calculated from the rate in finding 1.* One hour of audio needs about 35 GB for the buffers alone, with no warning.
**Fix:** step 3 above, or process the recording in sections. Until then, estimate the memory and warn before starting.

### 3. Files with the same name overwrite each other
*Reproduced.* `cli.py` (`gather`). `a.mp3` and `a.wav` in one folder both write `a.mid`. The second replaces the first, and the run
ends as a success. **Fix:** detect the collision before the models load and keep the extension in the output name.

### 4. One write error stops the whole batch
*Reproduced.* `cli.py` (`main`). Writing happens outside the `try`, so a full disk or a file open in another program also loses the
files after it. **Fix:** write inside the `try` and count the file as failed. This applies to `.kar` and `.musicxml` too.

## Medium priority

### 5. Timpani play as toms and cymbals
*Program 0 in the MIDI file reproduced; the sound by reading.* `pipeline.py` (`Transcription.to_midi`). The orchestral model writes
timpani on keys 41 to 53, as the "Orchestra" kit does (program 48 in GS / GM2). The file always gets program 0, the standard kit,
where those keys are toms, hi-hats and cymbals. **Fix:** write program 48 when `info["drums"]["model"]` is `orchestral`. The
MusicXML output has the same limitation.

### 6. Notes lost at the edges of the 8 s windows
*Reproduced with a stand-in model; how often it happens is unknown.* `evidence/repair.py` (`edits`). The windows do not overlap, and
a note whose corrected onset leaves its window is dropped. A note at 8.002 s corrected by -5 ms disappears, and so does one at the
very start of the audio. **Fix:** clamp the onset at zero and accept a small margin at the edges, with deduplication. Measure it on
the benchmark first: the drop may have been part of how the model was evaluated.

### 7. More than 15 instruments share MIDI channels
*Reproduced with 18 tracks.* The 16th track reuses the channel of the 1st, so the two fight over one sound.
**Fix:** warn, or use several MIDI ports.

### 8. The weights are not pinned to a version
*By reading.* `hub.py`. `fetch` takes a `revision`, but no caller passes one. If the weights change on the Hub, the same package
version gives other results or stops loading. **Fix:** pin one commit per model.

### 9. The tests do not run in CI
*By reading.* The only workflow is `publish.yml`, which uploads to PyPI without running `pytest`. **Fix:** a workflow on push and pull
request (Linux, Windows and macOS; Python 3.10 to 3.13), and make publishing depend on it. Pin the actions of the publish job by SHA.

### 10. Licence of the training data
The README puts the code and weights under Apache-2.0, but some training data of the grouper and the drum model has non-commercial
terms, and the author has not yet answered [upstream issue 8](https://github.com/kobimusic/dettato/issues/8). Clarify this before
any commercial use.

## Low priority

| # | Where | Problem | Fix |
|---|---|---|---|
| 11 | `audio.py` | ffmpeg reads `.aac`, but the folder search skips it (reproduced) | Add it to `EXTENSIONS` |
| 12 | `cli.py` | Every run starts over, and there is no progress within a song | `--skip-existing` and a progress callback |
| 13 | `drums/infer.py` | The three orchestral models always run, even on music with a drum kit | Look into a lighter router |
| 14 | `drums/infer.py`, `grouper/core.py` | The weights are checked with `assert`, which `python -O` removes | Raise exceptions |
| 15 | `pipeline.py` | `info["drums"]` is a dict or a string, depending on the case | Always a dict, with a `skipped` field |
| 16 | `grouper/core.py` | Velocity comes from the model's confidence, not from how hard the note was played | Document it; estimate it from the attack energy |
| 17 | `grouper/decode.py` | `absorb_small` takes `on` and `off` and does not use them | Remove them |
| 18 | `transcriber/model.py`, `grouper/model.py`, `grouper/front.py` | `PitchMix` and the HCQT computation are duplicated | Move them to a shared module |
| 19 | tests | Without the weights 10 tests are skipped, and nothing runs the whole pipeline | A test with small random networks |

## About the "quantized" MIDI in upstream issue 6

The MIDI is not aligned to a musical grid. The model works in 20 ms frames with interpolation, and the repairer corrects onsets in
5 ms steps, so smaller differences can be lost. This is a plausible explanation, not a proven one. To test it, measure the onset error
on pairs of synthetic notes with a known delay.

## Implemented: `.kar` and MusicXML export

```bash
dettato song.mp3 -o out/ -f mid,kar,musicxml
dettato song.mp3 -f kar --lyrics song.lrc
dettato waltz.mp3 -f musicxml --time-signature 3/4 --bpm 90
```

The code is in `src/dettato/export/` and the tests in `tests/test_export.py`. Without `-f` the output is still `.mid` and `.json` only.

Limits and next steps:
- **Lyrics** are not recognised from the audio; they come from a timed `.lrc`. Without word times, the words are spread over the line by
  character count. A next step is speech recognition with word times, which could also put the words in the score.
- **The time signature** is not detected (4/4 by default), and only N/4 and N/2 are supported: no 6/8 or other compound meters.
- **The tempo** can come out at half or double; `--bpm` corrects it.
- **Note values** go down to sixteenths and eighth triplets. A staff has at most two voices; beyond that durations are shortened, but no
  pitch is dropped.
- **Transposing instruments** are written at sounding pitch, and the key does not change within a piece.
- **The first beat of the bar** is estimated from where the bass and the kick fall, and can be wrong in music without a clear pulse.

Tried with the released weights on one synthesised 24 s clip (piano, bass and drum kit, 100 BPM, C major) on a CPU: all 108 pitched notes
were found with no extra ones (median onset error 5.5 ms), and the score had the right tempo, key and bar lines. The instruments were
not named correctly: the piano came out as electric piano and electric guitar, and the bass was put in the electric piano track. A
synthesised clip says little about real recordings, and the files have not been opened in a score editor or a karaoke player.
