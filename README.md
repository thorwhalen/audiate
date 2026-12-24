# audiate

Render a symbolic music **score** to **audio**.

Give `audiate` a score in any of several standard formats — MIDI, MusicXML, ABC,
Humdrum-`kern`, MEI — and get back an audio waveform. One call:

```python
import audiate

audio = audiate.render("song.mid")  # -> AudioData
audio.write("song.wav")
```

The name is [*audiation*](https://en.wikipedia.org/wiki/Audiation) — hearing
music in your mind. `audiate` makes a written score actually audible.

## Install

```bash
pip install audiate                 # core: MIDI in, pure-Python "sine" synth out
pip install "audiate[symbolic]"     # + MusicXML / ABC / kern / MEI (music21)
pip install "audiate[fluidsynth]"   # + SoundFont synthesis (pyFluidSynth)
pip install "audiate[all]"          # everything
```

## Quick start

```python
import audiate

# Start from any standard format — it's auto-detected
audio = audiate.render("lead_sheet.musicxml")
audio = audiate.render("tune.abc")
audio = audiate.render("bach.krn")

# ...or from objects you already have
import pretty_midi

audio = audiate.render(pretty_midi.PrettyMIDI("song.mid"))

from music21 import corpus

audio = audiate.render(corpus.parse("bach/bwv66.6"))

# The result is an AudioData
audio.array  # float32 numpy waveform
audio.sample_rate  # e.g. 44100
audio.duration_seconds
audio.to_wav_bytes()  # WAV bytes
audio.write("out.wav")  # write to disk
```

## How it works

The universal pivot is **MIDI**. Every input format is normalized to a
`pretty_midi.PrettyMIDI` (the *ingest* layer), then a pluggable *engine*
synthesizes it to audio. Adding one ingester or one engine multiplies coverage
across all the others.

```
score (MIDI / MusicXML / ABC / kern / MEI / …)
        │  ingest  (pretty_midi + music21)
        ▼
   pretty_midi.PrettyMIDI          ← the MIDI-in-the-middle pivot
        │  engine
        ▼
   AudioData (waveform + sample_rate)
```

### Engines (progressive disclosure)

| Engine | Quality | Needs | Use for |
|---|---|---|---|
| `sine` | basic | nothing (pure NumPy) | tests, CI, quick previews — always works |
| `fluidsynth` | good | FluidSynth + a SoundFont | the default once pyFluidSynth and a SoundFont are present |
| `musescore` | best | the MuseScore CLI | notation-aware audio (dynamics, articulations, repeats) |

`engine="auto"` (the default) uses `fluidsynth` when pyFluidSynth and a SoundFont are available,
otherwise falls back to `sine` (with a warning when only pyFluidSynth is missing).

```python
audio = audiate.render("song.mid", engine="fluidsynth", soundfont="MyPiano.sf2")
audio = audiate.render("score.musicxml", engine="musescore")  # highest fidelity
```

Register your own engine — it's an open registry:

```python
from audiate import register_engine


@register_engine("my_synth")
def my_synth(pm, *, sample_rate=44100, **opts):
    ...
    return waveform, sample_rate  # (np.ndarray, int)
```

## The sung line: vocal notes with lyrics

A singing voice needs one line of a score, not its audio: the vocal notes, each with its onset and duration in seconds, its MIDI pitch, the syllable sung on it and the word that syllable belongs to.

```python
import audiate

line = audiate.sung_line(
    "song.musicxml"
)  # or "song.mid", "song.kar", MIDI bytes, a music21 stream
[(n.start, n.dur, n.pitch, n.syllable, n.word, n.starts_word) for n in line][:2]
# [(0.0, 0.5, 64, 'can', 'candle', True), (0.5, 0.5, 67, 'dle', 'candle', False)]
```

The times are on the same clock as `audiate.render`, so the line lines up with the rendered accompaniment, repeats included. One line is read: a MIDI track and channel, or one part and voice of a MusicXML score; polyphony, ambiguous lyrics and unclear choices raise with the candidates named, and `part=`, `voice=`, `verse=`, `track=`, `channel=` and `chords=` choose. The full reading rules (which line, repeats and verses, syllables and words, melismas, karaoke) are in the docstring of `audiate.sung`.

`audiate.attach_lyrics(line, "Light a can-dle")` puts hand-written lyrics on the notes instead (read them with `with_lyrics=False`).

## Making a SoundFont: one-note samples to an instrument

The other direction from the `fluidsynth` engine: `audiate.sampler` writes one-note samples as a playable sampler instrument, an SF2 (what browser SoundFont synths load) and an SFZ with one WAV per note (what desktop samplers open). Each sample is played from its own key up to the midpoints with its neighbours; stereo is folded to mono.

```python
from audiate.sampler import write_instrument

paths = write_instrument({48: (c3, 44100), 60: (c4, 44100)}, "out", name="Pad")
# {'sf2': Path('out/Pad.sf2'), 'sfz': Path('out/Pad.sfz')}
```

## System dependencies

- **FluidSynth** (for the `fluidsynth` engine): `brew install fluid-synth` /
  `apt install fluidsynth`, the Python package `pyFluidSynth`, plus a SoundFont (`.sf2`/`.sf3`). Point `audiate` at
  one with `soundfont=...` or `$AUDIATE_SOUNDFONT`; good free options include
  **MuseScore_General.sf3** (MIT) and **FluidR3_GM** (MIT).
- **MuseScore** (for the `musescore` engine): the desktop app's `mscore` binary.
  Set `$AUDIATE_MUSESCORE` if it isn't on your `PATH`.

## Where it fits

`audiate` is the **score → audio** stage of a larger pipeline:

- **search** a score by metadata → *(a search facade)*
- **`audiate`** — render that score to "MIDI audio"
- **[`arioso`](https://github.com/thorwhalen/arioso)** — turn that into
  AI-enhanced audio (`arioso.enhance`)

Chord-chart *arrangement* (chords → a backing band) is
[`accompy`](https://github.com/thorwhalen/accompy)'s job; `audiate` focuses on
rendering fully-specified symbolic scores.

## License

MIT
