"""audiate -- render a symbolic music score to audio.

Turn a score in any of several standard formats (MIDI, MusicXML, ABC,
Humdrum-``kern``, MEI, ...) into an audio waveform. The universal pivot is
**MIDI**: every input is normalized to a ``pretty_midi.PrettyMIDI`` (ingest),
then synthesized by a pluggable **engine** (``sine`` / ``fluidsynth`` /
``musescore``).

Simple things simple::

    import audiate

    audio = audiate.render("song.mid")                 # -> AudioData
    audio = audiate.render("lead_sheet.musicxml")      # auto-detects format
    audio.write("out.wav")

Complex things possible::

    # pick an engine + SoundFont explicitly
    audio = audiate.render("tune.abc", engine="fluidsynth", soundfont="MyPiano.sf2")

    # a chord chart -> backing track (needs accompy: pip install 'audiate[chords]')
    audio = audiate.render("| Dm7 | G7 | Cmaj7 |", ingest={"style": "bossa", "tempo": 140})

    # crop a score to its first minute (widened to bar lines), export notation
    first = audiate.crop("theme.mid", 0, 60, snap="downbeat")
    audiate.export(first, "theme_first_minute.musicxml")   # MuseScore or music21

    # the sung line: vocal notes in seconds, with syllables and words
    line = audiate.sung_line("song.musicxml")   # or a .mid / .kar file
    [(n.start, n.dur, n.pitch, n.syllable, n.word) for n in line]

    # register your own engine
    from audiate import register_engine

    @register_engine("my_synth")
    def my_synth(pm, *, sample_rate=44100, **opts):
        ...
        return waveform, sample_rate

This is the "score2audio" stage of a larger song->score->audio->AI-enhanced
pipeline; the AI-enhancement stage lives in ``arioso``, and chord-chart
arrangement lives in ``accompy``.
"""

import warnings

from audiate.base import AudioData
from audiate.ingest import detect_format, to_pretty_midi
from audiate.ops import crop, export
from audiate.sung import SungNote, attach_lyrics, sung_line
from audiate.registry import engines, register_engine

# Importing the synth module registers the built-in engines into ``engines``.
from audiate import synth as _synth  # noqa: F401

__all__ = [
    "render",
    "list_engines",
    "to_pretty_midi",
    "crop",
    "export",
    "sung_line",
    "SungNote",
    "attach_lyrics",
    "detect_format",
    "AudioData",
    "engines",
    "register_engine",
]

#: Default render sample rate (Hz).
DFLT_SAMPLE_RATE = 44100


def render(
    source,
    *,
    engine: str = "auto",
    sample_rate: int = DFLT_SAMPLE_RATE,
    soundfont: str = None,
    ingest: dict = None,
    **opts,
) -> AudioData:
    """Render a symbolic score to audio.

    Args:
        source: The score -- a ``pretty_midi.PrettyMIDI``, a ``music21`` stream,
            MIDI ``bytes``, a file path (``.mid``/MusicXML/ABC/``kern``/MEI), or a
            **chord chart** (iReal ``irealb://`` URL / ``| C | Am |`` / ChordPro)
            when ``accompy`` is installed.
        engine: Synthesis engine name, or ``'auto'`` (default) which picks
            ``'fluidsynth'`` when both a SoundFont and ``pyFluidSynth`` are
            available, else ``'sine'`` (with a warning when only
            ``pyFluidSynth`` is missing). With ``'auto'``, a ``soundfont`` given
            here always selects ``'fluidsynth'``.
        sample_rate: Requested output sample rate in Hz (engines that control it
            honor it; an external tool may report its own rate back).
        soundfont: Path to a ``.sf2``/``.sf3`` SoundFont (for ``fluidsynth``).
        ingest: Options for chord-chart ingest via ``accompy`` (e.g.
            ``{"style": "bossa", "tempo": 140}``); ignored for other sources.
        **opts: Extra engine-specific options.

    Returns:
        An :class:`~audiate.base.AudioData`.
    """
    pm = to_pretty_midi(source, **(ingest or {}))
    name = _resolve_engine(engine, soundfont=soundfont)
    array, sr = engines[name](pm, sample_rate=sample_rate, soundfont=soundfont, **opts)
    return AudioData(
        array=array,
        sample_rate=sr,
        source_format=detect_format(source),
        engine=name,
    )


def list_engines() -> list:
    """Return the names of the registered synthesis engines (sorted)."""
    return sorted(engines)


def _resolve_engine(engine: str, *, soundfont: str = None) -> str:
    if engine != "auto":
        if engine not in engines:
            raise ValueError(f"Unknown engine {engine!r}. Available: {list_engines()}")
        return engine
    from audiate.synth import _pyfluidsynth_problem, default_soundfont

    if (
        soundfont
    ):  # asked for by name: where pyFluidSynth is missing, the engine says so
        return "fluidsynth"
    found = default_soundfont()
    if not found:
        return "sine"
    problem = _pyfluidsynth_problem()
    if problem is None:
        return "fluidsynth"
    warnings.warn(
        f"Rendering with plain sines: the SoundFont {found!r} needs pyFluidSynth, "
        f"which cannot be imported ({problem}). Try "
        f"pip install 'audiate[fluidsynth]', see the README's system "
        f"dependencies, or pass engine='sine'.",
        stacklevel=3,
    )
    return "sine"
