"""``engine="auto"`` picks FluidSynth only when it can play, else sines."""

import sys
import warnings

import pytest

import audiate
from audiate import synth


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """Sets up what the machine has: a SoundFont on disk, a ``fluidsynth`` module."""

    def make(*, soundfont, package):
        path = tmp_path / "any.sf2"
        path.write_bytes(b"")
        monkeypatch.setattr(
            synth, "default_soundfont", lambda: str(path) if soundfont else None
        )
        # None in sys.modules makes the import raise ImportError
        monkeypatch.setitem(sys.modules, "fluidsynth", object() if package else None)
        return str(path)

    return make


@pytest.mark.parametrize(
    "soundfont, package, engine",
    [
        (True, True, "fluidsynth"),
        (True, False, "sine"),
        (False, True, "sine"),
        (False, False, "sine"),
    ],
)
def test_auto_needs_the_package_and_a_soundfont(machine, soundfont, package, engine):
    machine(soundfont=soundfont, package=package)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert audiate._resolve_engine("auto") == engine
    # said only where a SoundFont goes unused
    assert ["pyFluidSynth" in str(w.message) for w in caught] == (
        [True] if soundfont and not package else []
    )


def test_render_works_with_a_soundfont_but_no_package(machine):
    import pretty_midi

    machine(soundfont=True, package=False)
    pm = pretty_midi.PrettyMIDI()
    pm.instruments.append(pretty_midi.Instrument(program=0))
    pm.instruments[0].notes.append(pretty_midi.Note(100, 69, 0.0, 0.1))
    with pytest.warns(UserWarning, match="pyFluidSynth"):
        assert audiate.render(pm, sample_rate=8000).engine == "sine"


def test_a_soundfont_the_caller_names_is_not_ignored(machine):
    path = machine(soundfont=False, package=False)
    assert audiate._resolve_engine("auto", soundfont=path) == "fluidsynth"
