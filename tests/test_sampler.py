"""``audiate.sampler``: one-note samples written as an SF2 a SoundFont synth can read, and
an SFZ with its WAVs. Moved here from ``arioso.sampler_export`` (arioso#72); the notes are
synthetic sines, so nothing here depends on how samples are made."""

import shutil
import struct

import numpy as np
import pytest

from audiate.sampler import (
    choose_fold,
    key_ranges,
    mono,
    safe_name,
    write_instrument,
    write_sf2,
)

RATE = 8000
NOTE_SECONDS = 0.5


def _freq(key):
    return 440.0 * 2 ** ((key - 69) / 12)


def _notes(keys, *, seconds=NOTE_SECONDS, rate=RATE):
    t = np.arange(int(seconds * rate)) / rate
    return {
        k: ((0.5 * np.sin(2 * np.pi * _freq(k) * t)).astype(np.float32), rate)
        for k in keys
    }


def _pitch(audio, rate):
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    return np.fft.rfftfreq(len(audio), 1 / rate)[np.argmax(spectrum)]


def _riff_chunks(data, offset=12, end=None):
    """{tag: bytes} for the chunks inside a RIFF/LIST body, LISTs flattened."""
    end = len(data) if end is None else end
    found = {}
    while offset < end:
        tag, size = (
            data[offset : offset + 4],
            struct.unpack("<I", data[offset + 4 : offset + 8])[0],
        )
        body = offset + 8
        if tag == b"LIST":
            found.update(_riff_chunks(data, body + 4, body + size))
        else:
            found[tag] = data[body : body + size]
        offset = body + size + (size % 2)
    return found


def _records(chunks_, tag, size):
    body = chunks_[tag]
    assert len(body) % size == 0, tag
    return [body[i : i + size] for i in range(0, len(body), size)]


def test_key_ranges_cover_the_keyboard_without_overlap():
    ranges = key_ranges([60, 48, 72, 50])
    covered = [k for low, high in ranges.values() for k in range(low, high + 1)]
    assert sorted(covered) == list(range(128))
    assert all(low <= root <= high for root, (low, high) in ranges.items())


def test_the_sf2_maps_each_sample_to_its_root_key_and_range(tmp_path):
    data = write_sf2(
        _notes([48, 60, 72]), tmp_path / "pad.sf2", name="Pad", program=5
    ).read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"sfbk"
    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8
    chunks_ = _riff_chunks(data)
    name, program, bank = struct.unpack("<20sHH", chunks_[b"phdr"][:24])
    assert (name.rstrip(b"\0"), program, bank) == (b"Pad", 5, 0)
    shdr = [struct.unpack("<20sIIIIIBbHH", r) for r in _records(chunks_, b"shdr", 46)]
    assert [h[6] for h in shdr[:-1]] == [48, 60, 72] and shdr[-1][0].startswith(b"EOS")
    assert all(h[2] - h[1] == NOTE_SECONDS * RATE and h[5] == RATE for h in shdr[:-1])
    pcm = np.frombuffer(chunks_[b"smpl"], dtype="<i2")
    start, end = shdr[1][1], shdr[1][2]
    assert _pitch(pcm[start:end].astype(float), RATE) == pytest.approx(
        _freq(60), rel=0.02
    )
    igen = [struct.unpack("<HBB", r) for r in _records(chunks_, b"igen", 4)]
    assert [(lo, hi) for op, lo, hi in igen if op == 43] == [
        (0, 54),
        (55, 66),
        (67, 127),
    ]


@pytest.mark.parametrize("name", ["Pad", "Rhodes Piano", "A very long instrument name"])
def test_the_sf2_is_structurally_valid(tmp_path, name):
    data = write_sf2(
        _notes([48, 60, 72]), tmp_path / "x.sf2", name=name, release=0.5
    ).read_bytes()
    chunks_ = _riff_chunks(data)
    assert len(chunks_[b"INAM"]) % 2 == 0 and chunks_[b"INAM"].endswith(b"\0")
    assert struct.unpack("<HH", chunks_[b"ifil"]) == (2, 1)
    for bag, gen in [(b"pbag", b"pgen"), (b"ibag", b"igen")]:
        gens = _records(chunks_, gen, 4)
        assert gens[-1] == bytes(4), f"{gen} terminal record"
        # the terminal bag points at the terminal generator
        assert struct.unpack("<HH", _records(chunks_, bag, 4)[-1]) == (
            len(gens) - 1,
            0,
        ), bag
    for tag in (b"pmod", b"imod"):
        assert chunks_[tag] == bytes(10)
    shdr = [struct.unpack("<20sIIIIIBbHH", r) for r in _records(chunks_, b"shdr", 46)]
    assert len({h[0] for h in shdr}) == len(shdr)  # distinct sample names
    pcm = np.frombuffer(chunks_[b"smpl"], dtype="<i2")
    for h in shdr[:-1]:
        start, end, loop_start, loop_end = h[1:5]
        assert start <= loop_start < loop_end <= end
        assert not pcm[end : end + 46].any() and len(pcm[end : end + 46]) == 46  # pad
    igen = [struct.unpack("<HH", r) for r in _records(chunks_, b"igen", 4)]
    bags = [struct.unpack("<HH", r)[0] for r in _records(chunks_, b"ibag", 4)]
    zones = [igen[a:b] for a, b in zip(bags, bags[1:])]
    assert len(zones) == 3
    for i, zone in enumerate(zones):
        ops = [op for op, _ in zone]
        assert (
            ops[0] == 43 and ops[-1] == 53 and zone[-1][1] == i
        )  # keyRange first, sampleID last
        assert (
            dict(zone)[38] == struct.unpack("<H", struct.pack("<h", -1200))[0]
        )  # 0.5 s


@pytest.mark.skipif(shutil.which("fluidsynth") is None, reason="needs FluidSynth")
@pytest.mark.parametrize("name", ["Pad", "Rhodes Piano"])  # both INAM parities
def test_fluidsynth_plays_each_key_at_its_pitch(tmp_path, name):
    import subprocess

    import mido
    import soundfile as sf

    sf2 = write_sf2(_notes([48, 60, 72]), tmp_path / "x.sf2", name=name)
    midi = mido.MidiFile()
    track = mido.MidiTrack()
    midi.tracks.append(track)
    played = [60, 66, 72]  # 66 is 60's sample, shifted
    for key in played:
        track.append(mido.Message("note_on", note=key, velocity=100, time=0))
        track.append(mido.Message("note_off", note=key, time=480))
    midi.save(tmp_path / "t.mid")
    out = tmp_path / "out.wav"
    run = subprocess.run(
        [
            "fluidsynth",
            "-ni",
            "-q",
            "-r",
            "44100",
            "-F",
            str(out),
            str(sf2),
            str(tmp_path / "t.mid"),
        ],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    assert "Rejecting" not in run.stderr + run.stdout, run.stderr
    audio, rate = sf.read(out)
    audio = audio.mean(axis=1) if audio.ndim > 1 else audio
    for i, key in enumerate(played):
        segment = audio[int((i * 0.5 + 0.05) * rate) : int((i * 0.5 + 0.4) * rate)]
        assert _pitch(segment, rate) == pytest.approx(_freq(key), rel=0.02), key


def test_the_instrument_folder_has_sf2_sfz_and_wavs(tmp_path):
    paths = write_instrument(_notes([60, 64]), tmp_path, name="Rhodes Piano")
    assert paths["sf2"].name == "Rhodes Piano.sf2" and paths["sf2"].is_file()
    sfz = paths["sfz"].read_text()
    assert "pitch_keycenter=60 lokey=0 hikey=62 sample=Rhodes Piano/060.wav\n" in sfz
    assert (tmp_path / "Rhodes Piano" / "064.wav").is_file()


def test_unknown_formats_are_refused_before_writing(tmp_path):
    with pytest.raises(ValueError, match="unknown formats"):
        write_instrument({60: (np.zeros(10), RATE)}, tmp_path, formats=["dspreset"])
    assert not list(tmp_path.iterdir())


def test_release_reaches_every_format_and_odd_names_are_safe(tmp_path):
    paths = write_instrument(_notes([40, 45]), tmp_path, name="Bass / Sub", release=1.5)
    assert "ampeg_release=1.5" in paths["sfz"].read_text()
    assert paths["sf2"].name == "Bass _ Sub.sf2" and paths["sf2"].is_file()
    igen = _riff_chunks(paths["sf2"].read_bytes())[b"igen"]
    gens = [struct.unpack("<Hh", igen[i : i + 4]) for i in range(0, len(igen), 4)]
    assert (38, round(1200 * np.log2(1.5))) in gens
    assert safe_name("..") == "instrument"


def test_stereo_folds_to_mid_or_to_left_when_the_mid_would_cancel():
    ((left, rate),) = _notes([60]).values()
    in_phase, anti = np.stack([left, left], axis=1), np.stack([left, -left], axis=1)
    assert choose_fold([in_phase]) == "mid" and choose_fold([anti]) == "left"
    assert choose_fold([in_phase, in_phase, in_phase, anti]) == "mid"  # judged together
    folded = mono(anti)
    assert folded.ndim == 1 and np.abs(folded).max() > 0.4
    assert _pitch(mono(in_phase), rate) == pytest.approx(_freq(60), rel=0.02)
    with pytest.raises(ValueError, match="fold"):
        mono(in_phase, fold="right")
