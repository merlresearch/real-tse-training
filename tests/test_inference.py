# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
# SPDX-License-Identifier: MIT

"""Exercise inference contracts with tiny audio fixtures and a predictable model."""

import pickle
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml
from torch import nn
from torchaudio.functional import resample

from real_tse_training import cli as package_cli
from real_tse_training.inference import cli as inference_cli
from real_tse_training.inference import inference as inf


class IdentitySeparator(nn.Module):
    """Return the mixture and record how often enrollment embeddings are computed."""

    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.embedding_calls = 0
        self.input_lengths = []

    def speaker_model(self, enrollment):
        self.embedding_calls += 1
        return enrollment, enrollment

    def forward(self, mixture, enrollment, embeddings):
        self.input_lengths.append(mixture.shape[-1])
        return mixture


class RecordingSeparator(IdentitySeparator):
    """Record model inputs and return an attenuated mixture for scale checks."""

    def __init__(self, gain=1.0):
        super().__init__()
        self.gain = gain
        self.inputs = []
        self.enrollment = None

    def speaker_model(self, enrollment):
        self.enrollment = enrollment.clone()
        return super().speaker_model(enrollment)

    def forward(self, mixture, enrollment, embeddings):
        self.inputs.append(mixture.clone())
        torch.testing.assert_close(enrollment, self.enrollment)
        return super().forward(mixture, enrollment, embeddings) * self.gain


@pytest.fixture
def window_config():
    """Use small windows that satisfy the real STFT minimum length."""
    return {
        "mode": "windowed",
        "window_length_samples": 512,
        "hop_length_samples": 256,
        "window_type": "ones",
        "flatten_edge_weights": True,
        "gain_matching": {
            "enabled": True,
            "overlap_energy_threshold": 0.0001,
            "dont_apply_gain_below_threshold": True,
            "clamp_min": 0.8,
            "clamp_max": 1.25,
            "ema_alpha": 0.9,
        },
    }


def write_tone(path, rate=16000, channels=1, *, format=None, subtype=None):
    """Write a short nonconstant signal, optionally stereo and at another rate."""
    samples = 0.2 * np.sin(2 * np.pi * 440 * np.arange(rate // 10) / rate) + 0.03
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        path,
        np.column_stack([samples] * channels) if channels > 1 else samples,
        rate,
        format=format,
        subtype=subtype,
    )
    return path


def write_manifests(tmp_path, keys=("utterance",)):
    """Pair keys with a reusable waveform in two SCP files."""
    audio = write_tone(tmp_path / "audio with spaces.wav")
    paths = [tmp_path / name for name in ("mixtures.scp", "enrollments.scp")]
    for path in paths:
        path.write_text("".join(f"{key} {audio}\n" for key in keys))
    return paths


def write_input_source(tmp_path, name, input_format, keys=("nested/b.WAV", "a.wav")):
    """Write distinct audio for one input, exposed as a directory or relative-path SCP."""
    directory = tmp_path / name
    entries = {key: write_tone(directory / key) for key in keys}
    if input_format == "directory":
        return directory, entries
    scp = tmp_path / f"{name}.scp"
    scp.write_text("".join(f"{key} {path.relative_to(tmp_path).as_posix()}\n" for key, path in entries.items()))
    return scp, entries


@pytest.mark.parametrize("wrapped", [False, True])
def test_load_model_loads_weights_and_ignores_unused_buffers(tmp_path, monkeypatch, wrapped):
    source = nn.Linear(2, 1)
    state = dict(source.state_dict())
    for name in (
        "speaker_model.preEmphasis.flipped_filter",
        "speaker_model.spk_encoder.spectrogram.window",
        "speaker_model.spk_encoder.mel_scale.fb",
    ):
        state[name] = torch.zeros(1)

    checkpoint = tmp_path / "model.ckpt"
    torch.save({"state_dict": state, "epoch": 1} if wrapped else state, checkpoint)
    monkeypatch.setattr(inf, "BSRNNTSE", lambda: nn.Linear(2, 1))

    loaded = inf.load_model(checkpoint, torch.device("cpu"))

    assert not loaded.training
    assert all(parameter.device == torch.device("cpu") for parameter in loaded.parameters())
    for key, value in source.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[key])


@pytest.mark.parametrize(
    "state, expected_detail",
    [
        pytest.param({}, "Missing key", id="empty"),
        pytest.param({"weight": torch.zeros(1, 2)}, "bias", id="missing-parameter"),
        pytest.param(
            {"weight": torch.zeros(1, 2), "bias": torch.zeros(1), "extra": torch.zeros(1)},
            "Unexpected key",
            id="unexpected-parameter",
        ),
        pytest.param(
            {"weight": torch.zeros(2, 2), "bias": torch.zeros(1)},
            "size mismatch",
            id="wrong-shape",
        ),
        pytest.param(
            {"weight": "not a tensor", "bias": torch.zeros(1)},
            "Tensor-like",
            id="non-tensor-parameter",
        ),
    ],
)
def test_load_model_keeps_strict_loading(tmp_path, monkeypatch, state, expected_detail):
    path = tmp_path / "mismatched.ckpt"
    torch.save(state, path)
    monkeypatch.setattr(inf, "BSRNNTSE", lambda: nn.Linear(2, 1))

    with pytest.raises(RuntimeError, match="does not match the BSRNNTSE") as error:
        inf.load_model(path, torch.device("cpu"))

    assert str(path) in str(error.value)
    assert expected_detail in str(error.value)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) in str(error.value)


@pytest.mark.parametrize("contents", ["corrupt", "serialized-model"])
def test_load_model_uses_tensor_only_deserialization(tmp_path, monkeypatch, contents):
    path = tmp_path / "unsupported.ckpt"
    if contents == "corrupt":
        path.write_bytes(b"not a torch checkpoint")
    else:
        torch.save(nn.Linear(2, 1), path)

    monkeypatch.setattr(inf, "BSRNNTSE", lambda: pytest.fail("Deserialization must fail before constructing the model"))

    # torch.load reports decoding failures directly; load_model does not wrap them.
    with pytest.raises(pickle.UnpicklingError):
        inf.load_model(path, torch.device("cpu"))


def test_load_model_reports_device_transfer_failure(tmp_path, monkeypatch):
    model = nn.Linear(2, 1)
    path = tmp_path / "model.ckpt"
    torch.save(model.state_dict(), path)
    monkeypatch.setattr(inf, "BSRNNTSE", lambda: model)

    device = torch.device("cuda:1")
    failure = RuntimeError("device transfer failed")

    def reject_device(requested_device):
        assert requested_device == device
        raise failure

    monkeypatch.setattr(model, "to", reject_device)

    with pytest.raises(RuntimeError, match="Cannot move BSRNNTSE") as error:
        inf.load_model(path, device)

    assert str(path) in str(error.value)
    assert str(device) in str(error.value)
    assert error.value.__cause__ is failure


@pytest.mark.parametrize("mixture_format", ["directory", "scp"])
@pytest.mark.parametrize("enrollment_format", ["directory", "scp"])
def test_pairs_preserve_relative_paths_and_sort(tmp_path, mixture_format, enrollment_format):
    mixtures, mixture_entries = write_input_source(tmp_path, "mix", mixture_format)
    enrollments, enrollment_entries = write_input_source(tmp_path, "enr", enrollment_format)
    output = tmp_path / "output"

    assert inf.pair_inputs(mixtures, enrollments, output) == [
        ("a.wav", mixture_entries["a.wav"], enrollment_entries["a.wav"], output / "a.wav"),
        ("nested/b.WAV", mixture_entries["nested/b.WAV"], enrollment_entries["nested/b.WAV"], output / "nested/b.wav"),
    ]
    for source in (mixtures, enrollments):
        if source.is_dir():
            with pytest.raises(ValueError, match="outside all input directory trees"):
                inf.pair_inputs(mixtures, enrollments, source / "output")


@pytest.mark.parametrize("directory_role", ["mixtures", "enrollments"])
@pytest.mark.parametrize("output_location", ["root", "nested"])
def test_mixed_inputs_reject_output_inside_directory(tmp_path, directory_role, output_location):
    mixtures, _ = write_input_source(tmp_path, "mix", "directory" if directory_role == "mixtures" else "scp")
    enrollments, _ = write_input_source(tmp_path, "enr", "directory" if directory_role == "enrollments" else "scp")
    directory = mixtures if directory_role == "mixtures" else enrollments
    output = directory if output_location == "root" else directory / "output"

    with pytest.raises(ValueError, match="outside all input directory trees"):
        inf.pair_inputs(mixtures, enrollments, output)


@pytest.mark.parametrize("directory_role", ["mixtures", "enrollments"])
def test_mixed_inputs_require_exact_keys(tmp_path, directory_role):
    directory, _ = write_input_source(tmp_path, "directory", "directory", keys=("nested/b.WAV",))
    scp, _ = write_input_source(tmp_path, "manifest audio", "scp", keys=("nested/b.wav",))
    mixtures, enrollments = (directory, scp) if directory_role == "mixtures" else (scp, directory)

    with pytest.raises(ValueError, match="Input keys differ") as error:
        inf.pair_inputs(mixtures, enrollments, tmp_path / "output")

    assert "'nested/b.WAV'" in str(error.value)
    assert "'nested/b.wav'" in str(error.value)


def test_directory_loader_preserves_keys_and_ignores_other_files(tmp_path):
    directory, entries = write_input_source(tmp_path, "audio", "directory")
    (directory / "notes.txt").write_text("not audio")
    (directory / "folder.wav").mkdir()

    assert inf.read_directory_entries(directory) == entries
    assert list(inf.read_directory_entries(directory)) == ["a.wav", "nested/b.WAV"]
    assert inf.read_entries(directory) == entries


@pytest.mark.parametrize("uppercase", [False, True])
@pytest.mark.parametrize(
    "extension, audio_format, subtype",
    [
        ("wav", "WAV", "PCM_16"),
        ("flac", "FLAC", "PCM_16"),
        ("mp3", "MP3", "MPEG_LAYER_III"),
        ("ogg", "OGG", "VORBIS"),
        ("aif", "AIFF", "PCM_16"),
        ("aiff", "AIFF", "PCM_16"),
    ],
)
def test_directory_discovers_and_decodes_common_audio_formats(tmp_path, extension, audio_format, subtype, uppercase):
    directory = tmp_path / "audio"
    key = f"nested/tone.{extension.upper() if uppercase else extension}"
    path = write_tone(directory / key, format=audio_format, subtype=subtype)
    (directory / "notes.txt").write_text("not audio")

    assert inf.read_directory_entries(directory) == {key: path}
    decoded, rate = sf.read(path, dtype="float32", always_2d=True)
    assert rate == inf.SAMPLE_RATE
    assert len(decoded) > 0
    expected = torch.from_numpy(decoded.T)
    expected = expected - expected.mean()
    torch.testing.assert_close(inf.read_audio(path), expected)


@pytest.mark.parametrize("input_format", ["directory", "scp"])
def test_input_loaders_reject_empty_inputs(tmp_path, input_format):
    source = tmp_path / "empty"
    if input_format == "directory":
        source.mkdir()
        (source / "notes.txt").write_text("not audio")
        loader = inf.read_directory_entries
        expected = "at least one audio file in the directory tree"
    else:
        source.write_text("\n  \n")
        loader = inf.read_scp_entries
        expected = "at least one 'key audio-path' row"

    for read in (loader, inf.read_entries):
        with pytest.raises(ValueError, match="No audio entries") as error:
            read(source)
        assert str(source) in str(error.value)
        assert expected in str(error.value)


def test_scp_paths_resolve_relative_to_manifest(tmp_path):
    audio = write_tone(tmp_path / "audio with spaces.wav")
    scp = tmp_path / "input.scp"
    scp.write_text("\nkey audio with spaces.wav\n")
    assert inf.read_scp_entries(scp) == {"key": audio}
    assert inf.read_entries(scp) == {"key": audio}
    scp.write_text("key audio.wav\nkey other.wav\n")
    with pytest.raises(ValueError, match="Duplicate SCP key") as error:
        inf.read_entries(scp)
    assert f"{scp}:2" in str(error.value)
    assert "'key'" in str(error.value)
    assert "audio.wav" in str(error.value)
    assert "other.wav" in str(error.value)


def test_scp_error_reports_invalid_row_and_expected_format(tmp_path):
    scp = tmp_path / "input.scp"
    scp.write_text("\nmissing_audio_path\n")

    with pytest.raises(ValueError) as error:
        inf.read_entries(scp)

    assert f"{scp}:2" in str(error.value)
    assert "'missing_audio_path'" in str(error.value)
    assert "expected 'key audio-path'" in str(error.value)


def test_scp_loader_reports_invalid_utf8(tmp_path):
    scp = tmp_path / "invalid.scp"
    scp.write_bytes(b"key \xff.wav\n")

    with pytest.raises(ValueError, match="not valid UTF-8 text") as error:
        inf.read_scp_entries(scp)
    assert str(scp) in str(error.value)


@pytest.mark.parametrize(
    "key, filename",
    [
        ("utterance", "utterance.wav"),
        ("nested/example.flac", "nested/example.wav"),
        ("nested/example.WAV", "nested/example.wav"),
        ("nested/track.v2.mp3", "nested/track.v2.wav"),
    ],
)
def test_pair_inputs_preserves_key_and_replaces_output_extension(tmp_path, key, filename):
    mixtures, enrollments = write_manifests(tmp_path, keys=(key,))
    pairs = inf.pair_inputs(mixtures, enrollments, tmp_path / "out")

    assert len(pairs) == 1
    assert pairs[0][0] == key
    assert pairs[0][-1] == tmp_path / "out" / filename


@pytest.mark.parametrize(
    "keys",
    [
        ("../escape",),
        ("/absolute",),
        ("x", "x.wav"),
        ("nested/x.mp3", "nested/x.flac"),
        ("x.flac", "x.wav"),
        ("x.WAV", "x.wav"),
    ],
)
def test_pair_inputs_rejects_unsafe_or_colliding_output_keys(tmp_path, keys):
    mixtures, enrollments = write_manifests(tmp_path, keys)
    with pytest.raises(ValueError, match="Unsafe") as error:
        inf.pair_inputs(mixtures, enrollments, tmp_path / "out")
    assert str(tmp_path / "out") in str(error.value)
    assert all(repr(key) in str(error.value) for key in keys)
    assert "expected" in str(error.value)


def test_pair_inputs_rejects_mismatch_missing_and_source_overwrite(tmp_path):
    mixtures, enrollments = write_manifests(tmp_path)
    enrollments.write_text("different missing.wav\n")
    with pytest.raises(ValueError, match="Input keys differ"):
        inf.pair_inputs(mixtures, enrollments, tmp_path / "out")
    enrollments.write_text("utterance missing.wav\n")
    with pytest.raises(ValueError, match="Missing audio"):
        inf.pair_inputs(mixtures, enrollments, tmp_path / "out")
    audio = write_tone(tmp_path / "out/utterance.wav")
    for scp in (mixtures, enrollments):
        scp.write_text(f"utterance {audio}\n")
    with pytest.raises(ValueError, match="would overwrite an input") as error:
        inf.pair_inputs(mixtures, enrollments, tmp_path / "out")
    assert str(audio) in str(error.value)


def test_audio_preprocessing_and_reuse(tmp_path):
    path = write_tone(tmp_path / "stereo.wav", rate=8000, channels=2)
    with pytest.warns(UserWarning, match="2 channels. Averaging to mono"):
        audio = inf.read_audio(path)
    assert audio.shape == (1, 1600)
    assert abs(audio.mean().item()) < 1e-6
    assert 0.18 < audio.abs().max().item() < 0.22
    with pytest.warns(UserWarning, match="2 channels. Averaging to mono"):
        normalized = inf.read_audio(path, normalize_input=True)
    assert normalized.abs().max().item() == pytest.approx(inf.PCM_PEAK)
    torch.testing.assert_close(normalized, inf.peak_normalize(audio))
    assert not inf.reusable_wav(path)
    assert inf.reusable_wav(write_tone(tmp_path / "mono.wav"))
    assert not inf.reusable_wav(tmp_path / "missing.wav")
    path.write_text("corrupt")
    assert not inf.reusable_wav(path)


@pytest.mark.parametrize(
    "source_rate, frames, expected_length",
    [(32000, 5, 3), (32000, 7, 4), (44100, 1000, 363), (44100, 1003, 364), (8000, 5, 10)],
)
def test_read_audio_preserves_resampler_length_and_waveform(monkeypatch, source_rate, frames, expected_length):
    samples = np.random.default_rng(42).normal(size=(frames, 1)).astype(np.float32)
    monkeypatch.setattr(sf, "read", lambda *args, **kwargs: (samples, source_rate))
    expected = resample(torch.from_numpy(samples.T), source_rate, inf.SAMPLE_RATE)
    expected = expected - expected.mean()

    actual = inf.read_audio(Path("synthetic.wav"))

    assert actual.shape == (1, expected_length)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_read_audio_keeps_resampler_output_without_padding_or_trimming(monkeypatch):
    samples = np.linspace(-0.2, 0.3, 1000, dtype=np.float32).reshape(-1, 1)
    monkeypatch.setattr(sf, "read", lambda *args, **kwargs: (samples, 48000))
    resampled = torch.linspace(-0.2, 0.3, 332).unsqueeze(0)

    def resample_audio(audio, source_rate, target_rate):
        torch.testing.assert_close(audio, torch.from_numpy(samples.T))
        assert (source_rate, target_rate) == (48000, inf.SAMPLE_RATE)
        return resampled

    monkeypatch.setattr(inf, "resample", resample_audio)

    actual = inf.read_audio(Path("synthetic.wav"))

    assert actual.shape == (1, 332)
    torch.testing.assert_close(actual, resampled - resampled.mean(), atol=0, rtol=0)


def test_read_audio_rejects_silence_after_resampling_a_one_sample_input(monkeypatch):
    samples = np.ones((1, 1), dtype=np.float32)
    monkeypatch.setattr(sf, "read", lambda *args, **kwargs: (samples, 48000))
    calls = []

    def resample_audio(audio, source_rate, target_rate):
        calls.append((source_rate, target_rate))
        return resample(audio, source_rate, target_rate)

    monkeypatch.setattr(inf, "resample", resample_audio)

    with pytest.raises(ValueError, match="silent after DC removal.*samples=1"):
        inf.read_audio(Path("synthetic.wav"))

    assert calls == [(48000, inf.SAMPLE_RATE)]


def test_audio_rejects_silence_and_nonfinite_samples(tmp_path):
    path = tmp_path / "bad.wav"
    sf.write(path, np.zeros(1000), 16000)
    with pytest.raises(ValueError, match="silent"):
        inf.read_audio(path)
    sf.write(path, np.full(1000, np.nan), 16000, subtype="FLOAT")
    assert not inf.reusable_wav(path)
    with pytest.raises(ValueError, match="nonfinite") as error:
        inf.read_audio(path)
    assert str(path) in str(error.value)
    assert "NaN=1000" in str(error.value)
    assert "16000 Hz" in str(error.value)
    with pytest.raises(ValueError, match="nonfinite"):
        inf.peak_normalize(torch.tensor([float("inf")]))
    assert torch.equal(inf.peak_normalize(torch.zeros(3)), torch.zeros(3))


def test_peak_normalize_reports_nonfinite_counts_and_tensor_metadata():
    audio = torch.tensor([[0.5, float("nan"), float("inf"), -float("inf")]])

    with pytest.raises(ValueError) as error:
        inf.peak_normalize(audio)

    message = str(error.value)
    for detail in (
        "NaN=1",
        "infinity=2",
        "shape=(1, 4)",
        "dtype=torch.float32",
        "expected all sample values to be finite",
    ):
        assert detail in message


@pytest.mark.parametrize("mode", ["single", "short_window", "multi_window"])
def test_infer_always_normalizes_model_inputs_and_restores_each_mixture_scale(window_config, mode):
    config = window_config if mode != "single" else {"mode": "single"}
    window_config["gain_matching"]["enabled"] = False
    length = 1203 if mode == "multi_window" else 400
    mixture = torch.linspace(-1.0, 1.0, length).expand(2, -1) * torch.tensor([[0.2], [0.7]])
    enrollment = torch.linspace(-1.0, 1.0, 600).expand(2, -1) * torch.tensor([[0.4], [0.09]])
    model = RecordingSeparator(gain=0.5)

    prediction = inf.infer(model, mixture, enrollment, config)

    torch.testing.assert_close(prediction, mixture * 0.5)
    torch.testing.assert_close(model.enrollment.abs().amax(dim=1), torch.ones(2))
    peaks = torch.stack([chunk.abs().amax(dim=1) for chunk in model.inputs])
    assert (peaks <= 1.0).all()
    torch.testing.assert_close(peaks.amax(dim=0), torch.ones(2))
    assert model.embedding_calls == 1


@pytest.mark.parametrize("normalize_output", [False, True])
def test_write_audio_normalization_is_optional_and_pcm16_clips_out_of_range(tmp_path, normalize_output):
    path = tmp_path / "prediction.wav"
    audio = torch.tensor([[2.0, -2.0, 0.25]])

    inf.write_audio(path, audio, normalize_output=normalize_output)

    samples, rate = sf.read(path, dtype="float32")
    expected = inf.peak_normalize(audio) if normalize_output else audio.clamp(-1.0, inf.PCM_PEAK)
    np.testing.assert_allclose(samples, expected.squeeze(0).numpy(), atol=1 / 32768, rtol=0)
    assert rate == inf.SAMPLE_RATE
    assert sf.info(path).subtype == "PCM_16"


@pytest.mark.parametrize("normalize_output", [False, True])
@pytest.mark.parametrize("audio", [torch.empty(1, 0), torch.tensor([[float("nan")]])])
def test_write_audio_rejects_invalid_predictions_without_replacing_destination(tmp_path, normalize_output, audio):
    path = tmp_path / "prediction.wav"
    path.write_bytes(b"original")
    with pytest.raises(ValueError, match="audio is empty|audio contains nonfinite") as error:
        inf.write_audio(path, audio, normalize_output=normalize_output)
    assert str(path) in str(error.value)
    assert f"shape={tuple(audio.shape)}" in str(error.value)
    assert "expected" in str(error.value)
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("window_type", ["ones", "hann", "sqrt_hann"])
def test_windowed_overlap_add_reconstructs_input_and_reuses_embeddings(window_config, window_type):
    window_config["window_type"] = window_type
    window_config["gain_matching"]["enabled"] = False
    mixture = torch.linspace(-0.3, 0.7, 1203).unsqueeze(0)
    model = IdentitySeparator()
    result = inf.infer(model, mixture, mixture, window_config)
    torch.testing.assert_close(result, mixture, atol=1e-6, rtol=1e-5)
    assert model.embedding_calls == 1


@pytest.mark.parametrize("length", [400, 512, 513, 1203])
@pytest.mark.parametrize("mode", ["single", "windowed"])
def test_inference_preserves_input_sample_count_and_signal(window_config, length, mode):
    mixture = torch.linspace(-0.3, 0.7, length).unsqueeze(0)
    enrollment = torch.linspace(-0.2, 0.4, 601).unsqueeze(0)
    model = IdentitySeparator()
    window_config["gain_matching"]["enabled"] = False
    config = window_config if mode == "windowed" else {"mode": "single"}

    prediction = inf.infer(model, mixture, enrollment, config)

    assert prediction.shape == mixture.shape
    torch.testing.assert_close(prediction, mixture, atol=1e-6, rtol=1e-5)
    assert model.embedding_calls == 1


def test_window_loop_passes_chunks_without_model_specific_padding(
    window_config,
):
    window_config.update(window_length_samples=500, hop_length_samples=250)
    mixture = torch.linspace(-0.3, 0.7, 1003).unsqueeze(0)
    model = IdentitySeparator()
    model.hop = 128

    prediction = inf.infer(model, mixture, mixture, window_config)

    assert prediction.shape == mixture.shape
    assert len(model.input_lengths) == 4
    assert set(model.input_lengths) == {500}
    torch.testing.assert_close(prediction, mixture, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "length, hop, expected_chunks",
    [
        (1, 256, 1),
        (2, 256, 1),
        (3, 256, 1),
        (400, 256, 1),
        (511, 256, 1),
        (512, 256, 1),
        (513, 256, 1),
        (767, 256, 1),
        (768, 256, 1),
        (769, 256, 3),
        (1023, 256, 3),
        (1024, 256, 3),
        (1025, 256, 4),
        (648, 137, 1),
        (649, 137, 1),
        (650, 137, 3),
        (513, 512, 1),
        (1024, 512, 1),
        (1025, 512, 3),
    ],
)
def test_chunk_boundaries_cover_every_sample(window_config, length, hop, expected_chunks):
    window_config["gain_matching"]["enabled"] = False
    window_config["hop_length_samples"] = hop
    mixture = torch.linspace(-0.3, 0.7, length).unsqueeze(0)
    model = RecordingSeparator()

    prediction = inf.infer(model, mixture, mixture, window_config)

    assert len(model.input_lengths) == expected_chunks
    normalized = mixture / mixture.abs().max()
    if expected_chunks == 1:
        assert model.input_lengths == [length]
        torch.testing.assert_close(model.inputs[0], normalized)
    else:
        assert model.input_lengths == [512] * expected_chunks
        padded_length = 512 + (expected_chunks - 1) * hop
        expected = np.pad(normalized.numpy(), ((0, 0), (0, padded_length - length)), mode="constant")
        for index, chunk in enumerate(model.inputs):
            start = index * hop
            torch.testing.assert_close(chunk, torch.from_numpy(expected[:, start : start + 512]))
    assert model.embedding_calls == 1
    torch.testing.assert_close(prediction, mixture, atol=1e-6, rtol=1e-5)


def test_gain_matching_clamps_smooths_and_handles_quiet_overlap(window_config):
    gain = window_config["gain_matching"]
    previous = torch.tensor([[2.0, 2.0], [0.0, 0.0]])
    current = torch.tensor([[1.0], [1.1]])
    result = inf.match_overlap_gain(previous, torch.ones(2, 2), current, gain)
    torch.testing.assert_close(result, torch.tensor([[1.025], [1.0]]))
    gain["dont_apply_gain_below_threshold"] = False
    result = inf.match_overlap_gain(previous, torch.ones(2, 2), current, gain)
    assert result[1].item() == pytest.approx(1.1)
    assert current[1].item() == pytest.approx(1.1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("mode", "invalid"),
        ("mode", []),
        ("window_length_samples", float("nan")),
        ("window_length_samples", 1e308),
        ("window_length_samples", None),
        ("window_length_samples", "512"),
        ("window_length_samples", True),
        ("window_length_samples", False),
        ("window_length_samples", 512.0),
        ("window_length_samples", -1),
        ("window_length_samples", 0),
        ("window_length_samples", 256),
        ("window_length_samples", sys.maxsize + 1),
        ("hop_length_samples", 513),
        ("hop_length_samples", 0),
        ("hop_length_samples", -1),
        ("hop_length_samples", True),
        ("hop_length_samples", False),
        ("hop_length_samples", 256.0),
        ("hop_length_samples", "256"),
        ("hop_length_samples", None),
        ("hop_length_samples", sys.maxsize + 1),
        ("window_type", "invalid"),
    ],
)
def test_invalid_inference_config(window_config, field, value):
    window_config[field] = value
    with pytest.raises(ValueError) as error:
        inf.validate_inference(window_config)
    message = str(error.value)
    assert f"inference.{field}={value!r}" in message
    assert f"type={type(value).__name__}" in message
    assert "expected" in message


@pytest.mark.parametrize(
    "legacy, replacement",
    [
        ("window_length_sec", "window_length_samples"),
        ("hop_length_sec", "hop_length_samples"),
    ],
)
@pytest.mark.parametrize("with_sample_keys", [False, True])
def test_seconds_settings_report_migration_even_with_sample_keys(window_config, legacy, replacement, with_sample_keys):
    if not with_sample_keys:
        window_config.pop("window_length_samples")
        window_config.pop("hop_length_samples")
    window_config[legacy] = 0.032

    with pytest.raises(ValueError) as error:
        inf.validate_inference(window_config)

    message = str(error.value)
    for detail in (
        f"inference.{legacy}",
        f"inference.{replacement}",
        "no longer supported",
        "integer sample count",
    ):
        assert detail in message


@pytest.mark.parametrize("window, hop", [(257, 1), (512, 512), (sys.maxsize, sys.maxsize)])
def test_sample_count_limits_accept_exact_integers(window_config, window, hop):
    window_config.update(window_length_samples=window, hop_length_samples=hop)
    inf.validate_inference(window_config)


def test_windowed_default_config_uses_integer_sample_counts():
    config = inf.load_config(Path(__file__).resolve().parents[1] / "configs/inference/windowed.yaml")
    assert config["inference"]["window_length_samples"] == 64000
    assert config["inference"]["hop_length_samples"] == 32000
    assert type(config["inference"]["window_length_samples"]) is int
    assert type(config["inference"]["hop_length_samples"]) is int


@pytest.mark.parametrize(
    "field, value",
    [
        ("ema_alpha", 2.0),
        ("ema_alpha", float("nan")),
        ("overlap_energy_threshold", -1),
        ("clamp_min", 0),
        ("clamp_min", 2.0),
        ("clamp_max", 0.5),
        ("clamp_max", float("inf")),
        ("clamp_max", "not a number"),
    ],
)
def test_invalid_gain_config(window_config, field, value):
    window_config["gain_matching"][field] = value
    with pytest.raises(ValueError) as error:
        inf.validate_inference(window_config)
    message = str(error.value)
    assert f"{field}={value!r}" in message
    assert f"type={type(value).__name__}" in message
    assert "expected" in message


def test_load_config_rejects_nonmapping(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("[]")
    with pytest.raises(ValueError, match="YAML mapping") as error:
        inf.load_config(path)
    assert str(path) in str(error.value)
    assert "[] (type=list)" in str(error.value)


@pytest.mark.parametrize(
    "config, detail",
    [
        ({}, "'inference'"),
        ({"inference": {}}, "'inference.mode'"),
        ({"inference": None}, "inference=None (type=NoneType)"),
        (
            {"inference": {"mode": "windowed"}},
            "'inference.window_length_samples'",
        ),
    ],
)
def test_load_config_reports_missing_or_malformed_settings(tmp_path, config, detail):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))

    with pytest.raises(ValueError) as error:
        inf.load_config(path)

    assert str(path) in str(error.value)
    assert detail in str(error.value)


def test_load_config_reports_yaml_syntax_error_with_file_and_line(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("inference: [\n")

    with pytest.raises(ValueError) as error:
        inf.load_config(path)

    assert str(path) in str(error.value)
    assert "line 2" in str(error.value)
    assert isinstance(error.value.__cause__, yaml.YAMLError)


def test_load_config_needs_only_runtime_settings(tmp_path):
    path = tmp_path / "config.yaml"
    config = {"inference": {"mode": "single"}}
    path.write_text(yaml.safe_dump(config))
    assert inf.load_config(path) == config


@pytest.mark.parametrize("missing", ["--checkpoint", "--mixtures", "--enrollments", "--output-dir"])
def test_cli_requires_each_path_argument(monkeypatch, capsys, missing):
    arguments = {
        "--checkpoint": "model.ckpt",
        "--mixtures": "mixtures.scp",
        "--enrollments": "enrollments.scp",
        "--output-dir": "out",
    }
    argv = ["inference.py"]
    for flag, value in arguments.items():
        if flag != missing:
            argv.extend([flag, value])
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as error:
        inf.main()

    assert error.value.code == 2
    assert missing in capsys.readouterr().err


@pytest.mark.parametrize("entrypoint", ["cli", "python", "command"])
def test_default_config_and_external_checkpoint_from_another_directory(tmp_path, monkeypatch, entrypoint):
    mixtures, enrollments = write_manifests(tmp_path)
    expected_config = Path(__file__).resolve().parents[1] / "configs/inference/single_pass.yaml"
    expected_checkpoint = tmp_path / "selected.pt"
    (tmp_path / "config.yaml").write_text("inference: invalid\n")
    monkeypatch.chdir(tmp_path)
    load_config = inf.load_config

    def read_default_config(actual_path):
        assert actual_path == expected_config
        config = load_config(actual_path)
        config["device"] = "cpu"
        return config

    def load_default_checkpoint(actual_path, device):
        assert actual_path == expected_checkpoint
        assert device == torch.device("cpu")
        return IdentitySeparator()

    monkeypatch.setattr(inf, "load_config", read_default_config)
    monkeypatch.setattr(inf, "load_model", load_default_checkpoint)
    arguments = [
        "--checkpoint",
        expected_checkpoint.name,
        "--mixtures",
        mixtures.name,
        "--enrollments",
        enrollments.name,
        "--output-dir",
        "out",
    ]
    if entrypoint == "cli":
        monkeypatch.setattr(sys, "argv", ["inference.py", *arguments])
        inf.main()
    elif entrypoint == "command":
        package_cli.main(["infer", *arguments])
    else:
        inf.run(
            checkpoint=expected_checkpoint.name,
            mixtures=mixtures.name,
            enrollments=enrollments.name,
            output_dir="out",
        )

    output_info = sf.info(tmp_path / "out/utterance.wav")
    assert output_info.subtype == "PCM_16"
    assert output_info.frames == sf.info(tmp_path / "audio with spaces.wav").frames
    assert (tmp_path / "out/prediction.scp").is_file()


def test_direct_script_help_from_another_directory(tmp_path, monkeypatch, capsys):
    script = Path(inf.__file__).resolve()
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(script.parent))
    monkeypatch.setattr(sys, "argv", [str(script), "--help"])

    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(script), run_name="__main__")

    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "--checkpoint CHECKPOINT" in help_text
    compact_help = "".join(help_text.split())
    assert "".join(str(inference_cli.DEFAULT_CONFIG_PATH).split()) in compact_help


def test_cli_propagates_invalid_value_expected_choices_and_config_path(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("inference:\n  mode: unsupported\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inference.py",
            "--config",
            str(config),
            "--checkpoint",
            "model.ckpt",
            "--mixtures",
            "mixtures.scp",
            "--enrollments",
            "enrollments.scp",
            "--output-dir",
            "out",
        ],
    )

    with pytest.raises(ValueError) as error:
        inf.main()

    message = str(error.value)
    for detail in (
        str(config),
        "inference.mode='unsupported'",
        "type=str",
        "expected",
        "'single'",
        "'windowed'",
    ):
        assert detail in message


@pytest.mark.parametrize("output_flag", ["--output-dir", "--output_dir"])
@pytest.mark.parametrize("checkpoint_arg", ["model.ckpt", "~/model.ckpt"])
def test_cli_uses_explicit_paths_and_runtime_only_yaml(tmp_path, monkeypatch, output_flag, checkpoint_arg):
    mixtures, enrollments = write_manifests(tmp_path)
    config = {
        "device": "cpu",
        "num_threads": 1,
        "seed": 42,
        "overwrite": False,
        "normalize_input": False,
        "normalize_output": False,
        "inference": {"mode": "single"},
    }
    config_dir = tmp_path / "settings"
    config_dir.mkdir()
    path = config_dir / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inference.py",
            "--config",
            str(path),
            "--checkpoint",
            checkpoint_arg,
            "--mixtures",
            mixtures.name,
            "--enrollments",
            enrollments.name,
            output_flag,
            "out",
        ],
    )
    checkpoint = Path(checkpoint_arg).expanduser().resolve()

    def load_model(actual_path, device):
        assert actual_path == checkpoint
        assert device == torch.device("cpu")
        return IdentitySeparator()

    monkeypatch.setattr(inf, "load_model", load_model)
    inf.main()

    destination = tmp_path / "out/utterance.wav"
    assert sf.info(destination).subtype == "PCM_16"
    assert sf.read(destination)[0].max() < 0.25
    assert (tmp_path / "out/prediction.scp").read_text() == f"utterance {destination}\n"
    assert not (config_dir / "out").exists()


@pytest.mark.parametrize("directory_role", ["mixtures", "enrollments"])
@pytest.mark.parametrize("extension", ["wav", "flac", "mp3"])
def test_run_supports_mixed_input_formats(tmp_path, monkeypatch, directory_role, extension):
    keys = (f"nested/b.{extension.upper()}", f"a.{extension}")
    mixtures, mixture_entries = write_input_source(
        tmp_path, "mixture audio", "directory" if directory_role == "mixtures" else "scp", keys=keys
    )
    enrollments, _ = write_input_source(
        tmp_path, "enrollment audio", "directory" if directory_role == "enrollments" else "scp", keys=keys
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "device": "cpu",
                "num_threads": 1,
                "seed": 42,
                "overwrite": False,
                "normalize_input": False,
                "normalize_output": False,
                "inference": {"mode": "single"},
            }
        )
    )
    model = IdentitySeparator()
    monkeypatch.setattr(inf, "load_model", lambda *args: model)
    output = tmp_path / "output"
    destinations = {keys[0]: output / "nested/b.wav", keys[1]: output / "a.wav"}

    inf.run(config, checkpoint=tmp_path / "model.ckpt", mixtures=mixtures, enrollments=enrollments, output_dir=output)

    assert model.embedding_calls == 2
    assert (output / "prediction.scp").read_text() == "".join(
        f"{key} {destinations[key]}\n" for key in sorted(mixture_entries)
    )
    for key, mixture in mixture_entries.items():
        destination = destinations[key]
        info = sf.info(destination)
        assert (info.samplerate, info.channels, info.subtype, info.frames) == (
            16000,
            1,
            "PCM_16",
            sf.info(mixture).frames,
        )
        prediction, _ = sf.read(destination)
        np.testing.assert_allclose(prediction, inf.read_audio(mixture).squeeze(0).numpy(), atol=1 / 2**15)


@pytest.mark.parametrize("name", ["normalize_input", "normalize_output"])
@pytest.mark.parametrize("invalid", ["missing", None, "false", 0, 1])
def test_run_requires_explicit_boolean_normalization_settings(tmp_path, monkeypatch, name, invalid):
    mixtures, enrollments = write_manifests(tmp_path)
    config = {
        "device": "cpu",
        "overwrite": False,
        "normalize_input": False,
        "normalize_output": False,
        "inference": {"mode": "single"},
    }
    if invalid == "missing":
        del config[name]
    else:
        config[name] = invalid
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(inf, "load_model", lambda *args: pytest.fail("Invalid settings must fail before loading"))

    with pytest.raises(ValueError, match=name) as error:
        inf.run(
            path,
            checkpoint=tmp_path / "model.ckpt",
            mixtures=mixtures,
            enrollments=enrollments,
            output_dir=tmp_path / "out",
        )

    assert ("Missing required" if invalid == "missing" else "expected a bool") in str(error.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("normalize_input", [False, True])
@pytest.mark.parametrize("normalize_output", [False, True])
@pytest.mark.parametrize("mode", ["single", "windowed"])
@pytest.mark.parametrize("mem_efficient", [False, True])
def test_run_applies_io_normalization_independently(
    tmp_path,
    monkeypatch,
    window_config,
    normalize_input,
    normalize_output,
    mode,
    mem_efficient,
):
    mixtures, enrollments = write_manifests(tmp_path)
    window_config["gain_matching"]["enabled"] = False
    config = {
        "device": "cpu",
        "num_threads": 1,
        "seed": 42,
        "overwrite": True,
        "normalize_input": normalize_input,
        "normalize_output": normalize_output,
        "inference": (window_config if mode == "windowed" else {"mode": "single"}),
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    model = RecordingSeparator(gain=0.5)
    monkeypatch.setattr(inf, "load_model", lambda *args: model)

    inf.run(
        path,
        checkpoint=tmp_path / "model.ckpt",
        mixtures=mixtures,
        enrollments=enrollments,
        output_dir=tmp_path / "out",
        mem_efficient=mem_efficient,
    )

    audio = inf.read_audio(tmp_path / "audio with spaces.wav")
    expected = (inf.peak_normalize(audio) if normalize_input else audio) * 0.5
    if normalize_output:
        expected = inf.peak_normalize(expected)
    samples, _ = sf.read(tmp_path / "out/utterance.wav", dtype="float32")
    np.testing.assert_allclose(samples, expected.squeeze(0).numpy(), atol=1 / 32768, rtol=0)
    torch.testing.assert_close(model.enrollment.abs().amax(dim=1), torch.ones(1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("mode,length", [("single", 1203), ("windowed", 400), ("windowed", 1203)])
def test_run_mem_efficient_cuda_device_placement(tmp_path, monkeypatch, window_config, mode, length):
    mixtures, enrollments = write_manifests(tmp_path)
    audio_path = tmp_path / "audio with spaces.wav"
    sf.write(audio_path, np.linspace(-0.3, 0.7, length), inf.SAMPLE_RATE)
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "device": "cuda",
                "overwrite": True,
                "normalize_input": False,
                "normalize_output": False,
                "inference": window_config if mode == "windowed" else {"mode": "single"},
            }
        )
    )
    original_infer = inf.infer
    predictions = []

    for mem_efficient in (False, True):
        model = RecordingSeparator()
        model.device = torch.device("cuda:0")
        monkeypatch.setattr(inf, "load_model", lambda *args: model)

        def check_devices(model, mixture, enrollment, settings):
            expected_device = torch.device("cpu") if mem_efficient and mode == "windowed" else model.device
            assert mixture.device == expected_device
            assert enrollment.device == model.device
            prediction = original_infer(model, mixture, enrollment, settings)
            assert prediction.device == expected_device
            predictions.append(prediction.cpu())
            return prediction

        monkeypatch.setattr(inf, "infer", check_devices)
        inf.run(
            config,
            checkpoint=tmp_path / "model.ckpt",
            mixtures=mixtures,
            enrollments=enrollments,
            output_dir=tmp_path / "out",
            mem_efficient=mem_efficient,
        )
        assert model.embedding_calls == 1
        assert all(chunk.device == model.device for chunk in model.inputs)

    torch.testing.assert_close(predictions[0], predictions[1])
    torch.testing.assert_close(predictions[1], inf.read_audio(audio_path))


def test_atomic_path_preserves_destination_on_failure(tmp_path):
    destination = tmp_path / "result.txt"
    destination.write_text("original")
    with pytest.raises(RuntimeError):
        with inf.atomic_path(destination) as temporary:
            temporary.write_text("partial")
            raise RuntimeError("interrupted")
    assert destination.read_text() == "original"
    assert not list(tmp_path.glob(".*.tmp"))


def test_atomic_path_replaces_destination_on_success(tmp_path):
    destination = tmp_path / "result.txt"
    destination.write_text("original")
    with inf.atomic_path(destination) as temporary:
        assert temporary.parent == destination.parent
        temporary.write_text("complete")
        assert destination.read_text() == "original"
    assert destination.read_text() == "complete"
    assert not temporary.exists()


def test_atomic_path_creates_missing_parent_after_temp_creation_fails(tmp_path):
    destination = tmp_path / "nested" / "result.txt"
    with inf.atomic_path(destination) as temporary:
        temporary.write_text("complete")
    assert destination.read_text() == "complete"


def test_run_resumes_without_loading_model_and_overwrite_recomputes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mixtures, enrollments = write_manifests(tmp_path)
    inputs = {
        "checkpoint": "model.ckpt",
        "mixtures": mixtures.name,
        "enrollments": enrollments.name,
        "output_dir": "out",
    }
    config = {
        "device": "cpu",
        "num_threads": 1,
        "seed": 42,
        "overwrite": False,
        "normalize_input": False,
        "normalize_output": False,
        "inference": {"mode": "single"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    destination = write_tone(tmp_path / "out/utterance.wav")
    before = destination.stat().st_mtime_ns

    def unexpected_load(*args):
        pytest.fail("Resume must not load the checkpoint")

    monkeypatch.setattr(inf, "load_model", unexpected_load)
    inf.run(path, **inputs)
    assert destination.stat().st_mtime_ns == before
    assert (tmp_path / "out/prediction.scp").read_text() == f"utterance {destination}\n"
    monkeypatch.setattr(inf, "load_model", lambda *args: IdentitySeparator())
    config["overwrite"] = True
    path.write_text(yaml.safe_dump(config))
    inf.run(path, **inputs)
    assert destination.stat().st_mtime_ns != before
    assert sf.info(destination).subtype == "PCM_16"


@pytest.mark.parametrize("stage", ["checkpoint", "mixture", "enrollment", "inference", "output"])
def test_run_error_identifies_operation_paths_and_preserves_cause(tmp_path, monkeypatch, stage):
    mixtures, enrollments = write_manifests(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "device": "cpu",
                "num_threads": 1,
                "seed": 42,
                "overwrite": True,
                "normalize_input": False,
                "normalize_output": False,
                "inference": {"mode": "single"},
            }
        )
    )
    checkpoint = tmp_path / "model.ckpt"
    output = tmp_path / "out"
    original = RuntimeError("incompatible matrix shapes: actual=(1, 7), expected last dimension=8")

    def reject(*args, **kwargs):
        raise original

    monkeypatch.setattr(inf, "load_model", lambda *args: IdentitySeparator())
    if stage == "checkpoint":
        monkeypatch.setattr(inf, "load_model", reject)
        expected = ("loading checkpoint", str(checkpoint))
    elif stage in {"mixture", "enrollment"}:
        corrupt = tmp_path / f"{stage}.wav"
        corrupt.write_text("this is not audio")
        (mixtures if stage == "mixture" else enrollments).write_text(f"utterance {corrupt}\n")
        expected = (
            f"reading {stage} audio",
            str(corrupt),
            "Format not recognised",
        )
    elif stage == "inference":
        monkeypatch.setattr(inf, "infer", reject)
        expected = (
            "extracting speech on cpu",
            "shape=(1, 1600)",
            str(original),
        )
    else:
        original = OSError("No space left on device")
        monkeypatch.setattr(sf, "write", reject)
        expected = (
            "writing prediction WAV",
            str(output / "utterance.wav"),
            "No space left on device",
        )

    with pytest.raises(RuntimeError) as error:
        inf.run(
            config,
            checkpoint=checkpoint,
            mixtures=mixtures,
            enrollments=enrollments,
            output_dir=output,
        )

    assert "key 'utterance'" in str(error.value)
    for detail in expected:
        assert detail in str(error.value)
    assert error.value.__cause__ is not None
    if stage in {"checkpoint", "inference"}:
        assert error.value.__cause__ is original
    assert not (output / "prediction.scp").exists()


@pytest.mark.parametrize(
    "name, value, exception, message",
    [
        ("num_threads", 0, RuntimeError, "positive integer"),
        ("num_threads", "many", RuntimeError, "expects an int"),
        ("seed", None, TypeError, "NoneType"),
        ("seed", 2**64, ValueError, "Seed must be between"),
    ],
)
def test_run_reports_backend_runtime_setting_errors(tmp_path, monkeypatch, name, value, exception, message):
    mixtures, enrollments = write_manifests(tmp_path)
    config = {
        "device": "cpu",
        "num_threads": 1,
        "seed": 42,
        "overwrite": False,
        "normalize_input": False,
        "normalize_output": False,
        "inference": {"mode": "single"},
        name: value,
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(
        inf, "load_model", lambda *args: pytest.fail("Invalid runtime settings must fail before loading")
    )

    with pytest.raises(ValueError) as error:
        inf.run(
            path,
            checkpoint=tmp_path / "model.ckpt",
            mixtures=mixtures,
            enrollments=enrollments,
            output_dir=tmp_path / "out",
        )

    assert f"Invalid runtime settings in configuration {path}" in str(error.value)
    assert message in str(error.value)
    assert isinstance(error.value.__cause__, exception)
    assert not (tmp_path / "out/prediction.scp").exists()


@pytest.mark.parametrize("config", [{}, {"seed": 17, "num_threads": 2}])
def test_configure_runtime_applies_defaults_and_reproducible_settings(config):
    seed = config.get("seed", 42)
    inf.configure_runtime(config)

    assert random.random() == random.Random(seed).random()
    np.testing.assert_array_equal(np.random.random(4), np.random.RandomState(seed).random(4))
    torch.testing.assert_close(
        torch.rand(4), torch.rand(4, generator=torch.Generator().manual_seed(seed)), atol=0, rtol=0
    )
    assert torch.get_num_threads() == config.get("num_threads", 1)
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cudnn.benchmark
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32


def test_select_device_rejects_unsupported_and_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert inf.select_device("auto") == torch.device("cpu")
    for name in ("cuda", "meta"):
        with pytest.raises(ValueError) as error:
            inf.select_device(name)
        assert f"device={name!r}" in str(error.value)
        assert "expected" in str(error.value)
        assert ("is_available()=False" if name == "cuda" else "a CPU or CUDA device") in str(error.value)


def test_select_device_reports_invalid_cuda_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    with pytest.raises(ValueError) as error:
        inf.select_device("cuda:2")

    for detail in (
        "device='cuda:2'",
        "index 2",
        "device_count=2",
        "0 <= CUDA index < device_count",
    ):
        assert detail in str(error.value)
