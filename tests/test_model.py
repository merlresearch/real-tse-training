# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
# SPDX-License-Identifier: MIT

"""Exercise construction of the self-contained model module."""

import pytest
import torch
from torch import nn

from real_tse_training.inference import model as model_module
from real_tse_training.inference.model import BSRNNTSE, SpeakerEncoder


def test_model_constructs_with_speaker_encoder():
    model = BSRNNTSE()

    assert isinstance(model.speaker_model, SpeakerEncoder)
    assert model.device is None

    device = torch.device("cpu")
    assert model.to(device) is model
    assert model.device == device
    assert all(parameter.device == device for parameter in model.parameters())


def test_speaker_encoder_computes_features_once_and_returns_pooled_then_frame_embeddings(monkeypatch):
    enrollment = torch.randn(2, 1203)
    features = torch.randn(2, 6, 80)
    pooled = torch.randn(2, 192)
    frames = torch.randn(2, 1024, 6)
    feature_calls = []
    encoder_calls = []

    def extract_features(audio):
        feature_calls.append(audio)
        return features

    class RecordingEncoder(nn.Module):
        def forward(self, inputs):
            encoder_calls.append(inputs)
            return frames, pooled

    monkeypatch.setattr(model_module, "ECAPA_TDNN_GLOB_c1024", lambda **kwargs: RecordingEncoder())
    monkeypatch.setattr(SpeakerEncoder, "features", staticmethod(extract_features))

    actual_pooled, actual_frames = SpeakerEncoder()(enrollment)

    assert len(feature_calls) == 1 and feature_calls[0] is enrollment
    assert len(encoder_calls) == 1 and encoder_calls[0] is features
    assert actual_pooled is pooled
    assert actual_frames.shape == (2, 6, 1024)
    torch.testing.assert_close(actual_frames, frames.permute(0, 2, 1))


def test_sample_based_speaker_frames_preserve_features_and_api_units(
    monkeypatch,
):
    enrollment = torch.randn(2, 1203)
    fbank = model_module.fbank
    torch.manual_seed(42)
    expected = []
    for waveform in enrollment * (1 << 15):
        features = fbank(
            waveform.unsqueeze(0),
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=1.0,
            sample_frequency=16000,
            window_type="hamming",
            use_energy=False,
        )
        expected.append(features - features.mean(dim=0))

    calls = []

    def record_fbank(*args, **kwargs):
        calls.append(kwargs)
        return fbank(*args, **kwargs)

    monkeypatch.setattr(model_module, "fbank", record_fbank)
    torch.manual_seed(42)
    actual = SpeakerEncoder.features(enrollment)

    torch.testing.assert_close(actual, torch.stack(expected), atol=0, rtol=0)
    assert len(calls) == 2
    for call in calls:
        assert call["frame_length"] == 25 and type(call["frame_length"]) is int
        assert call["frame_shift"] == 10 and type(call["frame_shift"]) is int


def test_sample_based_speaker_frames_reject_fractional_api_units(monkeypatch):
    monkeypatch.setattr(model_module, "SPEAKER_FRAME_LENGTH_SAMPLES", 401)
    with pytest.raises(ValueError, match="whole milliseconds.*401 samples"):
        SpeakerEncoder.features(torch.randn(1, 1203))


@pytest.mark.parametrize("length", [257, 401, 511, 512, 513, 1203])
def test_forward_reconstructs_exact_input_length_without_padding(monkeypatch, length):
    model = BSRNNTSE()
    stft_lengths = []
    original_stft = model.stft

    class PassthroughSeparator(nn.Module):
        def encode(self, features):
            return features

        def forward(self, features, spectrum):
            return spectrum

    class PassthroughConditioning(nn.Module):
        def forward(self, features, embeddings):
            return features

    model.conditioning = PassthroughConditioning()
    model.separator_model = PassthroughSeparator()

    def record_stft(waveform):
        stft_lengths.append(waveform.shape[-1])
        return original_stft(waveform)

    monkeypatch.setattr(model, "stft", record_stft)
    mixture = torch.randn(2, length)
    enrollment = torch.randn(2, 601)

    prediction = model(mixture, enrollment, (torch.empty(0), torch.empty(0)))

    assert stft_lengths == [length, 601]
    assert prediction.shape == mixture.shape
    torch.testing.assert_close(prediction, mixture, atol=1e-6, rtol=1e-5)
