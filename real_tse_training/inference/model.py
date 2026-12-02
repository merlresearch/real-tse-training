# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
# Copyright (c) 2025 Ke Zhang (kylezhang1118@gmail.com)
#
# SPDX-License-Identifier: MIT
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torchaudio.compliance.kaldi import fbank
from wespeaker.models.ecapa_tdnn import ECAPA_TDNN_GLOB_c1024

SAMPLE_RATE = 16000
SPEAKER_FRAME_LENGTH_SAMPLES = 400
SPEAKER_FRAME_SHIFT_SAMPLES = 160
STFT_WINDOW_SAMPLES = 512
STFT_HOP_SAMPLES = 128
Embeddings = tuple[torch.Tensor, torch.Tensor]


def _samples_to_milliseconds(samples: int) -> int:
    """Adapt sample counts to Kaldi's API without fractional milliseconds."""
    milliseconds, remainder = divmod(samples * 1000, SAMPLE_RATE)
    if remainder:
        raise ValueError(f"Kaldi framing requires whole milliseconds; got {samples} samples at {SAMPLE_RATE} Hz.")
    return milliseconds


# Speaker embeddings and conditioning -----------------------------------------------------


class SpeakerEncoder(nn.Module):
    """Compute ECAPA pooled (batch, 192) and frame (batch, frames, 1024) embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.speaker_model = ECAPA_TDNN_GLOB_c1024(feat_dim=80, embed_dim=192, pooling_func="ASTP")

    @staticmethod
    def features(enrollment: torch.Tensor) -> torch.Tensor:
        """Return mean-centered 80-bin Kaldi features from (batch, samples) audio.

        PCM scaling, Hamming windows, and dither match the training frontend.
        The returned shape is (batch, enrollment_frames, 80).
        """
        # Kaldi accepts milliseconds; keep the frontend definition in samples.
        frame_length_ms = _samples_to_milliseconds(SPEAKER_FRAME_LENGTH_SAMPLES)
        frame_shift_ms = _samples_to_milliseconds(SPEAKER_FRAME_SHIFT_SAMPLES)
        matrices = []
        for waveform in enrollment * (1 << 15):
            features = fbank(
                waveform.unsqueeze(0),
                num_mel_bins=80,
                frame_length=frame_length_ms,
                frame_shift=frame_shift_ms,
                dither=1.0,
                sample_frequency=SAMPLE_RATE,
                window_type="hamming",
                use_energy=False,
            )
            matrices.append(features - features.mean(dim=0))
        return torch.stack(matrices)

    def forward(self, enrollment: torch.Tensor) -> Embeddings:
        """Return pooled and frame embeddings, keeping two independent dither draws."""
        # Separate feature calls preserve Kaldi dithering and its RNG order.
        enrollment_features = self.features(enrollment)
        frames, pooled = self.speaker_model(enrollment_features)
        return pooled, frames.permute(0, 2, 1)


class CrossAttention(nn.Module):
    """Attend to enrollment frames independently for each mixture frequency band."""

    def __init__(self, bands: Sequence[int], width: int) -> None:
        super().__init__()
        self.speaker_proj = nn.ModuleList([nn.Linear(1024, width) for _ in bands])
        self.attention = nn.MultiheadAttention(width, 2, batch_first=True)

    def forward(self, x: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """Map enrollment frames to queries shaped (batch, bands, width, frames)."""
        outputs = []
        for i in range(x.shape[1]):
            query = x[:, i].transpose(1, 2)
            key = self.speaker_proj[i](frames)
            attended, _ = self.attention(query, key, key, need_weights=False)
            outputs.append(attended.transpose(1, 2))
        return torch.stack(outputs, dim=1)


class MultiplyFusion(nn.Module):
    """Project and multiply pooled or frame-aligned speaker information into band features."""

    def __init__(self, embed_dim: int, width: int) -> None:
        super().__init__()
        self.proj = nn.Linear(embed_dim, width)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        """Fuse pooled (batch, dim) or band-aligned embeddings with ``x``."""
        features = x.permute(0, 1, 3, 2)
        if embedding.ndim == 2:
            embedding = embedding[:, None, None].expand(
                -1,
                features.shape[1],
                features.shape[2],
                -1,
            )
        else:
            embedding = embedding.permute(0, 1, 3, 2)
        return (features * self.proj(embedding)).permute(0, 1, 3, 2)


class Conditioning(nn.Module):
    """Apply frame attention followed by pooled-speaker multiplicative conditioning."""

    def __init__(self, bands: Sequence[int], width: int) -> None:
        super().__init__()
        # These grouping modules preserve the names stored in training checkpoints.
        self.context = nn.Module()
        self.context.cross_attention = CrossAttention(bands, width)
        self.context.fusion = MultiplyFusion(width, width)
        self.spkemb = nn.Module()
        self.spkemb.fusion = MultiplyFusion(192, width)

    def forward(self, x: torch.Tensor, embeddings: Embeddings) -> torch.Tensor:
        """Condition (batch, bands, width, frames) features on the enrolled speaker."""
        pooled, frames = embeddings
        x = self.context.fusion(x, self.context.cross_attention(x, frames))
        return self.spkemb.fusion(x, pooled)


# Band-split recurrent separator -----------------------------------------------------------


class ResidualRNN(nn.Module):
    """Normalize, run a bidirectional LSTM, and project back to the residual width."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, width)
        self.rnn = nn.LSTM(width, width * 2, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(width * 4, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform (batch, channels, sequence) features without changing their shape."""
        y, _ = self.rnn(self.norm(x).transpose(1, 2).contiguous())
        y = self.proj(y.contiguous().reshape(-1, y.shape[2]))
        y = y.reshape(x.shape[0], x.shape[2], x.shape[1])
        return x + y.transpose(1, 2).contiguous()


class BandTimeBlock(nn.Module):
    """Alternate recurrence over time within bands and over bands within each frame."""

    def __init__(self, bands: Sequence[int], width: int) -> None:
        super().__init__()
        self.bands = len(bands)
        self.width = width
        self.band_rnn = ResidualRNN(width)
        self.band_comm = ResidualRNN(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform (batch, channels, sequence) features without changing their shape."""
        batch, _, frames = x.shape
        y = self.band_rnn(x.reshape(batch * self.bands, self.width, -1))
        y = y.reshape(batch, self.bands, -1, frames)
        y = y.permute(0, 3, 2, 1).contiguous().reshape(batch * frames, -1, self.bands)
        y = self.band_comm(y).reshape(batch, frames, -1, self.bands)
        return y.permute(0, 3, 2, 1).contiguous().reshape(batch, -1, frames)


class Separator(nn.Module):
    """Encode spectral bands and estimate a gated complex mask after ten recurrent blocks."""

    def __init__(self, bands: Sequence[int], width: int) -> None:
        super().__init__()
        epsilon = torch.finfo(torch.float32).eps
        self.bands = bands
        self.subband_norm = nn.Module()
        self.subband_norm.band_norms = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(1, band * 3, epsilon),
                    nn.Conv1d(band * 3, width, 1),
                )
                for band in bands
            ]
        )
        self.separator = nn.Module()
        self.separator.blocks = nn.ModuleList([BandTimeBlock(bands, width) for _ in range(10)])
        self.band_masker = nn.Module()
        self.band_masker.mask_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(1, width, epsilon),
                    nn.Conv1d(width, width * 4, 1),
                    nn.Tanh(),
                    nn.Conv1d(width * 4, width * 4, 1),
                    nn.Tanh(),
                    nn.Conv1d(width * 4, band * 4, 1),
                )
                for band in bands
            ]
        )

    def encode(self, spectrum: torch.Tensor) -> torch.Tensor:
        """Encode (batch, 3, frequency, frames) real/imaginary/speaker-map channels."""
        batch = spectrum.shape[0]
        parts = torch.split(spectrum, self.bands, dim=2)
        return torch.stack(
            [
                norm(part.contiguous().reshape(batch, band * 3, -1))
                for part, band, norm in zip(parts, self.bands, self.subband_norm.band_norms)
            ],
            dim=1,
        )

    def forward(self, x: torch.Tensor, spectrum: torch.Tensor) -> torch.Tensor:
        """Apply estimated complex masks to the mixture spectrum, band by band."""
        batch, _, width, frames = x.shape
        x = x.reshape(batch, len(self.bands) * width, -1)
        for block in self.separator.blocks:
            x = block(x)
        x = x.reshape(batch, len(self.bands), width, -1)
        real, imag = [], []
        for i, (band, mixture, layer) in enumerate(
            zip(
                self.bands,
                torch.split(spectrum, self.bands, dim=1),
                self.band_masker.mask_layers,
            )
        ):
            mask = layer(x[:, i]).reshape(batch, 1, 2, 2, band, frames)
            mask = mask[:, :, 0] * torch.sigmoid(mask[:, :, 1])
            mixture_real = mixture.real.unsqueeze(1)
            mixture_imag = mixture.imag.unsqueeze(1)
            real.append(mixture_real * mask[:, :, 0] - mixture_imag * mask[:, :, 1])
            imag.append(mixture_real * mask[:, :, 1] + mixture_imag * mask[:, :, 0])
        return torch.complex(torch.cat(real, dim=2), torch.cat(imag, dim=2))


class BSRNNTSE(nn.Module):
    """Fixed ECAPA1024-conditioned BSRNN-TSE architecture for 16 kHz inference."""

    def __init__(self, win: int = STFT_WINDOW_SAMPLES, hop: int = STFT_HOP_SAMPLES) -> None:
        """Configure the STFT window and hop as sample counts."""
        super().__init__()
        bands = [3] * 15 + [6] * 10 + [16] * 5 + [64, 8]
        self.speaker_model = SpeakerEncoder()
        self.conditioning = Conditioning(bands, 128)
        self.separator_model = Separator(bands, 128)
        self.win = win
        self.hop = hop

        self.device = None
        self.stft_window = self.stft_window = torch.hann_window(self.win)

    def to(self, device: torch.device) -> "BSRNNTSE":
        self.device = device
        self.stft_window = self.stft_window.to(device)
        return super().to(device)

    def stft(self, waveform: torch.Tensor) -> torch.Tensor:
        """Use the training STFT: 512-sample Hann window, 128-sample hop, centered."""
        return torch.stft(
            waveform,
            self.win,
            self.hop,
            self.win,
            window=self.stft_window,
            return_complex=True,
        )

    def forward(
        self,
        mixture: torch.Tensor,
        enrollment: torch.Tensor,
        embeddings: Embeddings,
    ) -> torch.Tensor:
        """Extract the enrolled speaker from (batch, samples) mixture audio.

        Enrollment alignment supplies a third spectral channel beside real and
        imaginary mixture components. Analysis uses centered STFT frames, and
        synthesis requests the original mixture sample count.
        """
        length = mixture.shape[-1]
        scale = mixture.std(dim=-1, keepdim=True).clamp_min(1e-8)
        mixture = mixture / scale
        enrollment = enrollment / enrollment.std(dim=-1, keepdim=True).clamp_min(1e-8)

        spectrum = self.stft(mixture)
        mix_mag = F.normalize(spectrum.abs(), p=2, dim=1)
        enr_mag = F.normalize(self.stft(enrollment).abs(), p=2, dim=1)
        weights = F.softmax(torch.matmul(mix_mag.permute(0, 2, 1), enr_mag), dim=-1)
        tfmap = torch.matmul(weights, enr_mag.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
        tfmap = tfmap / tfmap.norm(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).eps)
        tfmap = torch.sum(mix_mag * tfmap, dim=1, keepdim=True) * tfmap
        features = torch.cat(
            [
                torch.stack([spectrum.real, spectrum.imag], dim=1),
                tfmap.unsqueeze(1),
            ],
            dim=1,
        )
        features = self.conditioning(self.separator_model.encode(features), embeddings)
        estimated = self.separator_model(features, spectrum).squeeze(1)
        waveform = (
            torch.istft(
                estimated,
                self.win,
                self.hop,
                self.win,
                window=self.stft_window,
                length=length,
            )
            * scale
        )
        assert waveform.shape[-1] == length, "Output waveform length does not match the original mixture length."
        return waveform
