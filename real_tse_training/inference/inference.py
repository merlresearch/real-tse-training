# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
import os
import sys
import tempfile
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from random import seed as random_seed
from typing import Any

import soundfile as sf
import torch
import torch.nn.functional as F
import yaml
from numpy.random import seed as np_random_seed
from torch import nn
from torchaudio.functional import resample
from tqdm import tqdm

if __package__:
    from .cli import DEFAULT_CONFIG_PATH, main
    from .model import BSRNNTSE, SAMPLE_RATE, Embeddings
else:
    from cli import DEFAULT_CONFIG_PATH, main
    from model import BSRNNTSE, SAMPLE_RATE, Embeddings

PCM_PEAK = (2**15 - 1) / 2**15
AUDIO_EXTENSIONS = frozenset({".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff"})

Config = Mapping[str, Any]
AudioPair = tuple[str, Path, Path, Path]


# Checkpoint loading ----------------------------------------------------------------------


def load_model(path: Path, device: torch.device) -> BSRNNTSE:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)

    # These saved buffers belong only to the unused alternate mel frontend.
    unused_buffers = {
        "speaker_model.preEmphasis.flipped_filter",
        "speaker_model.spk_encoder.spectrogram.window",
        "speaker_model.spk_encoder.mel_scale.fb",
    }
    weights = {key: value for key, value in state.items() if key not in unused_buffers}

    model = BSRNNTSE()
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"Checkpoint {path} does not match the BSRNNTSE parameter names or shapes: {exc}") from exc

    try:
        return model.to(device).eval()
    except RuntimeError as exc:
        raise RuntimeError(f"Cannot move BSRNNTSE loaded from checkpoint {path} to device {device}: {exc}") from exc


# Configuration ---------------------------------------------------------------------------


def _setting_error(name: str, value: Any, expected: str) -> ValueError:
    return ValueError(f"{name}={value!r} (type={type(value).__name__}); expected {expected}.")


def _required_setting(config: Config, name: str, section: str = "", required_type: type | None = None) -> Any:
    """Report missing or malformed configuration sections with their full setting names."""
    if not isinstance(config, Mapping):
        raise _setting_error(
            section or "configuration",
            config,
            "a mapping of setting names to values",
        )

    label = f"{section}.{name}" if section else name
    if name not in config:
        raise ValueError(f"Missing required configuration setting {label!r}; no value was provided.")

    value = config[name]
    if required_type is not None and not isinstance(value, required_type):
        raise _setting_error(f"{section}.{name}" if section else name, value, f"a {required_type.__name__}")
    return value


def _window_samples(config: Config) -> tuple[int, int]:
    """Read strictly integer window and hop sample counts, with migration errors."""
    for legacy in ("window_length_sec", "hop_length_sec"):
        if legacy in config:
            replacement = legacy.removesuffix("_sec") + "_samples"
            raise ValueError(
                f"inference.{legacy}={config[legacy]!r} uses seconds and is no longer supported; "
                f"replace it with inference.{replacement}, an integer sample count at {SAMPLE_RATE} Hz."
            )

    # A window needs at least 257 samples for the model's STFT reflection padding.
    # Check the exact type because bool is also an int in Python.
    counts = []
    for name, minimum in (
        ("window_length_samples", 257),
        ("hop_length_samples", 1),
    ):
        value = _required_setting(config, name, "inference")
        if type(value) is not int or not minimum <= value <= sys.maxsize:
            raise _setting_error(
                f"inference.{name}",
                value,
                f"an integer sample count in [{minimum}, {sys.maxsize}] at {SAMPLE_RATE} Hz",
            )
        counts.append(value)

    window, hop = counts
    if hop > window:
        raise _setting_error(
            "inference.hop_length_samples",
            hop,
            f"an integer sample count in [1, {window}] (window_length_samples)",
        )

    return window, hop


def validate_inference(config: Config) -> None:
    """Check inference mode and window/gain settings before model initialization."""
    mode = _required_setting(config, "mode", "inference")
    if mode not in ("single", "windowed"):
        raise _setting_error("inference.mode", mode, "the string 'single' or 'windowed'")

    # Window and overlap settings do not apply to a single forward pass.
    if mode == "single":
        return

    _window_samples(config)
    window_type = _required_setting(config, "window_type", "inference")
    choices = ("ones", "hann", "sqrt_hann")
    if window_type not in choices:
        raise _setting_error("inference.window_type", window_type, f"one of the strings {choices!r}")

    # Check that all numeric gain settings are finite before comparing their ranges.
    gain = _required_setting(config, "gain_matching", "inference")
    for name in (
        "overlap_energy_threshold",
        "clamp_min",
        "clamp_max",
        "ema_alpha",
    ):
        value = _required_setting(gain, name, "inference.gain_matching")
        try:
            finite = math.isfinite(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise _setting_error(f"inference.gain_matching.{name}", value, "a finite number") from exc

        if not finite:
            raise _setting_error(f"inference.gain_matching.{name}", value, "a finite number")

    threshold = gain["overlap_energy_threshold"]
    low = gain["clamp_min"]
    high = gain["clamp_max"]
    alpha = gain["ema_alpha"]

    if threshold < 0:
        raise _setting_error(
            "inference.gain_matching.overlap_energy_threshold",
            threshold,
            "a finite number >= 0",
        )

    if not 0 < low <= high:
        raise ValueError(
            f"inference.gain_matching.clamp_min={low!r} (type={type(low).__name__}), "
            f"inference.gain_matching.clamp_max={high!r} (type={type(high).__name__}); "
            "expected finite numbers with 0 < clamp_min <= clamp_max."
        )

    if not 0 <= alpha <= 1:
        raise _setting_error(
            "inference.gain_matching.ema_alpha",
            alpha,
            "a finite number in [0, 1]",
        )

    _required_setting(config, "flatten_edge_weights", "inference", required_type=bool)
    for name in ("enabled", "dont_apply_gain_below_threshold"):
        _required_setting(gain, name, "inference.gain_matching", required_type=bool)


# Single-pass and windowed inference -------------------------------------------------------


@torch.inference_mode()
def infer(
    model: nn.Module,
    mixture: torch.Tensor,
    enrollment: torch.Tensor,
    config: Config,
) -> torch.Tensor:
    """Compute enrollment embeddings once, then extract using the selected mode.

    Both inputs have shape (batch, samples). The model requests the original
    mixture sample count during synthesis. Mixture and enrollment are peak
    normalized for inference; the prediction is restored to the supplied
    mixture's scale. Optional audio I/O normalization is handled outside this
    function.
    """
    # Normalize each batch item separately and retain the mixture's original scale.
    scale = mixture.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    enrollment_scale = enrollment.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    mixture = mixture / scale
    enrollment = enrollment / enrollment_scale

    # All windows reuse the same speaker embeddings.
    embeddings = model.speaker_model(enrollment)
    if config["mode"] == "single":
        prediction = model(mixture.to(model.device), enrollment, embeddings)
    else:
        prediction = infer_windowed(model, mixture, enrollment, embeddings, config)

    return prediction * scale


def infer_windowed(
    model: nn.Module,
    mixture: torch.Tensor,
    enrollment: torch.Tensor,
    embeddings: Embeddings,
    config: Config,
) -> torch.Tensor:
    """Reconstruct overlapping windows with optional energy-gated gain matching.

    The caller disables gradients and handles normalization and scale restoration.
    Pad to complete windows before counting chunks; trim synthesis to the input length.
    Analysis chunks share enrollment embeddings;
    synthesis weights average overlaps. Optional flat boundary weights prevent
    Hann endpoints from erasing the first and last samples.
    """
    window, hop = _window_samples(config)
    length = mixture.shape[-1]

    # 1 chunk
    if length - window <= hop:
        return model(mixture.to(model.device), enrollment, embeddings).to(mixture.device)

    # Cover short clips with one full window, then align the last window to the hop.
    # The padded length must satisfy (padded_length - window) % hop == 0.
    padded_length = max(length, window)
    padded_length += (window - padded_length) % hop
    padding = padded_length - length
    inputs = F.pad(mixture, (0, padding), mode="constant")

    chunks = 1 + (inputs.shape[-1] - window) // hop

    assert config["window_type"] in {"hann", "sqrt_hann", "ones"}, "Invalid window type."

    # Non-overlapping windows need uniform weights; overlapping windows may taper.
    # If overlap == 1 and window_type is "hann", the overlapping sample would receive 0 weight.
    overlap = window - hop
    if overlap > 1 and config["window_type"] != "ones":
        weights = torch.hann_window(window, periodic=False, device=mixture.device, dtype=mixture.dtype)
        if config["window_type"] == "sqrt_hann":
            weights = weights.clamp_min(0.0).sqrt()
    else:
        weights = mixture.new_ones(window)

    # Accumulate both predictions and weights so overlaps can be averaged later.
    total = mixture.new_zeros((mixture.shape[0], padded_length))
    weight_sum = mixture.new_zeros(padded_length)

    current_gain = mixture.new_ones((mixture.shape[0], 1))
    gain = config["gain_matching"]
    match_gain = gain["enabled"] and overlap > 0

    for index in range(chunks):
        start = index * hop
        end = start + window
        chunk_input = inputs[:, start:end]
        chunk = model(chunk_input.to(model.device), enrollment, embeddings).to(mixture.device)

        # Match the new window to the reconstructed signal in their shared region.
        chunk_gain = current_gain
        if match_gain and index > 0:
            overlap_end = start + overlap
            overlap_weights = weight_sum[start:overlap_end].clamp_min(1e-8)
            previous = total[:, start:overlap_end] / overlap_weights
            new = chunk[:, :overlap]
            chunk_gain = match_overlap_gain(previous, new, current_gain, gain)

        # Boundary samples have no neighboring window to compensate for Hann zeros.
        chunk_weights = weights
        if config["flatten_edge_weights"] and (index == 0 or index == chunks - 1):
            chunk_weights = weights.clone()
            if index == 0:
                chunk_weights[:hop] = 1.0
            if index == chunks - 1:
                chunk_weights[-hop:] = 1.0

        scaled_chunk = chunk * chunk_gain
        total[:, start:end] += scaled_chunk * chunk_weights.unsqueeze(0)
        weight_sum[start:end] += chunk_weights
        current_gain = chunk_gain.detach()

    # Remove the padding and divide by the accumulated overlap weights.
    output_weights = weight_sum[:length].clamp_min(1e-8).unsqueeze(0)
    return total[:, :length] / output_weights


def match_overlap_gain(
    previous: torch.Tensor,
    new: torch.Tensor,
    current_gain: torch.Tensor,
    gain: Config,
) -> torch.Tensor:
    """Estimate a clamped least-squares overlap gain and smooth it with an EMA.

    Only overlaps whose old and new mean-square energies exceed the threshold
    update the gain. Quiet overlaps either retain the prior gain or use unity.
    """
    threshold = gain["overlap_energy_threshold"]
    new_squared = new.pow(2)
    previous_energy = previous.pow(2).mean(1, keepdim=True)
    new_energy = new_squared.mean(1, keepdim=True)
    valid = (previous_energy > threshold) & (new_energy > threshold)

    # The least-squares gain minimizes the difference between the two overlaps.
    correlation = (previous * new).sum(1, keepdim=True)
    new_power = new_squared.sum(1, keepdim=True).clamp_min(1e-8)
    candidate = correlation / new_power
    candidate = candidate.clamp(gain["clamp_min"], gain["clamp_max"])

    # Smooth valid updates; quiet overlaps keep their prior gain or reset to unity.
    value = current_gain.clone()
    alpha = gain["ema_alpha"]
    value[valid] = alpha * current_gain[valid] + (1.0 - alpha) * candidate[valid]

    if gain["dont_apply_gain_below_threshold"]:
        value[~valid] = 1.0

    return value


# Audio manifests, pairing, and output safety -----------------------------------------------


def _validate_audio(audio: torch.Tensor, context: str) -> None:
    """Describe invalid waveform contents without dumping the waveform."""
    details = f"shape={tuple(audio.shape)}, dtype={audio.dtype}, device={audio.device}, samples={audio.numel()}"
    if not audio.numel():
        raise ValueError(f"{context}: audio is empty ({details}); expected at least one finite sample.")

    if not torch.isfinite(audio).all():
        nan_count = torch.isnan(audio).sum().item()
        inf_count = torch.isinf(audio).sum().item()
        raise ValueError(
            f"{context}: audio contains nonfinite samples (NaN={nan_count}, infinity={inf_count}; {details}); "
            "expected all sample values to be finite (no NaN or +/-inf)."
        )


def read_directory_entries(source: Path) -> dict[str, Path]:
    """Read recursive audio files into resolved paths keyed by relative POSIX filenames."""
    entries = {}
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            entries[path.relative_to(source).as_posix()] = path.resolve()

    if not entries:
        raise ValueError(
            f"No audio entries in {source}: found 0; expected at least one audio file in the directory tree "
            f"with a supported extension ({', '.join(sorted(AUDIO_EXTENSIONS))})."
        )

    return entries


def read_scp_entries(source: Path) -> dict[str, Path]:
    """Read ``key audio-path`` SCP rows into resolved paths.

    Paths may contain spaces; blank lines are ignored, duplicate keys are rejected,
    and shell pipes are not executed. Relative paths resolve against the SCP's parent.
    """
    entries = {}
    try:
        rows = source.read_text(encoding="utf-8").splitlines()
    except UnicodeError as exc:
        raise ValueError(
            f"SCP file {source} is not valid UTF-8 text: {exc}; expected UTF-8 'key audio-path' rows."
        ) from exc

    for number, line in enumerate(rows, 1):
        line = line.strip()
        if not line:
            continue

        # Split only at the key: the remaining path may contain spaces.
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(
                f"Invalid SCP row at {source}:{number}: {line!r}; expected 'key audio-path' "
                "with a nonempty key and audio path."
            )

        key, value = parts
        if key in entries:
            raise ValueError(
                f"Duplicate SCP key {key!r} at {source}:{number}: first audio path={entries[key]}, "
                f"repeated audio path={value!r}; expected each key to appear once."
            )

        path = Path(value).expanduser()
        entries[key] = (source.parent / path).resolve()

    if not entries:
        raise ValueError(f"No audio entries in {source}: found 0; expected at least one 'key audio-path' row.")

    return entries


def read_entries(source: Path) -> dict[str, Path]:
    """Read an audio directory or SCP file into resolved paths keyed by input identifiers."""
    if source.is_dir():
        return read_directory_entries(source)
    return read_scp_entries(source)


def pair_inputs(mixtures: Path, enrollments: Path, output: Path) -> list[AudioPair]:
    """Return sorted (key, mixture, enrollment, destination) tuples.

    Each input may be a directory or SCP file, with identical keys across inputs.
    Reject missing files, path traversal, colliding WAV names, and destinations
    that would overwrite source files.
    The caller supplies resolved absolute paths.
    """
    # Keeping outputs outside input trees prevents them from becoming future inputs.
    for source in (mixtures, enrollments):
        if source.is_dir() and output.is_relative_to(source):
            raise ValueError(
                f"Output directory {output} is inside input tree {source}; "
                "expected the output directory to be outside all input directory trees."
            )

    mixture_entries = read_entries(mixtures)
    enrollment_entries = read_entries(enrollments)
    if mixture_entries.keys() != enrollment_entries.keys():
        missing_enrollments = sorted(mixture_entries.keys() - enrollment_entries.keys())
        missing_mixtures = sorted(enrollment_entries.keys() - mixture_entries.keys())
        raise ValueError(
            f"Input keys differ between mixtures={mixtures} ({len(mixture_entries)} keys) and "
            f"enrollments={enrollments} ({len(enrollment_entries)} keys); expected identical key sets. "
            f"Missing enrollments ({len(missing_enrollments)} total, first 5): "
            f"{missing_enrollments[:5]}; "
            f"missing mixtures ({len(missing_mixtures)} total, first 5): {missing_mixtures[:5]}"
        )

    # Reserve the manifest path and protect every input from being overwritten.
    sources = set(mixture_entries.values()) | set(enrollment_entries.values()) | {mixtures, enrollments}
    manifest_path = output / "prediction.scp"
    destinations = {manifest_path: "<prediction.scp manifest>"}
    if manifest_path.resolve() in sources:
        raise ValueError(
            f"Output manifest {manifest_path} resolves to input {manifest_path.resolve()}; "
            "expected an output path distinct from all input files."
        )

    pairs = []
    for key in sorted(mixture_entries):
        relative = Path(key)
        reason = None
        if relative.is_absolute():
            reason = "the key is an absolute path"
        elif ".." in relative.parts:
            reason = "the key contains a '..' path component"
        elif not relative.name:
            reason = "the key has no filename"
        elif any(character.isspace() for character in key):
            reason = "the key contains whitespace"

        if reason is not None:
            raise ValueError(
                f"Unsafe output key {key!r}: {reason}; expected a nonempty relative filename "
                f"without '..' components or whitespace under output directory {output}."
            )

        relative = relative.with_suffix(".wav")

        # Resolve symlinks before checking containment and collisions.
        destination = (output / relative).resolve()
        if not destination.is_relative_to(output):
            raise ValueError(
                f"Unsafe output path for key {key!r}: resolved destination {destination} is outside {output}; "
                "expected all output files to remain inside the output directory."
            )

        if destination in destinations:
            raise ValueError(
                f"Unsafe output collision: key {key!r} resolves to {destination}, already assigned to "
                f"{destinations[destination]!r}; expected a unique WAV destination for every key."
            )

        if destination in sources:
            raise ValueError(
                f"Unsafe output path for key {key!r}: destination {destination} would overwrite an input; "
                "expected output files to be distinct from every mixture, enrollment, and SCP input."
            )

        mixture_path = mixture_entries[key]
        enrollment_path = enrollment_entries[key]
        for role, path in (("mixture", mixture_path), ("enrollment", enrollment_path)):
            if not path.is_file():
                actual = "path does not exist" if not path.exists() else "path is not a regular file"
                raise ValueError(
                    f"Missing audio file for {role} key {key!r}: {path} ({actual}); expected an existing audio file."
                )

        destinations[destination] = key
        pairs.append((key, mixture_path, enrollment_path, destination))

    return pairs


def read_audio(path: Path, normalize_input: bool = False) -> torch.Tensor:
    """Read finite audio, mix to mono, resample to 16 kHz, and remove DC.

    Return float32 (1, samples) audio. Reject empty or DC-only waveforms because
    they cannot provide meaningful mixture or enrollment information. Retain
    amplitude by default; optionally peak-normalize both mixtures and enrollments.
    """
    try:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"Cannot decode audio file {path}: {type(exc).__name__}: {exc}; "
            "expected a readable audio file in a format supported by libsndfile."
        ) from exc

    audio = torch.from_numpy(samples.T)
    if audio.shape[0] > 1:
        warnings.warn(
            f"Expected single channel audio! File {path} has {audio.shape[0]} channels. "
            "Averaging to mono, which may lead to unwanted behavior! "
            "Consider converting to mono before running the inference.",
        )
        audio = audio.mean(dim=0, keepdim=True)

    if rate != SAMPLE_RATE:
        audio = resample(audio, rate, SAMPLE_RATE)

    # Remove the waveform's DC offset before optional peak normalization.
    dc = audio.mean()
    audio = audio - dc
    if audio.abs().max() == 0:
        raise ValueError(
            f"Audio file {path} is silent after DC removal: removed mean={dc.item()}, remaining peak=0, "
            f"samples={audio.numel()} at {SAMPLE_RATE} Hz; expected a waveform with nonzero variation."
        )

    if normalize_input:
        audio = peak_normalize(audio)
    else:
        # peak_normalize performs this validation.
        # If it's turned off, we need to validate that the audio is correct (non-empty, no nans or infs).
        _validate_audio(audio, f"Audio file {path} at {rate} Hz")

    return audio


def peak_normalize(audio: torch.Tensor) -> torch.Tensor:
    """Scale finite audio to the largest positive PCM16 level; retain zero output."""
    _validate_audio(audio, "Cannot peak-normalize audio")
    peak = audio.abs().max()
    if peak > 0:
        return PCM_PEAK * audio / peak

    return audio


def reusable_wav(path: Path) -> bool:
    """Accept readable, finite, nonempty mono 16 kHz WAVs for resume.

    This deliberately does not compare output length, source identity, or model
    settings. Use ``overwrite: true`` when inputs or inference settings change.
    """
    try:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        return (
            rate == SAMPLE_RATE
            and samples.shape[0] > 0
            and samples.shape[1] == 1
            and bool(torch.isfinite(torch.from_numpy(samples)).all())
        )
    except (OSError, RuntimeError):
        return False


@contextmanager
def atomic_path(destination: Path) -> Iterator[Path]:
    """Yield a sibling temporary path, replace on success, and clean up on failure."""
    # Same directory keeps os.replace atomic (no cross-filesystem move).
    try:
        descriptor, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    except FileNotFoundError:
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)

    os.close(descriptor)
    temporary = Path(name)

    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_audio(path: Path, audio: torch.Tensor, normalize_output: bool = False) -> None:
    """Atomically write finite (1, samples) audio as mono 16 kHz PCM16.

    Retain amplitude by default; optional peak normalization fits the PCM16 range.
    Values outside that range clip during PCM16 encoding when normalization is off.
    """
    _validate_audio(audio, f"Cannot write prediction to {path}")
    if normalize_output:
        audio = peak_normalize(audio)

    audio = audio.squeeze(0).cpu()

    try:
        with atomic_path(path) as temporary:
            sf.write(
                temporary,
                audio.numpy(),
                SAMPLE_RATE,
                format="WAV",
                subtype="PCM_16",
            )
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot write PCM16 WAV to {path} (shape={tuple(audio.shape)}, dtype={audio.dtype}, "
            f"sample_rate={SAMPLE_RATE} Hz): {type(exc).__name__}: {exc}"
        ) from exc


# Execution -------------------------------------------------------------------------------


def load_config(config_path: str | Path) -> Config:
    """Read the YAML runtime settings and validate inference mode and windowing."""
    config_path = Path(config_path).expanduser().resolve()

    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeError) as exc:
        raise ValueError(f"Cannot parse configuration {config_path}: {exc}; expected valid UTF-8 YAML.") from exc

    if not isinstance(config, dict):
        raise ValueError(
            f"Configuration {config_path} must be a YAML mapping of setting names to values; "
            f"got {config!r} (type={type(config).__name__})."
        )

    try:
        validate_inference(_required_setting(config, "inference"))
    except ValueError as exc:
        raise ValueError(f"Invalid configuration {config_path}: {exc}") from exc

    return config


def select_device(device_name: str) -> torch.device:
    """Resolve auto to CUDA when available, otherwise CPU; reject unsupported devices."""
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        device = torch.device(device_name)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise _setting_error(
            "device",
            device_name,
            f"'auto', 'cpu', 'cuda', or 'cuda:N'; PyTorch reports: {exc}",
        ) from exc

    if device.type not in {"cpu", "cuda"}:
        raise _setting_error(
            "device",
            device_name,
            "a CPU or CUDA device ('auto', 'cpu', 'cuda', or 'cuda:N')",
        )

    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            f"device={device_name!r} requests CUDA, but torch.cuda.is_available()=False "
            f"(PyTorch CUDA version={torch.version.cuda!r}); expected 'cpu'/'auto' or an available CUDA device."
        )

    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(
            f"device={device_name!r} selects CUDA index {device.index}, but device_count={torch.cuda.device_count()}; "
            "expected 0 <= CUDA index < device_count."
        )

    return device


def seed_everything(seed=42):
    """Seed Python, NumPy, and PyTorch random number generators."""
    random_seed(seed)

    # Child processes read this when initializing their hash seed at startup.
    os.environ["PYTHONHASHSEED"] = str(seed)

    np_random_seed(seed)
    # PyTorch seeds both CPU and accelerator generators with this call.
    torch.manual_seed(seed)


def configure_runtime(config: Config) -> None:
    """Set the seed, thread count, and deterministic Torch/CUDA backend options."""
    seed_everything(config.get("seed", 42))

    # Prefer reproducible computations over backend speed optimizations.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.set_num_threads(config.get("num_threads", 1))
    torch.use_deterministic_algorithms(True)


def run(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    *,
    checkpoint: str | Path,
    mixtures: str | Path,
    enrollments: str | Path,
    output_dir: str | Path,
    mem_efficient: bool = False,
) -> None:
    """Validate paired inputs, lazily load the model, and atomically write predictions.

    Existing reusable WAVs are skipped unless overwrite is enabled. A complete,
    sorted prediction.scp is replaced only after every pair succeeds. Failures
    identify the affected key, and completed WAVs can be reused on the next run.
    The default config is bundled with the package; checkpoints are supplied externally.
    Explicit paths, including required input/output paths, resolve from the working directory.
    """
    config_path = Path(config_path).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().resolve()
    mixtures = Path(mixtures).expanduser().resolve()
    enrollments = Path(enrollments).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    manifest_path = output_dir / "prediction.scp"
    resolved_manifest_path = manifest_path.resolve()

    for resource_name, resource_path in (("checkpoint", checkpoint), ("configuration", config_path)):
        if resolved_manifest_path == resource_path:
            raise ValueError(
                f"Output manifest {manifest_path} would overwrite {resource_name} {resource_path}; "
                f"expected the manifest and {resource_name} to have distinct paths."
            )

    config = load_config(config_path)
    pairs = pair_inputs(mixtures, enrollments, output_dir)

    try:
        device = select_device(_required_setting(config, "device"))
        configure_runtime(config)
        overwrite = _required_setting(config, "overwrite", required_type=bool)
    except (ValueError, RuntimeError, TypeError) as exc:
        raise ValueError(f"Invalid runtime settings in configuration {config_path}: {exc}") from exc

    normalize_input = _required_setting(config, "normalize_input", required_type=bool)
    normalize_output = _required_setting(config, "normalize_output", required_type=bool)
    mixture_device = torch.device("cpu") if mem_efficient and config["inference"]["mode"] == "windowed" else device

    # Load weights only when an output needs computing; resumed runs may skip all files.
    model = None
    index = []
    for key, mixture, enrollment, destination in tqdm(
        pairs,
        desc="Inference",
        unit="file",
        dynamic_ncols=True,
    ):
        index.append(f"{key} {destination}\n")
        if not overwrite and reusable_wav(destination):
            continue

        stage = f"loading checkpoint {checkpoint} on device {device}"
        try:
            if model is None:
                model = load_model(checkpoint, device)

            # Keep the stage description current so failures identify the operation.
            stage = f"reading mixture audio {mixture} and moving it to {mixture_device}"
            mixture_audio = read_audio(mixture, normalize_input=normalize_input).to(mixture_device)

            stage = f"reading enrollment audio {enrollment} and moving it to {device}"
            enrollment_audio = read_audio(enrollment, normalize_input=normalize_input).to(device)

            stage = (
                f"extracting speech on {device} from mixture={mixture} (shape={tuple(mixture_audio.shape)}) "
                f"with enrollment={enrollment} (shape={tuple(enrollment_audio.shape)})"
            )
            prediction = infer(model, mixture_audio, enrollment_audio, config["inference"])

            stage = f"writing prediction WAV {destination}"
            write_audio(destination, prediction, normalize_output=normalize_output)
        except Exception as exc:
            raise RuntimeError(f"Cannot process key {key!r} while {stage}: {type(exc).__name__}: {exc}") from exc

    # Publish a complete manifest only after all pairs have succeeded.
    with atomic_path(manifest_path) as temporary:
        temporary.write_text("".join(index), encoding="utf-8")


if __name__ == "__main__":
    main()
