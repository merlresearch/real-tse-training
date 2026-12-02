<!--
Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
SPDX-License-Identifier: MIT
-->

# MERL REAL-TSE Training
[![arXiv](https://img.shields.io/badge/arXiv-2607.09043-b31b1b.svg)](https://arxiv.org/abs/2607.09043)

This repository provides the reference implementation of our **winning** system submitted to the [REAL-TSE Challenge - Task 2](https://real-tse.github.io/challenge/).

## Citation
If you use this repository, please cite:

Dominik Klement, Yoshiki Masuyama, Christoph Boeddeker, Kohei Saijo, Julius Richter, Gordon Wichern, and Jonathan Le Roux. "Technical Report for MERL's Real-TSE Challenge Submission." arXiv preprint arXiv:2607.09043 (2026).

```bibtex
@article{klement2026technical,
  title={Technical Report for MERL's Real-TSE Challenge Submission},
  author={Klement, Dominik and Masuyama, Yoshiki and Boeddeker, Christoph and Saijo, Kohei and Richter, Julius and Wichern, Gordon and Le Roux, Jonathan},
  journal={arXiv preprint arXiv:2607.09043},
  year={2026}
}
```

## Release Plan

- [x] Inference (1.0.0, Dec 2026)
- [ ] Data Preprocessing
- [ ] Training Pipeline


## Installation

The recommended base installation uses Git LFS so that released checkpoints are downloaded as complete files rather than Git LFS pointer files:

```bash
git lfs install
git clone https://github.com/merlresearch/real-tse-training
cd real-tse-training
```

Installation requires Python 3.12 environment, which can be created using `conda` as:

```bash
conda create -n rtse python=3.12 -y
conda activate rtse
```

To install the package and all the dependencies, run:
```bash
python -m pip install .
```
To select a particular cuda (or cpu only) torch version, we recommend using `--extra-index-url` flag, e.g.:
```bash
python -m pip install . --extra-index-url https://download.pytorch.org/whl/cu130
```
or installing torch manually before installing this package.

For full reproducibility, we also provide [requirements_pinned.txt](requirements_pinned.txt) with pinned versions of all the packages.

The distribution is named `real-tse-training`; its Python import package is
`real_tse_training`. Inference code and the default config are in the
`real_tse_training.inference` subpackage.

## Usage

### Input formats

The inference requires two inputs: mixtures and enrollments. Each can be a directory or SCP file.
Mixture and enrollment keys must match exactly (described below).

- **SCP files (recommended):** each nonempty line is `key audio-path`. Mixture and enrollment
  keys must match exactly. Duplicate keys are rejected. Paths can be absolute or relative, and can contain spaces.
  Relative paths get resolved relative to the SCP file. Shell commands and pipe inputs are not supported.
- **Directories:** audio files are found recursively, with case-insensitive extension matching. The following extensions are supported:
  `.wav`, `.flac`, `.mp3`, `.aif`, `.aiff`.
  Keys are POSIX audio filenames relative to the specified directory (i.e., `nested/example.wav /path/to/nested/example.wav`),
  including their extensions. Two directory inputs must have identical relative
  audio filenames (i.e., relative path structure must be identical).

Both directory and SCP inputs are decoded with SoundFile; therefore, codec availability depends on the installed libsndfile.

An example of `mixtures.scp`:
```
recording_a /path/to/mixture_a.wav
recording_b path/to/mixture_b.wav
```

An example of `enrollments.scp`:
```
recording_a /path/to/enrollment_a.wav
recording_b path/to/enrollment_b.wav
```

### Checkpoints
We provide the following checkpoints in `./checkpoints` directory:
- **best_ter.pt** - Achieved the best combined eval TER and **was not** trained with metric-aware loss functions.
- **balanced.pt** - Achieved balanced scores across the four metrics on the combined eval set and **was** trained
                      with metric-aware loss functions.

Model checkpoints are not included with pip installation. Specify the path using `--checkpoint` flag.

### Checkpoint Results on REAL-TSE Subsets

**DEV**

| Checkpoint | TER (%) ↓ | DNSMOS ↑ | SPK-SIM ↑ | F1 ↑ |
|:---|:---:|:---:|:---:|:---:|
| Best TER | **35.83** | 2.89 | 0.47 | 0.87 |
| Best balance | 39.27 | **2.99** | **0.56** | **0.89** |

**EVAL1**

| Checkpoint | TER (%) ↓ | DNSMOS ↑ | SPK-SIM ↑ | F1 ↑ |
|:---|:---:|:---:|:---:|:---:|
| Best TER | **34.31** | 2.95 | 0.49 | 0.86 |
| Best balance | 41.47 | **3.03** | **0.60** | **0.88** |

**EVAL2**

| Checkpoint | TER (%) ↓ | DNSMOS ↑ | SPK-SIM ↑ | F1 ↑ |
|:---|:---:|:---:|:---:|:---:|
| Best TER | **45.01** | 2.82 | 0.41 | 0.85 |
| Best balance | 47.61 | **2.94** | **0.49** | **0.86** |


### Run Inference
After installation, run inference from any directory:

```bash
real-tse-training infer \
  --checkpoint ./checkpoints/best_ter.pt \
  --mixtures /path/to/mixtures.scp \
  --enrollments /path/to/enrollments.scp \
  --output-dir ./predictions
```

The optional `--config` argument defaults to
[configs/inference/single_pass.yaml](configs/inference/single_pass.yaml).

Alternatively, inference can be executed using `python -m real_tse_training infer`,
`python -m real_tse_training.inference`, or directly via
`python real_tse_training/inference/inference.py`, all of which accept the same arguments.

#### Efficient Option for Very Long Audio Inference
By default, the entire mixture is loaded to the GPU memory even for the `windowed` inference mode.

If the input audio is too long or the GPU memory is small, add `--mem-efficient` flag.\
It ensures only the inferred audio chunk is moved to the GPU, while the rest of the computation is carried away on CPU.

Although memory-efficient, extensive amount of CPU<->GPU data transfers slows down the inference.

### Relative Path Resolution

- Audio paths resolve relative to the scp file path (i.e., scp path `audio/example1.wav` inside an scp file located at `/path/to/file.scp` gets resolved to `/path/to/audio/example1.wav`).
- All the other paths resolve relative to the working directory (e.g., config, checkpoint, output directory).

Generally, we recommend using absolute paths.


### Inference settings

We provide two configuration files for [single pass](configs/inference/single_pass.yaml) and [windowed](configs/inference/windowed.yaml) inference. The default setting is single pass. If the recording length causes out-of-memory issues, switch to windowed inference.

### Outputs and resume

Each matched input key specifies a WAV name under `output-dir` and is saved to `prediction.scp`.
If either input is a directory, these keys are relative audio filenames, including their extensions.
The output filename replaces the key's final extension with `.wav`, or appends `.wav` if the key has no extension
(for example, `nested/example.flac` produces `nested/example.wav`).
Keys that would produce the same output filename are rejected.

Outputs are mono 16 kHz PCM16 WAVs, with peak normalization applied only when
`normalize_output: true` ([configs/inference/single_pass.yaml](configs/inference/single_pass.yaml)). With normalization off, values outside the PCM16 range
clip during encoding.

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md) for our policy on contributions.


## Copyright and License

Released under MIT license, as found in the [LICENSE.md](LICENSE.md).


All files, except as noted below:

```
Copyright (c) 2026 Mitsubishi Electric Research Laboratories (MERL)
SPDX-License-Identifier: MIT
```

The following file:
- `real_tse_training/inference/model.py`

was adapted from [https://github.com/wenet-e2e/wesep/blob/master/wesep/models/tse_bsrnn_spk.py](https://github.com/wenet-e2e/wesep/blob/master/wesep/models/tse_bsrnn_spk.py) (WeSpeaker license included in [LICENSE](https://github.com/wenet-e2e/wesep/blob/master/LICENSE), local copy in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)):
```
Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
Copyright (c) 2025 Ke Zhang (kylezhang1118@gmail.com)
```
