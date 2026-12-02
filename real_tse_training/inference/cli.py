# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
# SPDX-License-Identifier: MIT

"""Parse inference arguments before loading the model and audio dependencies."""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

# Runtime constants and tensor conventions.
# This has to be set (ideally) before any CUDA-related framework import (i.e., torch).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "configs" / "inference" / "single_pass.yaml"


def add_inference_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Runtime YAML settings (default: %(default)s).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to an external tensor-only checkpoint with speaker weights.",
    )
    parser.add_argument(
        "--mixtures",
        type=Path,
        required=True,
        help="Mixture audio directory or SCP file, chosen independently of the enrollment format.",
    )
    parser.add_argument(
        "--enrollments",
        type=Path,
        required=True,
        help="Enrollment audio directory or SCP file with matching keys (directory keys are relative audio filenames).",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory for WAVs and prediction.scp.",
    )
    parser.add_argument(
        "--mem-efficient",
        action="store_true",
        help="GPU memory-efficient mode for windowed inference that only loads the inferred chunk "
        "to the GPU memory, while keeping the rest of the tensors on the CPU.",
    )


def run_inference(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if __package__:
        from .inference import run
    else:
        from inference import run

    run(
        args.config,
        checkpoint=args.checkpoint,
        mixtures=args.mixtures,
        enrollments=args.enrollments,
        output_dir=args.output_dir,
        mem_efficient=args.mem_efficient,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract the enrolled speaker from mixture audio.")
    add_inference_arguments(parser)
    run_inference(parser.parse_args(argv), parser)
