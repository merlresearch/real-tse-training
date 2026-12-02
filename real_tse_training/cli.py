# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
# SPDX-License-Identifier: MIT

"""Command-line entry point for Real-TSE tools."""

import argparse
from collections.abc import Sequence

from .inference.cli import add_inference_arguments, run_inference


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Real-TSE target speaker extraction tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    inference = commands.add_parser("infer", help="Extract the enrolled speaker from mixture audio.")
    add_inference_arguments(inference)
    args = parser.parse_args(argv)
    run_inference(args, inference)
