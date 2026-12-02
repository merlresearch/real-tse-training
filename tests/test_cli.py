# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
# SPDX-License-Identifier: MIT

"""Check command routing and help without importing the inference runtime."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from real_tse_training import cli
from real_tse_training.inference import cli as inference_cli


@pytest.mark.parametrize("arguments", [[], ["unknown"]])
def test_cli_requires_a_known_subcommand(arguments, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)
    assert error.value.code == 2
    assert "infer" in capsys.readouterr().err


@pytest.mark.parametrize("arguments", [["--help"], ["infer", "--help"]])
def test_help_lists_commands_and_options(arguments, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)
    assert error.value.code == 0
    output = capsys.readouterr().out
    assert ("--checkpoint" if arguments[0] == "infer" else "infer") in output


def test_cli_import_does_not_load_model_dependencies():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import real_tse_training.cli; "
            "assert 'torch' not in sys.modules; assert 'wespeaker' not in sys.modules",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("entrypoint", [cli.main, inference_cli.main])
@pytest.mark.parametrize("mem_efficient", [False, True])
def test_cli_forwards_all_inference_paths(tmp_path, monkeypatch, entrypoint, mem_efficient):
    received = []

    def run(config_path, **kwargs):
        received.append((config_path, kwargs))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "real_tse_training.inference.inference",
        SimpleNamespace(run=run),
    )
    arguments = [
        "--checkpoint",
        "weights.pt",
        "--mixtures",
        "mixtures.scp",
        "--enrollments",
        "enrollments.scp",
        "--output_dir",
        "out",
    ]
    if mem_efficient:
        arguments.append("--mem-efficient")
    if entrypoint is cli.main:
        arguments.insert(0, "infer")
    entrypoint(arguments)

    assert received == [
        (
            inference_cli.DEFAULT_CONFIG_PATH,
            {
                "checkpoint": Path("weights.pt"),
                "mixtures": Path("mixtures.scp"),
                "enrollments": Path("enrollments.scp"),
                "output_dir": Path("out"),
                "mem_efficient": mem_efficient,
            },
        )
    ]


@pytest.mark.parametrize("entrypoint", [cli.main, inference_cli.main])
def test_infer_requires_explicit_checkpoint_from_another_directory(tmp_path, monkeypatch, capsys, entrypoint):
    received = []

    def run(config_path, **kwargs):
        received.append((config_path, kwargs))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "real_tse_training.inference.inference",
        SimpleNamespace(run=run),
    )
    arguments = ["--mixtures", "mix.scp", "--enrollments", "enroll.scp", "--output-dir", "out"]
    if entrypoint is cli.main:
        arguments.insert(0, "infer")
    with pytest.raises(SystemExit) as error:
        entrypoint(arguments)

    assert error.value.code == 2
    assert "the following arguments are required: --checkpoint" in capsys.readouterr().err
    assert received == []


@pytest.mark.parametrize("entrypoint", [cli.main, inference_cli.main])
def test_infer_propagates_the_original_runtime_error(monkeypatch, entrypoint):
    failure = ValueError("device='invalid' (type=str); expected 'cpu' or 'cuda'.")

    def run(*args, **kwargs):
        raise failure

    monkeypatch.setitem(
        sys.modules,
        "real_tse_training.inference.inference",
        SimpleNamespace(run=run),
    )
    arguments = [
        "--checkpoint",
        "weights.pt",
        "--mixtures",
        "mix.scp",
        "--enrollments",
        "enroll.scp",
        "--output-dir",
        "out",
    ]
    if entrypoint is cli.main:
        arguments.insert(0, "infer")

    with pytest.raises(ValueError) as error:
        entrypoint(arguments)

    assert error.value is failure


def test_default_config_is_repository_single_pass_config_from_any_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    expected = Path(__file__).resolve().parents[1] / "configs/inference/single_pass.yaml"
    assert inference_cli.DEFAULT_CONFIG_PATH == expected
    assert expected.is_file()
