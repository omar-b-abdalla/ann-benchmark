"""Smoke test: the package imports and the CLI parses its defaults."""

import pytest

from annbench import cli


def test_help_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])
    assert exc_info.value.code == 0
    assert "--target-recall" in capsys.readouterr().out
