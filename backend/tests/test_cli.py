"""The `fableton` command line: the devices listing and the commands that were already there."""

from __future__ import annotations

import pytest

from fableton import cli


def test_devices_lists_outputs_and_marks_the_default(capsys, monkeypatch):
    devices = [{"index": 2, "name": "Studio Monitors", "default": False}, {"index": 5, "name": "Built-in Output", "default": True}]
    monkeypatch.setattr("fableton.engine.process.list_devices", lambda: devices)
    assert cli.main(["devices"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["2  Studio Monitors", "5  Built-in Output (default)"]
    assert sum("(default)" in line for line in lines) == 1


def test_devices_with_no_output_device_still_exits_zero(capsys, monkeypatch):
    monkeypatch.setattr("fableton.engine.process.list_devices", lambda: [])
    assert cli.main(["devices"]) == 0
    assert capsys.readouterr().out.strip() == "No output devices found."


def test_live_commands_still_exist(monkeypatch):
    # Parsing is enough: nothing here may reach a real Live, so each command is stopped at its first step.
    for argv in (["live-setup"], ["live-buses"], ["set", "check", "plan.py"]):
        monkeypatch.setattr(cli, "load_settings", lambda: (_ for _ in ()).throw(RuntimeError("stop")))
        monkeypatch.setattr(cli.sets_cli, "run", lambda args: 0)
        if argv[0] == "set":
            assert cli.main(argv) == 0
        else:
            with pytest.raises(RuntimeError, match="stop"):
                cli.main(argv)
