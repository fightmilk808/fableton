"""Command-line entry points: `fableton devices`, `fableton live-setup`, `fableton live-buses` and `fableton set ...`."""

from __future__ import annotations

import argparse
import sys

from fableton.config import load_settings
from fableton.live.client import LiveClient, LiveError
from fableton.live.setup import SetNotEmpty, build_template
from fableton.sets import cli as sets_cli


def _devices() -> int:
    """Print one `<index>  <name>` line per output device, ` (default)` after the one used when none is chosen."""
    from fableton.engine import process

    devices = process.list_devices()
    if not devices:
        print("No output devices found.")
    for d in devices:
        print(f"{d['index']}  {d['name']}{' (default)' if d['default'] else ''}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fableton")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices", help="List the sound cards the audio engine can play through")
    sub.add_parser("live-setup", help="Build the Fableton template into the open, empty Live set")
    sub.add_parser("live-buses", help="Add a bus track per deck with Ableton's Kamoni Live Strip and route the stems into it")
    sets_cli.add_parser(sub)
    args = parser.parse_args(argv)
    if args.cmd == "set":
        return sets_cli.run(args)
    if args.cmd == "devices":
        return _devices()
    settings = load_settings()
    if args.cmd == "live-setup":
        client = LiveClient(settings.live_host, settings.live_port)
        try:
            build_template(client)
        except SetNotEmpty as e:
            print(str(e), file=sys.stderr)
            return 2
        except LiveError as e:
            print(f"Live: {e}", file=sys.stderr)
            return 1
        finally:
            client.close()
        print("Template built. Save the set as 'Fableton'.")
    if args.cmd == "live-buses":
        from fableton.live.buses import build_buses

        client = LiveClient(settings.live_host, settings.live_port)
        try:
            buses = build_buses(client)
        except LiveError as e:
            print(f"Live: {e}", file=sys.stderr)
            return 1
        finally:
            client.close()
        print(f"Buses ready at track indices {buses}. Save the set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
