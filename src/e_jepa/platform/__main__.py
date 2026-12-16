"""Command line interface for platform project manifests."""
from __future__ import annotations

import argparse
import json
import sys

from .manifest import validate_manifest


def main() -> int:
    parser = argparse.ArgumentParser(prog="e-jepa-platform")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="validate one world, robot, or benchmark manifest")
    validate.add_argument("manifest")
    args = parser.parse_args()

    data, issues = validate_manifest(args.manifest)
    if issues:
        print(json.dumps({"status": "invalid", "manifest": args.manifest, "issues": issues}, indent=2))
        return 2
    print(json.dumps({
        "status": "valid",
        "manifest": args.manifest,
        "kind": data["kind"],
        "id": data["id"],
        "version": data["manifest_version"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
