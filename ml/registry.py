"""Model-registry helpers shared by training, continuous training and rollback.

    python -m ml.registry champion <name>                   # print the champion version (or "none")
    python -m ml.registry set-champion <name> <version>     # move the champion alias

The app always serves models:/<name>@champion, so "promote" and "roll back" are both just
"move the alias".
"""

from __future__ import annotations

import argparse
import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

CHAMPION = "champion"


def get_champion(
    name: str, alias: str = CHAMPION, client: MlflowClient | None = None
) -> str | None:
    """Version number the alias points to, or None if the model or the alias doesn't exist."""
    client = client or MlflowClient()
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException as exc:
        if exc.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE", "NOT_FOUND"):
            return None
        raise


def set_champion(
    name: str, version: str | int, alias: str = CHAMPION, client: MlflowClient | None = None
) -> None:
    """Point the alias at a version (the version must exist)."""
    client = client or MlflowClient()
    client.set_registered_model_alias(name, alias, str(version))


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(description="Champion alias helpers.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("champion", help="print the champion version")
    p.add_argument("name")
    p = sub.add_parser("set-champion", help="point the champion alias at a version")
    p.add_argument("name")
    p.add_argument("version")
    args = parser.parse_args(argv)

    if args.cmd == "champion":
        print(get_champion(args.name) or "none")
    else:
        set_champion(args.name, args.version)
        print(f"{args.name}@{CHAMPION} -> version {args.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
