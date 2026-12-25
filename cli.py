import argparse
import asyncio
import sys

import dotenv

from src.config import Config
from src.generator import Generator
from src.message import Message
from src.store import Store
from src.telemetry import Telemetry
from src.turn_stats import TurnStats
from src.utilities import parse_value

dotenv.load_dotenv()


def _parse_overrides(items: list[str]) -> dict:
    overrides: dict = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"Expected key=value: {item!r}")
        target = overrides
        *parents, leaf = key.split(".")
        for part in parents:
            target = target.setdefault(part, {})
        target[leaf] = parse_value(value)
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Get a single response from a character"
    )
    parser.add_argument("context_file", help="Path to the context YAML file")
    parser.add_argument(
        "prompt", nargs="?", help="User prompt (reads stdin if omitted)"
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a context value (dotted keys for nesting). Repeatable.",
    )
    parser.add_argument(
        "--keep-tags",
        action="store_true",
        help="Keep tags in the response instead of stripping them.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Print the resolved system prompt and exit.",
    )
    args = parser.parse_args()
    model = Store(args.context_file).load_state().model
    config = Config(
        args.context_file, model=model, overrides=_parse_overrides(args.overrides)
    )

    if args.render:
        print(config.system_prompt.rstrip())
        return

    prompt = args.prompt or sys.stdin.read().strip()
    if not prompt:
        parser.error("No prompt provided")
    generation = asyncio.run(
        Generator(Telemetry()).generate(
            config, [Message("user", prompt)], TurnStats("chat"), session_id="cli"
        )
    )
    print(generation.content if args.keep_tags else generation.display)


if __name__ == "__main__":
    main()
