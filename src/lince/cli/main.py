"""Command line: ingest, disambiguate, apply deltas, compact, serve; project build / prior / train / evaluate.

Two ways to point at a knowledge base: ``--kb FILE`` (a DuckDB file, explicit flags as before) or
``--project DIR --profile classic|fast|quality`` (a directory made by ``lince build``; the
profile picks settings and artefacts, explicit flags still override it).

The parser lives in ``cli_parser``, one handler per subcommand in ``cli_commands``.
"""

from __future__ import annotations

from lince.cli.parser import build_parser


def main(argv: list[str] | None = None) -> None:
    from lince.core.env import EnvError
    from lince.project.project import ProjectError

    try:
        _main(argv)
    except (ProjectError, EnvError) as exc:
        raise SystemExit(f"error: {exc}") from exc


def _main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
