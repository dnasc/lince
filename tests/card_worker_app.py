"""`lince serve` whose uvicorn workers answer with their pid, for tests that need to see which
worker served a request. Run as ``python -m tests.card_worker_app <lince arguments>``."""

import os
import sys

import uvicorn

from lince.cli import commands
from lince.cli.main import main
from lince.serving.api import app_from_env


def app():
    instance = app_from_env()

    @instance.middleware("http")
    async def worker_pid(request, call_next):
        response = await call_next(request)
        response.headers["X-Test-Worker"] = str(os.getpid())
        return response

    return instance


def _run_workers(args) -> None:
    uvicorn.run(
        "tests.card_worker_app:app",
        factory=True,
        workers=args.workers,
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    commands._run_workers = _run_workers
    main(sys.argv[1:])
