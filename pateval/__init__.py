"""Evaluation harness for patent retrieval benchmarks.

Encodes and scores a benchmark while keeping the *reading budget* --- how much of each document a system
encoded --- as an explicit variable rather than a property of the model. Models plug in through the
`TextEncoder` protocol in `pateval.encoders`; the scoring functions exported here also work on precomputed
vectors.

The exports below are imported on first use, so that a program that only reads `pateval.registry` needs
nothing beyond the standard library.
"""

from __future__ import annotations

import importlib

from typing import TYPE_CHECKING, Any

__version__ = "0.6.0"

if TYPE_CHECKING:
    from pateval.scoring import Result, build_run, check_reproduction, evaluate
    from pateval.tasks import FieldView, Reading, RetrievalTask

_EXPORTS = {
    "Result": "pateval.scoring",
    "build_run": "pateval.scoring",
    "check_reproduction": "pateval.scoring",
    "evaluate": "pateval.scoring",
    "FieldView": "pateval.tasks",
    "Reading": "pateval.tasks",
    "RetrievalTask": "pateval.tasks",
}

__all__ = [
    "FieldView",
    "Reading",
    "Result",
    "RetrievalTask",
    "__version__",
    "build_run",
    "check_reproduction",
    "evaluate",
]


# The submodules that the package imported, and so bound as attributes, before its exports became lazy.
_SUBMODULES = ("scoring", "tasks")


def __dir__() -> list[str]:
    return sorted({*__all__, *_SUBMODULES, *(name for name in globals() if name.startswith("__"))})


if not TYPE_CHECKING:  # type checkers see only the declared exports

    def __getattr__(name: str) -> Any:
        if name in _EXPORTS:
            return getattr(importlib.import_module(_EXPORTS[name]), name)
        if name in _SUBMODULES:
            return importlib.import_module(f"pateval.{name}")
        raise AttributeError(f"module 'pateval' has no attribute {name!r}")
