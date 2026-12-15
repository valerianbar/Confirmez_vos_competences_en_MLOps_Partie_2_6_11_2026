"""Temps d'exécution des fonctions du projet, publié en métrique OpenTelemetry.

Chaque fonction décorée par ``@timed`` enregistre sa durée (ms) dans l'histogramme
``scoring.function.duration``, avec l'attribut ``function`` (ex. ``ScoringModel.predict_proba``) :
dans Prometheus, ``scoring_function_duration_milliseconds_bucket{function="..."}``.

L'histogramme est branché par l'API au démarrage (``use_histogram``). Tant qu'il ne l'est pas
(scripts, tests unitaires), le décorateur appelle simplement la fonction. Le coût de la mesure
est de l'ordre de la microseconde, négligeable devant les fonctions mesurées (millisecondes).

Pour le détail de *toutes* les fonctions appelées (pandas, CatBoost…), utiliser le profileur :
``scripts/profile_inference.py`` (cProfile).
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from typing import ParamSpec, Protocol, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


class _Histogram(Protocol):
    def record(self, amount: float, attributes: dict[str, str] | None = None) -> None: ...


_histogram: _Histogram | None = None


def use_histogram(histogram: _Histogram | None) -> None:
    """Branche (ou débranche avec None) l'histogramme qui reçoit les durées."""
    global _histogram
    _histogram = histogram


def timed(func: Callable[P, R]) -> Callable[P, R]:
    """Mesure la durée de chaque appel de `func` (même en cas d'exception)."""
    name = func.__qualname__

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        histogram = _histogram
        if histogram is None:
            return func(*args, **kwargs)
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            histogram.record((time.perf_counter() - start) * 1000, {"function": name})

    return wrapper
