"""Closed-form ALOHA throughput (Forouzan 5e, Ch 12)."""

from __future__ import annotations

import numpy as np


def pure_aloha(g: np.ndarray | float) -> np.ndarray | float:
    """S = G e^(-2G); maximum 1/(2e) ≈ 0.184 at G = 0.5."""
    return g * np.exp(-2 * g)


def slotted_aloha(g: np.ndarray | float) -> np.ndarray | float:
    """S = G e^(-G); maximum 1/e ≈ 0.368 at G = 1."""
    return g * np.exp(-g)


def slotted_aloha_finite(g: np.ndarray | float, n_stations: int) -> np.ndarray | float:
    """Slotted ALOHA with N stations, each sending with p = G/N per slot.

    S = G (1 - G/N)^(N-1); tends to G e^(-G) as N grows.
    """
    p = g / n_stations
    return n_stations * p * (1 - p) ** (n_stations - 1)
