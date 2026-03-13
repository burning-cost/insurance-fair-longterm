"""Fairness adjustment methods for multi-state transition models.

Three approaches from arXiv:2602.04791:

- postprocess: Discrimination-free rates (Lindholm 2022 adapted to transition level)
- preprocess: Optimal transport covariate transformation
- reweight: Inverse probability weighting

An optional in-process adversarial method is in inprocess.py (requires torch).
"""

from .postprocess import DiscriminationFreeRates
from .preprocess import OptimalTransportTransformer
from .reweight import ExposureReweighter

__all__ = [
    "DiscriminationFreeRates",
    "OptimalTransportTransformer",
    "ExposureReweighter",
]
