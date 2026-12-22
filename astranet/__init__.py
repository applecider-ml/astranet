"""ASTRANet: Anomaly-aware spectroscopic transient classification, novelty detection, and conformal calibration."""

from .model import (
    ASTRANet,
    CLASS_NAMES,
    COARSE_NAMES,
    FINE_TO_COARSE,
    SUBTYPE_LIST,
    SUBTYPE_TO_IDX,
    map_subtype,
    parse_opt_float,
)
from .predict import Ensemble
from .novelty import Novelty

__version__ = "1.0.0"
__all__ = [
    "ASTRANet",
    "Ensemble",
    "Novelty",
    "CLASS_NAMES",
    "COARSE_NAMES",
    "FINE_TO_COARSE",
    "SUBTYPE_LIST",
    "SUBTYPE_TO_IDX",
    "map_subtype",
    "parse_opt_float",
]
