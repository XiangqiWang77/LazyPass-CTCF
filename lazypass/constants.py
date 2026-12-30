"""Canonical DNA alphabet, SNV substitution classes, and reverse-complement maps."""
from typing import Dict, List, Tuple
import numpy as np

BASES: Tuple[str, ...] = ("A", "C", "G", "T")
BASE_TO_IDX: Dict[str, int] = {b: i for i, b in enumerate(BASES)}

RC_BASE: Dict[str, str] = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}
_RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")

SNV_CLASSES: List[str] = [f"{r}>{a}" for r in BASES for a in BASES if r != a]
SNV_TO_IDX: Dict[str, int] = {s: i for i, s in enumerate(SNV_CLASSES)}
IDX_TO_SNV: Dict[int, str] = {i: s for i, s in enumerate(SNV_CLASSES)}

# For each ref base index (0..3), indices of the 3 valid substitution classes in SNV_CLASSES
REF_TO_SNV_INDICES: Dict[str, List[Tuple[str, int]]] = {
    r: [(a, SNV_TO_IDX[f"{r}>{a}"]) for a in BASES if a != r] for r in BASES
}

# Reverse-complement map on the 12 SNV classes (e.g. A>G <-> T>C)
RC_SNV_CLASS: Dict[str, str] = {
    f"{r}>{a}": f"{RC_BASE[r]}>{RC_BASE[a]}" for r in BASES for a in BASES if r != a
}
RC_SNV_IDX: np.ndarray = np.array(
    [SNV_TO_IDX[RC_SNV_CLASS[s]] for s in SNV_CLASSES], dtype=np.int64
)

# 6 canonical pyrimidine-centered substitution pairs
CANONICAL_PAIRS: List[Tuple[str, str]] = [
    ("C>A", "G>T"),
    ("C>G", "G>C"),
    ("C>T", "G>A"),
    ("T>A", "A>T"),
    ("T>C", "A>G"),
    ("T>G", "A>C"),
]
SNV_TO_PAIR_IDX: Dict[str, int] = {}
for _pidx, (_s1, _s2) in enumerate(CANONICAL_PAIRS):
    SNV_TO_PAIR_IDX[_s1] = _pidx
    SNV_TO_PAIR_IDX[_s2] = _pidx

IS_TRANSITION: Dict[str, bool] = {
    "A>G": True, "G>A": True, "C>T": True, "T>C": True,
    "A>C": False, "C>A": False, "A>T": False, "T>A": False,
    "C>G": False, "G>C": False, "G>T": False, "T>G": False,
}


def revcomp(seq: str) -> str:
    """Return reverse complement of a DNA string."""
    return seq.translate(_RC_TRANS)[::-1]


def snv_array_from_alleles(refs: List[str], alts: List[str]) -> np.ndarray:
    """Map lists of ref/alt single-character bases to SNV class indices [0..11]."""
    out = np.empty(len(refs), dtype=np.int64)
    for i, (r, a) in enumerate(zip(refs, alts)):
        out[i] = SNV_TO_IDX[f"{r.upper()}>{a.upper()}"]
    return out
