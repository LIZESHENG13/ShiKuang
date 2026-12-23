"""ShiKuang: Autoregressive in Time, Parallel in Polyphony."""

from shikuang.model import DID2DARModel, HPDiDModel, ShiKuangModel
from shikuang.representation import (
    CHORD_NAMES,
    CHORD_SCALES,
    CHORD_TONES,
    K_MAX,
    build_vocab_maps,
    detect_slice_chords,
    parse_single_piece,
    slices_to_midi,
)
from shikuang.text_model import TextShiKuangModel

__all__ = [
    "ShiKuangModel",
    "HPDiDModel",
    "DID2DARModel",
    "TextShiKuangModel",
    "K_MAX",
    "CHORD_NAMES",
    "CHORD_TONES",
    "CHORD_SCALES",
    "build_vocab_maps",
    "detect_slice_chords",
    "parse_single_piece",
    "slices_to_midi",
]
