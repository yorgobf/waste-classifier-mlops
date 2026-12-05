"""RealWaste class labels, their stable index mapping, and the bin each class goes in.

The class names match the RealWaste dataset folder names exactly. The order of
``CLASSES`` defines the model's output indices, so it must never change once a model
has been trained: changing it would silently relabel every prediction.
"""

from __future__ import annotations

from typing import Final

CLASSES: Final[tuple[str, ...]] = (
    "Cardboard",
    "Food Organics",
    "Glass",
    "Metal",
    "Miscellaneous Trash",
    "Paper",
    "Plastic",
    "Textile Trash",
    "Vegetation",
)

NUM_CLASSES: Final[int] = len(CLASSES)

CLASS_TO_IDX: Final[dict[str, int]] = {name: i for i, name in enumerate(CLASSES)}
IDX_TO_CLASS: Final[dict[int, str]] = dict(enumerate(CLASSES))

RECYCLING: Final[str] = "recycling"
COMPOST: Final[str] = "compost"
LANDFILL: Final[str] = "landfill"
BINS: Final[tuple[str, ...]] = (RECYCLING, COMPOST, LANDFILL)

CLASS_TO_BIN: Final[dict[str, str]] = {
    "Cardboard": RECYCLING,
    "Glass": RECYCLING,
    "Metal": RECYCLING,
    "Paper": RECYCLING,
    "Plastic": RECYCLING,
    "Food Organics": COMPOST,
    "Vegetation": COMPOST,
    "Miscellaneous Trash": LANDFILL,
    "Textile Trash": LANDFILL,
}


def class_to_index(name: str) -> int:
    """Return the model output index for a class name (raises KeyError if unknown)."""
    return CLASS_TO_IDX[name]


def index_to_class(index: int) -> str:
    """Return the class name for a model output index (raises KeyError if out of range)."""
    return IDX_TO_CLASS[index]


def bin_for(name: str) -> str:
    """Return the bin ("recycling", "compost" or "landfill") for a class name."""
    return CLASS_TO_BIN[name]
