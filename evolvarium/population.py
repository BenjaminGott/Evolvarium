"""Struct-of-arrays storage for one species."""

from __future__ import annotations

import numpy as np

from .brain import BrainLayout

# Per-animal arrays, with their dtype and trailing shape.
_FIELDS: dict[str, tuple[type, tuple[int, ...]]] = {
    "pos": (np.float64, (2,)),
    "heading": (np.float64, ()),
    "speed": (np.float64, ()),  # current speed, world units per tick
    "energy": (np.float64, ()),
    "age": (np.int64, ()),
    "generation": (np.int64, ()),
    "uid": (np.int64, ()),
    "parent": (np.int64, ()),
    "children": (np.int64, ()),
    "catches": (np.int64, ()),  # predators: prey eaten; prey: unused
    "digest": (np.int64, ()),  # predators: ticks left before they can eat again
}


class Population:
    """All individuals of one species. Rows are individuals."""

    def __init__(self, name: str, layout: BrainLayout):
        self.name = name
        self.layout = layout
        self.next_uid = 0
        for key, (dtype, shape) in _FIELDS.items():
            setattr(self, key, np.zeros((0, *shape), dtype=dtype))
        self.genome = np.zeros((0, layout.genome_size))
        # Last sensor inputs / hidden activations / outputs, kept for rendering and analysis.
        self.inputs = np.zeros((0, layout.n_in))
        self.hidden = np.zeros((0, layout.hidden))
        self.outputs = np.zeros((0, layout.n_out))

    def __len__(self) -> int:
        return self.pos.shape[0]

    def add(
        self,
        pos: np.ndarray,
        heading: np.ndarray,
        energy: np.ndarray,
        genome: np.ndarray,
        generation: np.ndarray,
        parent: np.ndarray,
    ) -> np.ndarray:
        """Append ``n`` individuals. Returns their uids."""
        n = pos.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        uids = np.arange(self.next_uid, self.next_uid + n, dtype=np.int64)
        self.next_uid += n
        new = {
            "pos": pos,
            "heading": heading,
            "speed": np.zeros(n),
            "energy": energy,
            "age": np.zeros(n, dtype=np.int64),
            "generation": generation.astype(np.int64),
            "uid": uids,
            "parent": parent.astype(np.int64),
            "children": np.zeros(n, dtype=np.int64),
            "catches": np.zeros(n, dtype=np.int64),
            "digest": np.zeros(n, dtype=np.int64),
        }
        for key, value in new.items():
            setattr(self, key, np.concatenate([getattr(self, key), value]))
        self.genome = np.concatenate([self.genome, genome])
        self.inputs = np.concatenate([self.inputs, np.zeros((n, self.layout.n_in))])
        self.hidden = np.concatenate([self.hidden, np.zeros((n, self.layout.hidden))])
        self.outputs = np.concatenate([self.outputs, np.zeros((n, self.layout.n_out))])
        return uids

    def keep(self, mask: np.ndarray) -> None:
        """Keep only the rows where ``mask`` is True."""
        for key in (*_FIELDS, "genome", "inputs", "hidden", "outputs"):
            setattr(self, key, getattr(self, key)[mask])

    def state_dict(self) -> dict[str, np.ndarray]:
        data = {key: getattr(self, key) for key in (*_FIELDS, "genome")}
        data["next_uid"] = np.array(self.next_uid)
        return data

    def load_state_dict(self, data: dict[str, np.ndarray]) -> None:
        for key in (*_FIELDS, "genome"):
            setattr(self, key, np.array(data[key]))
        self.next_uid = int(data["next_uid"])
        n = len(self)
        self.inputs = np.zeros((n, self.layout.n_in))
        self.hidden = np.zeros((n, self.layout.hidden))
        self.outputs = np.zeros((n, self.layout.n_out))
