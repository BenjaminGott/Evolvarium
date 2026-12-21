"""Tiny batched MLP brains.

Each animal owns a flat genome vector. The genome is the concatenation of the
weights of a ``n_in -> hidden -> n_out`` network with tanh activations. All the
brains of a species are stored in one ``(N, G)`` array and evaluated in one
batched ``einsum``: no Python loop over animals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BrainLayout:
    n_in: int
    hidden: int
    n_out: int

    @property
    def sizes(self) -> tuple[int, int, int, int]:
        return (
            self.n_in * self.hidden,  # W1
            self.hidden,  # b1
            self.hidden * self.n_out,  # W2
            self.n_out,  # b2
        )

    @property
    def genome_size(self) -> int:
        return sum(self.sizes)

    def unpack(self, genomes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split ``(N, G)`` genomes into ``W1 (N,I,H)``, ``b1 (N,H)``, ``W2 (N,H,O)``, ``b2 (N,O)``."""
        n = genomes.shape[0]
        s1, s2, s3, _ = self.sizes
        w1 = genomes[:, :s1].reshape(n, self.n_in, self.hidden)
        b1 = genomes[:, s1 : s1 + s2]
        w2 = genomes[:, s1 + s2 : s1 + s2 + s3].reshape(n, self.hidden, self.n_out)
        b2 = genomes[:, s1 + s2 + s3 :]
        return w1, b1, w2, b2

    def random(self, n: int, rng: np.random.Generator, std: float) -> np.ndarray:
        """Random genomes. Weights are scaled by fan-in so activations stay in tanh's range."""
        g = rng.normal(0.0, std, size=(n, self.genome_size))
        s1, s2, s3, _ = self.sizes
        g[:, :s1] /= np.sqrt(self.n_in)
        g[:, s1 + s2 : s1 + s2 + s3] /= np.sqrt(self.hidden)
        return g


def forward(layout: BrainLayout, genomes: np.ndarray, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate every brain on its own input row.

    Returns ``(outputs (N,O), hidden activations (N,H))``, both in ``[-1, 1]``.
    """
    if genomes.shape[0] == 0:
        return np.zeros((0, layout.n_out)), np.zeros((0, layout.hidden))
    w1, b1, w2, b2 = layout.unpack(genomes)
    hidden = np.tanh(np.einsum("ni,nih->nh", inputs, w1) + b1)
    out = np.tanh(np.einsum("nh,nho->no", hidden, w2) + b2)
    return out, hidden


def mutate(genomes: np.ndarray, rng: np.random.Generator, rate: float, std: float) -> np.ndarray:
    """Gaussian point mutations: each gene mutates with probability ``rate``."""
    mask = rng.random(genomes.shape) < rate
    noise = rng.normal(0.0, std, size=genomes.shape)
    return genomes + mask * noise
