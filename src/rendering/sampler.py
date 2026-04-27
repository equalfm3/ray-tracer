"""Stratified and importance sampling for Monte Carlo integration.

Provides sample generation strategies that reduce variance compared
to pure random sampling. Stratified sampling divides the pixel into
a grid and jitters within each cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geometry.vec3 import Vec3


@dataclass
class StratifiedSampler:
    """Stratified (jittered) sampler for pixel sub-sampling.

    Divides each pixel into a grid of strata and generates one
    jittered sample per stratum. This ensures more uniform coverage
    than pure random sampling.

    Attributes:
        samples_per_pixel: Total number of samples (rounded to nearest square).
    """

    samples_per_pixel: int = 16

    def generate_pixel_samples(self) -> list[tuple[float, float]]:
        """Generate stratified 2D samples within [0, 1)^2.

        Returns:
            List of (u, v) sample offsets for a single pixel.
        """
        n = max(1, int(math.sqrt(self.samples_per_pixel)))
        samples: list[tuple[float, float]] = []
        for j in range(n):
            for i in range(n):
                u = (i + float(np.random.random())) / n
                v = (j + float(np.random.random())) / n
                samples.append((u, v))
        return samples

    @property
    def actual_samples(self) -> int:
        """Actual number of samples (nearest perfect square)."""
        n = max(1, int(math.sqrt(self.samples_per_pixel)))
        return n * n


def cosine_hemisphere_pdf(cos_theta: float) -> float:
    """PDF for cosine-weighted hemisphere sampling.

    Args:
        cos_theta: Cosine of the angle between the sample and the normal.

    Returns:
        Probability density value.
    """
    return max(cos_theta, 0.0) / math.pi


def uniform_hemisphere_pdf() -> float:
    """PDF for uniform hemisphere sampling.

    Returns:
        Constant probability density (1 / 2pi).
    """
    return 1.0 / (2.0 * math.pi)


def random_on_hemisphere(normal: Vec3) -> tuple[Vec3, float]:
    """Sample a random direction on the hemisphere around *normal*.

    Uses cosine-weighted importance sampling for better convergence
    with Lambertian BRDFs.

    Args:
        normal: Surface normal defining the hemisphere.

    Returns:
        Tuple of (sampled direction, pdf value).
    """
    direction = Vec3.random_cosine_direction()

    # Build ONB from normal
    w = normal.unit()
    a = Vec3(1, 0, 0) if abs(w.x) < 0.9 else Vec3(0, 1, 0)
    v = w.cross(a).unit()
    u = w.cross(v)

    world_dir = (u * direction.x + v * direction.y + w * direction.z).unit()
    cos_theta = max(world_dir.dot(normal), 0.0)
    pdf = cosine_hemisphere_pdf(cos_theta)

    return world_dir, max(pdf, 1e-8)


if __name__ == "__main__":
    sampler = StratifiedSampler(samples_per_pixel=16)
    samples = sampler.generate_pixel_samples()
    print(f"Stratified sampler: {sampler.actual_samples} samples")
    for i, (u, v) in enumerate(samples):
        print(f"  Sample {i}: ({u:.3f}, {v:.3f})")

    print(f"\nCosine PDF at cos_theta=1.0: {cosine_hemisphere_pdf(1.0):.4f}")
    print(f"Cosine PDF at cos_theta=0.5: {cosine_hemisphere_pdf(0.5):.4f}")
    print(f"Uniform hemisphere PDF: {uniform_hemisphere_pdf():.4f}")

    normal = Vec3(0, 1, 0)
    direction, pdf = random_on_hemisphere(normal)
    print(f"\nHemisphere sample: dir={direction}, pdf={pdf:.4f}")
