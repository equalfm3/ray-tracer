"""3D vector and point operations for ray tracing.

Provides a lightweight Vec3 class with arithmetic, dot/cross products,
normalization, and random sampling on the unit sphere and hemisphere.
All operations use numpy for performance.
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass


@dataclass
class Vec3:
    """A 3D vector or point.

    Supports element-wise arithmetic, dot/cross products, and random
    sampling for Monte Carlo integration.
    """

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    # --- Arithmetic ---

    def __add__(self, other: Vec3) -> Vec3:
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vec3) -> Vec3:
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, other: float | Vec3) -> Vec3:
        if isinstance(other, Vec3):
            return Vec3(self.x * other.x, self.y * other.y, self.z * other.z)
        return Vec3(self.x * other, self.y * other, self.z * other)

    def __rmul__(self, scalar: float) -> Vec3:
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)

    def __truediv__(self, scalar: float) -> Vec3:
        inv = 1.0 / scalar
        return Vec3(self.x * inv, self.y * inv, self.z * inv)

    def __neg__(self) -> Vec3:
        return Vec3(-self.x, -self.y, -self.z)

    # --- Products ---

    def dot(self, other: Vec3) -> float:
        """Dot product of two vectors."""
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vec3) -> Vec3:
        """Cross product of two vectors."""
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    # --- Length ---

    def length_squared(self) -> float:
        """Squared magnitude (avoids sqrt)."""
        return self.x * self.x + self.y * self.y + self.z * self.z

    def length(self) -> float:
        """Euclidean magnitude."""
        return math.sqrt(self.length_squared())

    def unit(self) -> Vec3:
        """Return a unit-length copy."""
        return self / self.length()

    def near_zero(self, eps: float = 1e-8) -> bool:
        """True if all components are near zero."""
        return abs(self.x) < eps and abs(self.y) < eps and abs(self.z) < eps

    # --- Numpy interop ---

    def to_array(self) -> np.ndarray:
        """Convert to numpy array."""
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @classmethod
    def from_array(cls, a: np.ndarray) -> Vec3:
        """Create from numpy array."""
        return cls(float(a[0]), float(a[1]), float(a[2]))

    # --- Random sampling ---

    @staticmethod
    def random(lo: float = 0.0, hi: float = 1.0) -> Vec3:
        """Random vector with components in [lo, hi)."""
        rng = np.random.random(3) * (hi - lo) + lo
        return Vec3(float(rng[0]), float(rng[1]), float(rng[2]))

    @staticmethod
    def random_in_unit_sphere() -> Vec3:
        """Uniform random point inside the unit sphere (rejection sampling)."""
        while True:
            p = Vec3.random(-1.0, 1.0)
            if p.length_squared() < 1.0:
                return p

    @staticmethod
    def random_unit_vector() -> Vec3:
        """Uniform random direction on the unit sphere."""
        return Vec3.random_in_unit_sphere().unit()

    @staticmethod
    def random_in_hemisphere(normal: Vec3) -> Vec3:
        """Random unit vector in the hemisphere around *normal*."""
        v = Vec3.random_unit_vector()
        return v if v.dot(normal) > 0.0 else -v

    @staticmethod
    def random_cosine_direction() -> Vec3:
        """Cosine-weighted random direction in the +Z hemisphere.

        Used for importance sampling of Lambertian BRDFs.
        """
        r1 = np.random.random()
        r2 = np.random.random()
        phi = 2.0 * math.pi * r1
        sqrt_r2 = math.sqrt(r2)
        x = math.cos(phi) * sqrt_r2
        y = math.sin(phi) * sqrt_r2
        z = math.sqrt(1.0 - r2)
        return Vec3(x, y, z)

    @staticmethod
    def random_in_unit_disk() -> Vec3:
        """Uniform random point in the unit disk (z=0)."""
        while True:
            p = Vec3(
                float(np.random.random() * 2.0 - 1.0),
                float(np.random.random() * 2.0 - 1.0),
                0.0,
            )
            if p.length_squared() < 1.0:
                return p


def reflect(v: Vec3, n: Vec3) -> Vec3:
    """Reflect vector *v* about normal *n*."""
    return v - 2.0 * v.dot(n) * n


def refract(uv: Vec3, n: Vec3, etai_over_etat: float) -> Vec3:
    """Refract unit vector *uv* through surface with normal *n*."""
    cos_theta = min((-uv).dot(n), 1.0)
    r_out_perp = etai_over_etat * (uv + cos_theta * n)
    r_out_parallel = -math.sqrt(abs(1.0 - r_out_perp.length_squared())) * n
    return r_out_perp + r_out_parallel


if __name__ == "__main__":
    a = Vec3(1, 2, 3)
    b = Vec3(4, 5, 6)
    print(f"a = {a}")
    print(f"b = {b}")
    print(f"a + b = {a + b}")
    print(f"a . b = {a.dot(b)}")
    print(f"a x b = {a.cross(b)}")
    print(f"|a| = {a.length():.4f}")
    print(f"unit(a) = {a.unit()}")
    print(f"reflect({a.unit()}, {Vec3(0,1,0)}) = {reflect(a.unit(), Vec3(0,1,0))}")
    print(f"random_unit = {Vec3.random_unit_vector()}")
    print(f"cosine_dir = {Vec3.random_cosine_direction()}")
