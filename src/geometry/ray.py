"""Ray class for ray tracing.

A ray is parameterized as r(t) = origin + t * direction, where t > 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .vec3 import Vec3


@dataclass
class Ray:
    """A ray with origin and direction.

    Attributes:
        origin: Starting point of the ray.
        direction: Direction vector (not necessarily unit length).
    """

    origin: Vec3 = field(default_factory=Vec3)
    direction: Vec3 = field(default_factory=lambda: Vec3(0, 0, -1))

    def at(self, t: float) -> Vec3:
        """Evaluate the ray at parameter *t*."""
        return self.origin + t * self.direction


if __name__ == "__main__":
    r = Ray(Vec3(0, 0, 0), Vec3(1, 0, 0))
    print(f"Ray: origin={r.origin}, dir={r.direction}")
    print(f"r(0) = {r.at(0)}")
    print(f"r(1) = {r.at(1)}")
    print(f"r(2.5) = {r.at(2.5)}")
