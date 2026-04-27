"""Axis-aligned bounding box for BVH acceleration.

An AABB is defined by two corner points (min, max). Ray-AABB intersection
uses the slab method: test overlap of ray parameter intervals along each axis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .vec3 import Vec3
from .ray import Ray


@dataclass
class AABB:
    """Axis-aligned bounding box.

    Attributes:
        minimum: Corner with smallest coordinates.
        maximum: Corner with largest coordinates.
    """

    minimum: Vec3 = field(default_factory=lambda: Vec3(math.inf, math.inf, math.inf))
    maximum: Vec3 = field(default_factory=lambda: Vec3(-math.inf, -math.inf, -math.inf))

    def hit(self, ray: Ray, t_min: float, t_max: float) -> bool:
        """Test ray-AABB intersection using the slab method.

        Args:
            ray: The ray to test.
            t_min: Minimum valid parameter.
            t_max: Maximum valid parameter.

        Returns:
            True if the ray intersects this box within [t_min, t_max].
        """
        for axis in range(3):
            origin = (self.minimum.x, self.minimum.y, self.minimum.z)[axis]
            end = (self.maximum.x, self.maximum.y, self.maximum.z)[axis]
            ray_o = (ray.origin.x, ray.origin.y, ray.origin.z)[axis]
            ray_d = (ray.direction.x, ray.direction.y, ray.direction.z)[axis]

            if abs(ray_d) < 1e-12:
                if ray_o < origin or ray_o > end:
                    return False
                continue

            inv_d = 1.0 / ray_d
            t0 = (origin - ray_o) * inv_d
            t1 = (end - ray_o) * inv_d
            if inv_d < 0.0:
                t0, t1 = t1, t0
            t_min = max(t0, t_min)
            t_max = min(t1, t_max)
            if t_max <= t_min:
                return False
        return True

    def surface_area(self) -> float:
        """Surface area of the bounding box (used by SAH)."""
        dx = self.maximum.x - self.minimum.x
        dy = self.maximum.y - self.minimum.y
        dz = self.maximum.z - self.minimum.z
        return 2.0 * (dx * dy + dy * dz + dz * dx)

    def longest_axis(self) -> int:
        """Return the index (0=x, 1=y, 2=z) of the longest axis."""
        dx = self.maximum.x - self.minimum.x
        dy = self.maximum.y - self.minimum.y
        dz = self.maximum.z - self.minimum.z
        if dx >= dy and dx >= dz:
            return 0
        return 1 if dy >= dz else 2

    def centroid(self) -> Vec3:
        """Center point of the bounding box."""
        return (self.minimum + self.maximum) * 0.5

    @staticmethod
    def surrounding_box(a: AABB, b: AABB) -> AABB:
        """Return the smallest AABB enclosing both *a* and *b*."""
        small = Vec3(
            min(a.minimum.x, b.minimum.x),
            min(a.minimum.y, b.minimum.y),
            min(a.minimum.z, b.minimum.z),
        )
        big = Vec3(
            max(a.maximum.x, b.maximum.x),
            max(a.maximum.y, b.maximum.y),
            max(a.maximum.z, b.maximum.z),
        )
        return AABB(small, big)

    @staticmethod
    def point_box(p: Vec3) -> AABB:
        """Degenerate AABB containing a single point."""
        return AABB(Vec3(p.x, p.y, p.z), Vec3(p.x, p.y, p.z))


if __name__ == "__main__":
    box = AABB(Vec3(-1, -1, -1), Vec3(1, 1, 1))
    r_hit = Ray(Vec3(0, 0, -5), Vec3(0, 0, 1))
    r_miss = Ray(Vec3(0, 0, -5), Vec3(0, 1, 0))
    print(f"Box: {box.minimum} -> {box.maximum}")
    print(f"Surface area: {box.surface_area():.2f}")
    print(f"Longest axis: {box.longest_axis()}")
    print(f"Ray hit: {box.hit(r_hit, 0.001, 1e30)}")
    print(f"Ray miss: {box.hit(r_miss, 0.001, 1e30)}")
