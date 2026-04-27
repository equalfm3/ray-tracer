"""Möller-Trumbore ray-triangle intersection.

Computes intersection using barycentric coordinates without precomputing
the triangle's plane equation. One of the fastest known ray-triangle tests.
"""

from __future__ import annotations

from dataclasses import dataclass

from .vec3 import Vec3
from .ray import Ray
from .aabb import AABB
from .sphere import HitRecord


EPSILON = 1e-8


@dataclass
class Triangle:
    """A triangle primitive defined by three vertices.

    Attributes:
        v0: First vertex.
        v1: Second vertex.
        v2: Third vertex.
        material_id: Index into the scene's material list.
    """

    v0: Vec3
    v1: Vec3
    v2: Vec3
    material_id: int = 0

    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
        """Möller-Trumbore ray-triangle intersection.

        Args:
            ray: The ray to test.
            t_min: Minimum valid parameter.
            t_max: Maximum valid parameter.

        Returns:
            HitRecord if hit, None otherwise.
        """
        e1 = self.v1 - self.v0
        e2 = self.v2 - self.v0
        h = ray.direction.cross(e2)
        det = e1.dot(h)

        if abs(det) < EPSILON:
            return None  # Ray parallel to triangle

        inv_det = 1.0 / det
        s = ray.origin - self.v0
        u = inv_det * s.dot(h)
        if u < 0.0 or u > 1.0:
            return None

        q = s.cross(e1)
        v = inv_det * ray.direction.dot(q)
        if v < 0.0 or u + v > 1.0:
            return None

        t = inv_det * e2.dot(q)
        if t < t_min or t > t_max:
            return None

        point = ray.at(t)
        outward_normal = e1.cross(e2).unit()
        rec = HitRecord(
            point=point,
            normal=outward_normal,
            t=t,
            front_face=True,
            material_id=self.material_id,
            u=u,
            v=v,
        )
        rec.set_face_normal(ray, outward_normal)
        return rec

    def bounding_box(self) -> AABB:
        """Return the axis-aligned bounding box of this triangle."""
        small = Vec3(
            min(self.v0.x, self.v1.x, self.v2.x) - EPSILON,
            min(self.v0.y, self.v1.y, self.v2.y) - EPSILON,
            min(self.v0.z, self.v1.z, self.v2.z) - EPSILON,
        )
        big = Vec3(
            max(self.v0.x, self.v1.x, self.v2.x) + EPSILON,
            max(self.v0.y, self.v1.y, self.v2.y) + EPSILON,
            max(self.v0.z, self.v1.z, self.v2.z) + EPSILON,
        )
        return AABB(small, big)


if __name__ == "__main__":
    tri = Triangle(Vec3(0, 0, -2), Vec3(1, 0, -2), Vec3(0, 1, -2))
    r_hit = Ray(Vec3(0.1, 0.1, 0), Vec3(0, 0, -1))
    r_miss = Ray(Vec3(5, 5, 0), Vec3(0, 0, -1))

    hit = tri.hit(r_hit, 0.001, 1e30)
    if hit:
        print(f"Hit triangle at t={hit.t:.4f}, point={hit.point}")
        print(f"Barycentric: u={hit.u:.3f}, v={hit.v:.3f}")
        print(f"Normal: {hit.normal}, front_face={hit.front_face}")
    else:
        print("Unexpected miss")

    print(f"Miss test: {tri.hit(r_miss, 0.001, 1e30)}")
    print(f"AABB: {tri.bounding_box().minimum} -> {tri.bounding_box().maximum}")
