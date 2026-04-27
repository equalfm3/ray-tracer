"""Ray-sphere intersection.

Solves the quadratic formed by substituting the ray equation into the
sphere equation. Returns the nearest positive hit with surface normal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .vec3 import Vec3
from .ray import Ray
from .aabb import AABB


@dataclass
class HitRecord:
    """Information about a ray-surface intersection.

    Attributes:
        point: World-space hit point.
        normal: Outward-facing surface normal (always opposes the ray).
        t: Ray parameter at the hit.
        front_face: True if the ray hit the outside of the surface.
        material_id: Index into the scene's material list.
        u: Texture coordinate u (0-1).
        v: Texture coordinate v (0-1).
    """

    point: Vec3
    normal: Vec3
    t: float
    front_face: bool
    material_id: int = 0
    u: float = 0.0
    v: float = 0.0

    def set_face_normal(self, ray: Ray, outward_normal: Vec3) -> None:
        """Set normal to always point against the ray direction."""
        self.front_face = ray.direction.dot(outward_normal) < 0
        self.normal = outward_normal if self.front_face else -outward_normal


@dataclass
class Sphere:
    """A sphere primitive.

    Attributes:
        center: Center point.
        radius: Sphere radius.
        material_id: Index into the scene's material list.
    """

    center: Vec3
    radius: float
    material_id: int = 0

    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
        """Test ray-sphere intersection.

        Args:
            ray: The ray to test.
            t_min: Minimum valid parameter.
            t_max: Maximum valid parameter.

        Returns:
            HitRecord if hit, None otherwise.
        """
        oc = ray.origin - self.center
        a = ray.direction.dot(ray.direction)
        half_b = oc.dot(ray.direction)
        c = oc.dot(oc) - self.radius * self.radius
        discriminant = half_b * half_b - a * c

        if discriminant < 0:
            return None

        sqrtd = math.sqrt(discriminant)
        root = (-half_b - sqrtd) / a
        if root < t_min or root > t_max:
            root = (-half_b + sqrtd) / a
            if root < t_min or root > t_max:
                return None

        point = ray.at(root)
        outward_normal = (point - self.center) / self.radius
        rec = HitRecord(
            point=point,
            normal=outward_normal,
            t=root,
            front_face=True,
            material_id=self.material_id,
        )
        rec.set_face_normal(ray, outward_normal)

        # Spherical UV coordinates
        theta = math.acos(max(-1.0, min(1.0, -outward_normal.y)))
        phi = math.atan2(-outward_normal.z, outward_normal.x) + math.pi
        rec.u = phi / (2.0 * math.pi)
        rec.v = theta / math.pi
        return rec

    def bounding_box(self) -> AABB:
        """Return the axis-aligned bounding box of this sphere."""
        r = Vec3(self.radius, self.radius, self.radius)
        return AABB(self.center - r, self.center + r)


if __name__ == "__main__":
    s = Sphere(Vec3(0, 0, -3), 1.0)
    r = Ray(Vec3(0, 0, 0), Vec3(0, 0, -1))
    hit = s.hit(r, 0.001, 1e30)
    if hit:
        print(f"Hit sphere at t={hit.t:.4f}, point={hit.point}, normal={hit.normal}")
        print(f"UV: ({hit.u:.3f}, {hit.v:.3f}), front_face={hit.front_face}")
    else:
        print("Miss")

    r_miss = Ray(Vec3(0, 0, 0), Vec3(0, 1, 0))
    print(f"Miss test: {s.hit(r_miss, 0.001, 1e30)}")
    print(f"AABB: {s.bounding_box().minimum} -> {s.bounding_box().maximum}")
