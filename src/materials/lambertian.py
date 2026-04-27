"""Lambertian (diffuse) material.

Scatters light uniformly in all directions with BRDF = albedo / pi.
Uses cosine-weighted hemisphere sampling for importance sampling,
which matches the BRDF shape and reduces variance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..geometry.vec3 import Vec3
from ..geometry.ray import Ray
from ..geometry.sphere import HitRecord


@dataclass
class ScatterResult:
    """Result of a material scatter event.

    Attributes:
        scattered: The outgoing (scattered) ray.
        attenuation: Color multiplier (how much light the surface absorbs).
        pdf: Probability density of the sampled direction.
    """

    scattered: Ray
    attenuation: Vec3
    pdf: float = 1.0


def _build_onb(normal: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    """Build an orthonormal basis from a surface normal.

    Returns (u, v, w) where w = normal.
    """
    w = normal.unit()
    a = Vec3(1, 0, 0) if abs(w.x) < 0.9 else Vec3(0, 1, 0)
    v = w.cross(a).unit()
    u = w.cross(v)
    return u, v, w


@dataclass
class Lambertian:
    """Lambertian (perfectly diffuse) material.

    Attributes:
        albedo: Surface color / reflectance (each component in [0, 1]).
    """

    albedo: Vec3

    def scatter(self, ray_in: Ray, rec: HitRecord) -> ScatterResult | None:
        """Scatter an incoming ray diffusely.

        Uses cosine-weighted hemisphere sampling aligned with the
        surface normal for importance sampling.

        Args:
            ray_in: The incoming ray.
            rec: The hit record at the intersection point.

        Returns:
            ScatterResult with the scattered ray and attenuation.
        """
        # Build ONB aligned with surface normal
        u, v, w = _build_onb(rec.normal)

        # Cosine-weighted sample in local frame
        local = Vec3.random_cosine_direction()
        direction = u * local.x + v * local.y + w * local.z

        if direction.near_zero():
            direction = rec.normal

        scattered = Ray(rec.point, direction.unit())
        cos_theta = max(rec.normal.dot(scattered.direction), 0.0)
        pdf = cos_theta / math.pi

        return ScatterResult(
            scattered=scattered,
            attenuation=self.albedo,
            pdf=max(pdf, 1e-8),
        )


if __name__ == "__main__":
    mat = Lambertian(Vec3(0.8, 0.3, 0.3))
    ray = Ray(Vec3(0, 0, 0), Vec3(0, 0, -1))
    rec = HitRecord(
        point=Vec3(0, 0, -2),
        normal=Vec3(0, 0, 1),
        t=2.0,
        front_face=True,
    )
    result = mat.scatter(ray, rec)
    if result:
        print(f"Scattered ray: origin={result.scattered.origin}, dir={result.scattered.direction}")
        print(f"Attenuation: {result.attenuation}")
        print(f"PDF: {result.pdf:.4f}")
