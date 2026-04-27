"""Dielectric (glass) material.

Implements both reflection and refraction using Snell's law.
Uses Schlick's approximation for Fresnel reflectance to decide
whether a ray reflects or refracts at each intersection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geometry.vec3 import Vec3, reflect, refract
from ..geometry.ray import Ray
from ..geometry.sphere import HitRecord
from .lambertian import ScatterResult


def _schlick_reflectance(cosine: float, ref_idx: float) -> float:
    """Schlick's approximation for Fresnel reflectance.

    Args:
        cosine: Cosine of the angle between the ray and the normal.
        ref_idx: Ratio of refractive indices (n1/n2).

    Returns:
        Approximate reflectance in [0, 1].
    """
    r0 = ((1.0 - ref_idx) / (1.0 + ref_idx)) ** 2
    return r0 + (1.0 - r0) * (1.0 - cosine) ** 5


@dataclass
class Dielectric:
    """Dielectric (glass/water) material.

    Attributes:
        ior: Index of refraction (glass ~ 1.5, water ~ 1.33).
    """

    ior: float = 1.5

    def scatter(self, ray_in: Ray, rec: HitRecord) -> ScatterResult | None:
        """Reflect or refract based on Fresnel equations.

        At each hit, the ray randomly reflects or refracts based on
        Schlick's approximation. This naturally produces the bright
        rim of glass objects at grazing angles.

        Args:
            ray_in: The incoming ray.
            rec: The hit record at the intersection point.

        Returns:
            ScatterResult with the reflected or refracted ray.
        """
        attenuation = Vec3(1.0, 1.0, 1.0)  # Glass doesn't absorb
        refraction_ratio = (1.0 / self.ior) if rec.front_face else self.ior

        unit_direction = ray_in.direction.unit()
        cos_theta = min((-unit_direction).dot(rec.normal), 1.0)
        sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)

        # Total internal reflection check
        cannot_refract = refraction_ratio * sin_theta > 1.0
        reflectance = _schlick_reflectance(cos_theta, refraction_ratio)

        if cannot_refract or reflectance > float(np.random.random()):
            direction = reflect(unit_direction, rec.normal)
        else:
            direction = refract(unit_direction, rec.normal, refraction_ratio)

        return ScatterResult(
            scattered=Ray(rec.point, direction),
            attenuation=attenuation,
            pdf=1.0,
        )


if __name__ == "__main__":
    glass = Dielectric(ior=1.5)
    ray = Ray(Vec3(0, 0, 0), Vec3(0, 0, -1))
    rec = HitRecord(
        point=Vec3(0, 0, -2),
        normal=Vec3(0, 0, 1),
        t=2.0,
        front_face=True,
    )

    # Test multiple scatters to see both reflection and refraction
    reflect_count = 0
    n_tests = 1000
    for _ in range(n_tests):
        result = glass.scatter(ray, rec)
        if result and result.scattered.direction.z > 0:
            reflect_count += 1

    print(f"Glass (IOR={glass.ior})")
    print(f"Reflected: {reflect_count}/{n_tests} ({100*reflect_count/n_tests:.1f}%)")
    print(f"Refracted: {n_tests - reflect_count}/{n_tests}")
