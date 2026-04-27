"""Metal (specular) material.

Reflects rays about the surface normal with optional fuzziness to
simulate brushed or rough metals. Fuzz = 0 gives a perfect mirror,
fuzz approaching 1 gives a rough, blurry reflection.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..geometry.vec3 import Vec3, reflect
from ..geometry.ray import Ray
from ..geometry.sphere import HitRecord
from .lambertian import ScatterResult


@dataclass
class Metal:
    """Metallic (specular) material.

    Attributes:
        albedo: Surface color / reflectance.
        fuzz: Roughness parameter in [0, 1]. 0 = perfect mirror.
    """

    albedo: Vec3
    fuzz: float = 0.0

    def __post_init__(self) -> None:
        """Clamp fuzz to [0, 1]."""
        self.fuzz = max(0.0, min(1.0, self.fuzz))

    def scatter(self, ray_in: Ray, rec: HitRecord) -> ScatterResult | None:
        """Reflect the incoming ray about the surface normal.

        Adds a random perturbation scaled by *fuzz* to simulate
        rough metal surfaces.

        Args:
            ray_in: The incoming ray.
            rec: The hit record at the intersection point.

        Returns:
            ScatterResult if the reflected ray points away from the
            surface, None if it scatters below the surface.
        """
        reflected = reflect(ray_in.direction.unit(), rec.normal)
        fuzz_vec = self.fuzz * Vec3.random_in_unit_sphere()
        direction = reflected + fuzz_vec

        if direction.dot(rec.normal) <= 0:
            return None  # Absorbed — reflected into the surface

        return ScatterResult(
            scattered=Ray(rec.point, direction.unit()),
            attenuation=self.albedo,
            pdf=1.0,
        )


if __name__ == "__main__":
    mat = Metal(Vec3(0.8, 0.8, 0.8), fuzz=0.1)
    ray = Ray(Vec3(0, 0, 0), Vec3(1, -1, 0).unit())
    rec = HitRecord(
        point=Vec3(1, 0, 0),
        normal=Vec3(0, 1, 0),
        t=1.414,
        front_face=True,
    )
    result = mat.scatter(ray, rec)
    if result:
        print(f"Reflected ray: dir={result.scattered.direction}")
        print(f"Attenuation: {result.attenuation}")
    else:
        print("Absorbed (reflected below surface)")
