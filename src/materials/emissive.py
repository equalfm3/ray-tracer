"""Light-emitting material.

Emissive materials act as area lights in the scene. They do not scatter
incoming rays — instead they contribute radiance directly. The emission
color and intensity control the light output.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..geometry.vec3 import Vec3
from ..geometry.ray import Ray
from ..geometry.sphere import HitRecord
from .lambertian import ScatterResult


@dataclass
class Emissive:
    """Light-emitting material.

    Attributes:
        color: Emission color.
        intensity: Brightness multiplier.
    """

    color: Vec3
    intensity: float = 1.0

    def scatter(self, ray_in: Ray, rec: HitRecord) -> ScatterResult | None:
        """Emissive materials do not scatter — they only emit.

        Args:
            ray_in: The incoming ray (unused).
            rec: The hit record (unused).

        Returns:
            None — emissive surfaces absorb the ray and contribute
            their emission via the emit() method instead.
        """
        return None

    def emit(self, rec: HitRecord) -> Vec3:
        """Return the emitted radiance at the hit point.

        Only emits from the front face to prevent light leaking
        through the back of area lights.

        Args:
            rec: The hit record at the intersection point.

        Returns:
            Emission color scaled by intensity, or black if back-face.
        """
        if rec.front_face:
            return self.color * self.intensity
        return Vec3(0, 0, 0)


if __name__ == "__main__":
    light = Emissive(Vec3(1, 1, 1), intensity=5.0)
    rec_front = HitRecord(
        point=Vec3(0, 2, 0),
        normal=Vec3(0, -1, 0),
        t=1.0,
        front_face=True,
    )
    rec_back = HitRecord(
        point=Vec3(0, 2, 0),
        normal=Vec3(0, 1, 0),
        t=1.0,
        front_face=False,
    )
    print(f"Front emission: {light.emit(rec_front)}")
    print(f"Back emission: {light.emit(rec_back)}")
    print(f"Scatter result: {light.scatter(Ray(), rec_front)}")
