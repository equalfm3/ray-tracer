"""Pinhole camera with defocus blur (depth of field).

Generates primary rays from the camera through each pixel. Supports
configurable field of view, aspect ratio, and thin-lens defocus blur
for depth-of-field effects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..geometry.vec3 import Vec3
from ..geometry.ray import Ray


@dataclass
class Camera:
    """A virtual camera for ray generation.

    Attributes:
        lookfrom: Camera position.
        lookat: Point the camera is aimed at.
        vup: World up direction.
        vfov: Vertical field of view in degrees.
        aspect_ratio: Width / height ratio.
        aperture: Lens diameter (0 = pinhole, no blur).
        focus_dist: Distance to the focus plane.
    """

    lookfrom: Vec3
    lookat: Vec3
    vup: Vec3 = None  # type: ignore[assignment]
    vfov: float = 60.0
    aspect_ratio: float = 16.0 / 9.0
    aperture: float = 0.0
    focus_dist: float = 1.0

    def __post_init__(self) -> None:
        """Compute the camera coordinate frame and viewport."""
        if self.vup is None:
            self.vup = Vec3(0, 1, 0)

        theta = math.radians(self.vfov)
        h = math.tan(theta / 2.0)
        viewport_height = 2.0 * h
        viewport_width = self.aspect_ratio * viewport_height

        self._w = (self.lookfrom - self.lookat).unit()
        self._u = self.vup.cross(self._w).unit()
        self._v = self._w.cross(self._u)

        self._horizontal = self.focus_dist * viewport_width * self._u
        self._vertical = self.focus_dist * viewport_height * self._v
        self._lower_left = (
            self.lookfrom
            - self._horizontal / 2.0
            - self._vertical / 2.0
            - self.focus_dist * self._w
        )
        self._lens_radius = self.aperture / 2.0

    def get_ray(self, s: float, t: float) -> Ray:
        """Generate a ray through viewport coordinates (s, t).

        Args:
            s: Horizontal coordinate in [0, 1] (left to right).
            t: Vertical coordinate in [0, 1] (bottom to top).

        Returns:
            A Ray from the camera through the specified pixel.
        """
        if self._lens_radius > 0:
            rd = self._lens_radius * Vec3.random_in_unit_disk()
            offset = self._u * rd.x + self._v * rd.y
        else:
            offset = Vec3(0, 0, 0)

        origin = self.lookfrom + offset
        direction = (
            self._lower_left
            + s * self._horizontal
            + t * self._vertical
            - origin
        )
        return Ray(origin, direction)


if __name__ == "__main__":
    cam = Camera(
        lookfrom=Vec3(0, 1, 3),
        lookat=Vec3(0, 0, 0),
        vfov=60.0,
        aspect_ratio=16.0 / 9.0,
        aperture=0.1,
        focus_dist=3.0,
    )
    # Generate rays at corners and center
    for name, s, t in [
        ("center", 0.5, 0.5),
        ("top-left", 0.0, 1.0),
        ("bottom-right", 1.0, 0.0),
    ]:
        ray = cam.get_ray(s, t)
        print(f"{name}: origin={ray.origin}, dir={ray.direction.unit()}")
