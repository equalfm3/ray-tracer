"""Geometric primitives and intersection tests.

Provides Vec3, Ray, Sphere, Triangle, AABB, and Mesh classes for
building scenes and computing ray-surface intersections.
"""

from .vec3 import Vec3, reflect, refract
from .ray import Ray
from .aabb import AABB
from .sphere import Sphere, HitRecord
from .triangle import Triangle
from .mesh import Mesh

__all__ = [
    "Vec3", "reflect", "refract",
    "Ray", "AABB",
    "Sphere", "HitRecord", "Triangle", "Mesh",
]
