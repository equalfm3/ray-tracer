"""Material models: Lambertian, metal, dielectric, and emissive.

Each material implements a scatter() method that determines how light
interacts with the surface. Emissive materials also implement emit().
"""

from __future__ import annotations

from typing import Union

from .lambertian import Lambertian, ScatterResult
from .metal import Metal
from .dielectric import Dielectric
from .emissive import Emissive

Material = Union[Lambertian, Metal, Dielectric, Emissive]

__all__ = [
    "Lambertian", "Metal", "Dielectric", "Emissive",
    "ScatterResult", "Material",
]
