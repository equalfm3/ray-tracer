"""Monte Carlo path tracing integrator.

Implements the core rendering loop: for each pixel, cast multiple rays,
trace them through the scene with recursive bounces, and accumulate
the radiance contributions. Uses Russian roulette for unbiased path
termination and importance sampling for variance reduction.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ..geometry.vec3 import Vec3
from ..geometry.ray import Ray
from ..geometry.sphere import Sphere, HitRecord
from ..geometry.triangle import Triangle
from ..acceleration.bvh import build_bvh, Hittable
from ..acceleration.traversal import traverse_bvh
from ..materials.lambertian import Lambertian
from ..materials.metal import Metal
from ..materials.dielectric import Dielectric
from ..materials.emissive import Emissive
from ..materials import Material
from .camera import Camera
from .sampler import StratifiedSampler
from .image import ImageBuffer


@dataclass
class Scene:
    """A complete scene description.

    Attributes:
        primitives: List of hittable objects.
        materials: List of materials (indexed by material_id).
        camera: The camera for rendering.
        background: Background color for rays that miss all geometry.
    """

    primitives: list[Hittable] = field(default_factory=list)
    materials: list[Material] = field(default_factory=list)
    camera: Camera | None = None
    background: Vec3 = field(default_factory=lambda: Vec3(0.5, 0.7, 1.0))


def _sky_color(ray: Ray) -> Vec3:
    """Gradient sky background (blue to white)."""
    unit_dir = ray.direction.unit()
    t = 0.5 * (unit_dir.y + 1.0)
    white = Vec3(1.0, 1.0, 1.0)
    blue = Vec3(0.5, 0.7, 1.0)
    return (1.0 - t) * white + t * blue


def trace_ray(
    ray: Ray,
    bvh_root: "BVHNode",  # noqa: F821
    materials: list[Material],
    background: Vec3,
    depth: int,
    max_depth: int = 50,
) -> Vec3:
    """Trace a single ray through the scene recursively.

    Uses Russian roulette for unbiased path termination after a
    minimum number of bounces.

    Args:
        ray: The ray to trace.
        bvh_root: Root of the BVH acceleration structure.
        materials: Scene materials list.
        background: Background color for misses.
        depth: Current recursion depth.
        max_depth: Hard limit on bounces.

    Returns:
        Accumulated radiance (color) for this ray path.
    """
    if depth >= max_depth:
        return Vec3(0, 0, 0)

    rec = traverse_bvh(bvh_root, ray, 0.001, 1e30)

    if rec is None:
        return background

    mat = materials[rec.material_id]

    # Emission
    emission = Vec3(0, 0, 0)
    if isinstance(mat, Emissive):
        emission = mat.emit(rec)

    # Scatter
    scatter_result = mat.scatter(ray, rec)
    if scatter_result is None:
        return emission

    # Russian roulette after 3 bounces
    if depth > 3:
        albedo = scatter_result.attenuation
        survival = max(albedo.x, albedo.y, albedo.z)
        survival = min(survival, 0.95)
        if float(np.random.random()) > survival:
            return emission
        attenuation = scatter_result.attenuation / survival
    else:
        attenuation = scatter_result.attenuation

    incoming = trace_ray(
        scatter_result.scattered, bvh_root, materials, background, depth + 1, max_depth
    )

    return emission + attenuation * incoming


def render(
    scene: Scene,
    width: int = 400,
    height: int = 300,
    samples_per_pixel: int = 16,
    max_depth: int = 50,
) -> ImageBuffer:
    """Render a scene using Monte Carlo path tracing.

    Args:
        scene: The scene to render.
        width: Image width in pixels.
        height: Image height in pixels.
        samples_per_pixel: Number of rays per pixel.
        max_depth: Maximum bounce depth.

    Returns:
        An ImageBuffer with the rendered image.
    """
    if scene.camera is None:
        raise ValueError("Scene has no camera")

    bvh_root = build_bvh(scene.primitives)
    sampler = StratifiedSampler(samples_per_pixel)
    n_samples = sampler.actual_samples
    buf = ImageBuffer(width, height)

    for y in tqdm(range(height), desc="Rendering", file=sys.stderr):
        for x in range(width):
            color = Vec3(0, 0, 0)
            pixel_samples = sampler.generate_pixel_samples()
            for du, dv in pixel_samples:
                u = (x + du) / (width - 1)
                v = 1.0 - (y + dv) / (height - 1)  # Flip Y
                ray = scene.camera.get_ray(u, v)
                color = color + trace_ray(
                    ray, bvh_root, scene.materials, scene.background, 0, max_depth
                )
            scale = 1.0 / n_samples
            buf.set_pixel(x, y, color.x * scale, color.y * scale, color.z * scale)

    return buf


def build_demo_scene() -> Scene:
    """Build a demo scene with spheres showcasing all material types."""
    materials: list[Material] = [
        Lambertian(Vec3(0.5, 0.5, 0.5)),   # 0: ground
        Lambertian(Vec3(0.8, 0.3, 0.3)),   # 1: red diffuse
        Metal(Vec3(0.8, 0.8, 0.8), 0.0),   # 2: mirror
        Metal(Vec3(0.8, 0.6, 0.2), 0.3),   # 3: gold
        Dielectric(1.5),                     # 4: glass
        Emissive(Vec3(1, 1, 1), 3.0),       # 5: light
    ]

    primitives: list[Hittable] = [
        # Ground
        Sphere(Vec3(0, -100.5, -1), 100.0, material_id=0),
        # Center: red diffuse
        Sphere(Vec3(0, 0, -1), 0.5, material_id=1),
        # Left: glass
        Sphere(Vec3(-1.1, 0, -1), 0.5, material_id=4),
        # Inner glass (hollow)
        Sphere(Vec3(-1.1, 0, -1), -0.45, material_id=4),
        # Right: gold metal
        Sphere(Vec3(1.1, 0, -1), 0.5, material_id=3),
        # Back: mirror
        Sphere(Vec3(0, 0, -2.5), 0.5, material_id=2),
        # Light
        Sphere(Vec3(0, 2, -1), 0.5, material_id=5),
    ]

    camera = Camera(
        lookfrom=Vec3(0, 0.5, 2),
        lookat=Vec3(0, 0, -1),
        vfov=60.0,
        aspect_ratio=16.0 / 9.0,
        aperture=0.05,
        focus_dist=3.0,
    )

    return Scene(
        primitives=primitives,
        materials=materials,
        camera=camera,
        background=Vec3(0.5, 0.7, 1.0),
    )


def load_scene_json(path: str | Path) -> Scene:
    """Load a scene from a JSON file.

    Args:
        path: Path to the scene JSON file.

    Returns:
        A Scene object ready for rendering.
    """
    with open(path) as f:
        data = json.load(f)

    materials: list[Material] = []
    for m in data.get("materials", []):
        kind = m["type"]
        if kind == "lambertian":
            materials.append(Lambertian(Vec3(*m["albedo"])))
        elif kind == "metal":
            materials.append(Metal(Vec3(*m["albedo"]), m.get("fuzz", 0.0)))
        elif kind == "dielectric":
            materials.append(Dielectric(m.get("ior", 1.5)))
        elif kind == "emissive":
            materials.append(Emissive(Vec3(*m["color"]), m.get("intensity", 1.0)))

    primitives: list[Hittable] = []
    for obj in data.get("objects", []):
        kind = obj["type"]
        mid = obj.get("material_id", 0)
        if kind == "sphere":
            primitives.append(Sphere(Vec3(*obj["center"]), obj["radius"], mid))
        elif kind == "triangle":
            primitives.append(
                Triangle(Vec3(*obj["v0"]), Vec3(*obj["v1"]), Vec3(*obj["v2"]), mid)
            )

    cam_data = data.get("camera", {})
    camera = Camera(
        lookfrom=Vec3(*cam_data.get("lookfrom", [0, 1, 3])),
        lookat=Vec3(*cam_data.get("lookat", [0, 0, 0])),
        vfov=cam_data.get("vfov", 60.0),
        aspect_ratio=cam_data.get("aspect_ratio", 16.0 / 9.0),
        aperture=cam_data.get("aperture", 0.0),
        focus_dist=cam_data.get("focus_dist", 1.0),
    )

    bg = data.get("background", [0.5, 0.7, 1.0])
    return Scene(primitives=primitives, materials=materials, camera=camera, background=Vec3(*bg))


def main() -> None:
    """CLI entry point for the path tracer."""
    parser = argparse.ArgumentParser(description="Monte Carlo Path Tracer")
    parser.add_argument("--scene", type=str, default=None, help="Scene JSON file")
    parser.add_argument("--width", type=int, default=400, help="Image width")
    parser.add_argument("--height", type=int, default=300, help="Image height")
    parser.add_argument("--samples", type=int, default=16, help="Samples per pixel")
    parser.add_argument("--max-depth", type=int, default=50, help="Max bounce depth")
    parser.add_argument("--output", type=str, default="/tmp/render.ppm", help="Output file")
    args = parser.parse_args()

    if args.scene:
        scene = load_scene_json(args.scene)
    else:
        scene = build_demo_scene()

    buf = render(scene, args.width, args.height, args.samples, args.max_depth)

    output = Path(args.output)
    if output.suffix == ".png":
        buf.write_png(output, use_reinhard=True)
    else:
        buf.write_ppm(output, use_reinhard=True)
    print(f"Rendered {args.width}x{args.height} @ {args.samples}spp -> {output}")


if __name__ == "__main__":
    main()
