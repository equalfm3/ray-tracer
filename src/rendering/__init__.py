"""Camera, path tracing integrator, and image output.

Provides the rendering pipeline: Camera generates rays, the path tracer
bounces them through the scene, and ImageBuffer stores and outputs the result.
"""

from .camera import Camera
from .sampler import StratifiedSampler
from .image import ImageBuffer
from .path_tracer import Scene, render, trace_ray, build_demo_scene, load_scene_json

__all__ = [
    "Camera", "StratifiedSampler", "ImageBuffer",
    "Scene", "render", "trace_ray", "build_demo_scene", "load_scene_json",
]
