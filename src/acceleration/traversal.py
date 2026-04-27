"""Iterative BVH ray traversal.

Uses an explicit stack instead of recursion to avoid stack overflow on
deep trees. Tests the nearer child first (front-to-back ordering) and
applies early termination when the current best hit is closer than the
far child's bounding box.
"""

from __future__ import annotations

from ..geometry.ray import Ray
from ..geometry.sphere import HitRecord
from .bvh import BVHNode


def traverse_bvh(root: BVHNode, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
    """Find the nearest intersection of *ray* with the BVH.

    Uses an explicit stack for iterative traversal with front-to-back
    ordering and early termination.

    Args:
        root: Root node of the BVH.
        ray: The ray to trace.
        t_min: Minimum valid parameter.
        t_max: Maximum valid parameter.

    Returns:
        The nearest HitRecord, or None if no intersection.
    """
    closest: HitRecord | None = None
    closest_t = t_max

    stack: list[BVHNode] = [root]

    while stack:
        node = stack.pop()

        if not node.box.hit(ray, t_min, closest_t):
            continue

        if node.is_leaf():
            for prim in node.primitives:
                rec = prim.hit(ray, t_min, closest_t)
                if rec is not None:
                    closest = rec
                    closest_t = rec.t
            continue

        # Push children — test nearer child last so it's popped first
        left = node.left
        right = node.right
        if left is not None and right is not None:
            # Determine which child is nearer along the ray direction
            axis = node.box.longest_axis()
            ray_dir = (ray.direction.x, ray.direction.y, ray.direction.z)[axis]
            if ray_dir >= 0:
                # Left is nearer — push right first, left second (LIFO)
                stack.append(right)
                stack.append(left)
            else:
                stack.append(left)
                stack.append(right)
        elif left is not None:
            stack.append(left)
        elif right is not None:
            stack.append(right)

    return closest


def traverse_any(root: BVHNode, ray: Ray, t_min: float, t_max: float) -> bool:
    """Test whether *ray* hits anything in the BVH (shadow ray test).

    Terminates as soon as any intersection is found — faster than
    finding the nearest hit.

    Args:
        root: Root node of the BVH.
        ray: The shadow ray.
        t_min: Minimum valid parameter.
        t_max: Maximum valid parameter.

    Returns:
        True if any intersection exists.
    """
    stack: list[BVHNode] = [root]

    while stack:
        node = stack.pop()

        if not node.box.hit(ray, t_min, t_max):
            continue

        if node.is_leaf():
            for prim in node.primitives:
                if prim.hit(ray, t_min, t_max) is not None:
                    return True
            continue

        if node.left is not None:
            stack.append(node.left)
        if node.right is not None:
            stack.append(node.right)

    return False


if __name__ == "__main__":
    import numpy as np
    from ..geometry.vec3 import Vec3
    from ..geometry.sphere import Sphere
    from .bvh import build_bvh, Hittable

    np.random.seed(42)
    spheres: list[Hittable] = []
    for _ in range(100):
        c = Vec3(
            float(np.random.uniform(-10, 10)),
            float(np.random.uniform(0, 5)),
            float(np.random.uniform(-20, -5)),
        )
        spheres.append(Sphere(c, 0.5))

    root = build_bvh(spheres)

    # Test a few rays
    ray = Ray(Vec3(0, 2, 0), Vec3(0, 0, -1))
    hit = traverse_bvh(root, ray, 0.001, 1e30)
    if hit:
        print(f"Nearest hit at t={hit.t:.4f}, point={hit.point}")
    else:
        print("No hit")

    has_any = traverse_any(root, ray, 0.001, 1e30)
    print(f"Shadow test: {'blocked' if has_any else 'clear'}")

    # Brute-force comparison
    brute_hit = None
    for s in spheres:
        rec = s.hit(ray, 0.001, 1e30)
        if rec and (brute_hit is None or rec.t < brute_hit.t):
            brute_hit = rec
    if brute_hit:
        print(f"Brute-force hit at t={brute_hit.t:.4f} (should match BVH)")
