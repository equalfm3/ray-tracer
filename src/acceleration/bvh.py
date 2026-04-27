"""Bounding Volume Hierarchy construction with Surface Area Heuristic.

Builds a binary tree of AABBs over scene primitives. The SAH evaluates
candidate split planes along each axis and picks the one minimizing
expected traversal cost: C = C_trav + (A_L/A) * N_L * C_isect + (A_R/A) * N_R * C_isect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ..geometry.vec3 import Vec3
from ..geometry.ray import Ray
from ..geometry.aabb import AABB
from ..geometry.sphere import HitRecord


@runtime_checkable
class Hittable(Protocol):
    """Protocol for objects that can be intersected by a ray."""

    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None: ...
    def bounding_box(self) -> AABB: ...


@dataclass
class BVHNode:
    """A node in the bounding volume hierarchy.

    Attributes:
        box: Axis-aligned bounding box enclosing all children.
        left: Left child (BVHNode or None for leaves).
        right: Right child (BVHNode or None for leaves).
        primitives: Leaf primitives (empty for internal nodes).
    """

    box: AABB = field(default_factory=AABB)
    left: BVHNode | None = None
    right: BVHNode | None = None
    primitives: list[Hittable] = field(default_factory=list)

    def is_leaf(self) -> bool:
        """True if this node stores primitives directly."""
        return len(self.primitives) > 0


# SAH cost constants
C_TRAVERSAL = 1.0
C_INTERSECT = 1.0
MAX_LEAF_SIZE = 4
NUM_SAH_BINS = 12


def _centroid_component(prim: Hittable, axis: int) -> float:
    """Extract the centroid coordinate along *axis* from a primitive's AABB."""
    c = prim.bounding_box().centroid()
    return (c.x, c.y, c.z)[axis]


def _build_sah(
    primitives: list[Hittable],
    depth: int = 0,
    max_depth: int = 64,
) -> BVHNode:
    """Recursively build a BVH using the surface area heuristic.

    Args:
        primitives: List of hittable objects to partition.
        depth: Current tree depth.
        max_depth: Maximum allowed depth.

    Returns:
        Root BVHNode of the constructed subtree.
    """
    n = len(primitives)

    # Compute enclosing box
    box = primitives[0].bounding_box()
    for p in primitives[1:]:
        box = AABB.surrounding_box(box, p.bounding_box())

    # Leaf condition
    if n <= MAX_LEAF_SIZE or depth >= max_depth:
        return BVHNode(box=box, primitives=list(primitives))

    # Try each axis, pick the split with lowest SAH cost
    best_cost = float("inf")
    best_axis = 0
    best_split = n // 2
    parent_area = box.surface_area()

    if parent_area < 1e-12:
        return BVHNode(box=box, primitives=list(primitives))

    leaf_cost = n * C_INTERSECT

    for axis in range(3):
        sorted_prims = sorted(primitives, key=lambda p: _centroid_component(p, axis))

        # Sweep from left to build cumulative boxes
        left_boxes: list[AABB] = []
        running = sorted_prims[0].bounding_box()
        left_boxes.append(running)
        for i in range(1, n):
            running = AABB.surrounding_box(running, sorted_prims[i].bounding_box())
            left_boxes.append(running)

        # Sweep from right
        right_box = sorted_prims[n - 1].bounding_box()
        for i in range(n - 2, 0, -1):
            right_box = AABB.surrounding_box(right_box, sorted_prims[i].bounding_box())
            left_area = left_boxes[i - 1].surface_area()
            right_area = right_box.surface_area()
            n_left = i
            n_right = n - i
            cost = (
                C_TRAVERSAL
                + (left_area / parent_area) * n_left * C_INTERSECT
                + (right_area / parent_area) * n_right * C_INTERSECT
            )
            if cost < best_cost:
                best_cost = cost
                best_axis = axis
                best_split = i

    # If splitting is worse than a leaf, make a leaf
    if best_cost >= leaf_cost:
        return BVHNode(box=box, primitives=list(primitives))

    sorted_prims = sorted(primitives, key=lambda p: _centroid_component(p, best_axis))
    left_prims = sorted_prims[:best_split]
    right_prims = sorted_prims[best_split:]

    left_child = _build_sah(left_prims, depth + 1, max_depth)
    right_child = _build_sah(right_prims, depth + 1, max_depth)

    return BVHNode(box=box, left=left_child, right=right_child)


def build_bvh(primitives: list[Hittable]) -> BVHNode:
    """Build a BVH over a list of hittable primitives using SAH.

    Args:
        primitives: Scene primitives (spheres, triangles, etc.).

    Returns:
        Root node of the BVH.

    Raises:
        ValueError: If the primitive list is empty.
    """
    if not primitives:
        raise ValueError("Cannot build BVH from empty primitive list")
    return _build_sah(list(primitives))


def bvh_stats(node: BVHNode, depth: int = 0) -> dict[str, int]:
    """Collect statistics about a BVH tree.

    Args:
        node: Root of the BVH subtree.
        depth: Current depth (used internally).

    Returns:
        Dictionary with node_count, leaf_count, max_depth, total_primitives.
    """
    stats = {"node_count": 1, "leaf_count": 0, "max_depth": depth, "total_primitives": 0}
    if node.is_leaf():
        stats["leaf_count"] = 1
        stats["total_primitives"] = len(node.primitives)
        return stats
    for child in (node.left, node.right):
        if child is not None:
            child_stats = bvh_stats(child, depth + 1)
            stats["node_count"] += child_stats["node_count"]
            stats["leaf_count"] += child_stats["leaf_count"]
            stats["max_depth"] = max(stats["max_depth"], child_stats["max_depth"])
            stats["total_primitives"] += child_stats["total_primitives"]
    return stats


if __name__ == "__main__":
    import json
    from ..geometry.sphere import Sphere

    # Build a BVH over random spheres
    import numpy as np

    np.random.seed(42)
    spheres: list[Hittable] = []
    for i in range(50):
        c = Vec3(
            float(np.random.uniform(-10, 10)),
            float(np.random.uniform(-10, 10)),
            float(np.random.uniform(-10, 10)),
        )
        spheres.append(Sphere(c, 0.5, material_id=0))

    root = build_bvh(spheres)
    stats = bvh_stats(root)
    print("BVH Statistics:")
    print(json.dumps(stats, indent=2))
