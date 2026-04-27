"""Triangle mesh loader (OBJ format).

Parses Wavefront OBJ files into a list of Triangle primitives.
Supports vertices (v), faces (f), and optional normals (vn).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .vec3 import Vec3
from .triangle import Triangle
from .aabb import AABB


@dataclass
class Mesh:
    """A triangle mesh loaded from an OBJ file or built programmatically.

    Attributes:
        triangles: List of Triangle primitives.
        material_id: Default material for all triangles.
    """

    triangles: list[Triangle] = field(default_factory=list)
    material_id: int = 0

    @classmethod
    def from_obj(cls, path: str | Path, material_id: int = 0) -> Mesh:
        """Load a mesh from a Wavefront OBJ file.

        Args:
            path: Path to the .obj file.
            material_id: Material index to assign to all triangles.

        Returns:
            A Mesh containing the parsed triangles.
        """
        vertices: list[Vec3] = []
        triangles: list[Triangle] = []

        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                if parts[0] == "v" and len(parts) >= 4:
                    vertices.append(
                        Vec3(float(parts[1]), float(parts[2]), float(parts[3]))
                    )
                elif parts[0] == "f" and len(parts) >= 4:
                    # Parse face indices (1-based, may include /vt/vn)
                    indices = []
                    for token in parts[1:]:
                        idx = int(token.split("/")[0]) - 1
                        indices.append(idx)
                    # Fan triangulation for polygons with > 3 vertices
                    for i in range(1, len(indices) - 1):
                        triangles.append(
                            Triangle(
                                vertices[indices[0]],
                                vertices[indices[i]],
                                vertices[indices[i + 1]],
                                material_id=material_id,
                            )
                        )

        return cls(triangles=triangles, material_id=material_id)

    @classmethod
    def cube(cls, center: Vec3, size: float, material_id: int = 0) -> Mesh:
        """Generate a cube mesh centered at *center* with given *size*.

        Args:
            center: Center of the cube.
            size: Side length.
            material_id: Material index.

        Returns:
            A Mesh with 12 triangles forming a cube.
        """
        h = size / 2.0
        c = center
        # 8 corners
        corners = [
            Vec3(c.x - h, c.y - h, c.z - h),  # 0: left-bottom-back
            Vec3(c.x + h, c.y - h, c.z - h),  # 1: right-bottom-back
            Vec3(c.x + h, c.y + h, c.z - h),  # 2: right-top-back
            Vec3(c.x - h, c.y + h, c.z - h),  # 3: left-top-back
            Vec3(c.x - h, c.y - h, c.z + h),  # 4: left-bottom-front
            Vec3(c.x + h, c.y - h, c.z + h),  # 5: right-bottom-front
            Vec3(c.x + h, c.y + h, c.z + h),  # 6: right-top-front
            Vec3(c.x - h, c.y + h, c.z + h),  # 7: left-top-front
        ]
        # 6 faces, 2 triangles each
        faces = [
            (0, 1, 2, 3),  # back
            (4, 5, 6, 7),  # front
            (0, 4, 7, 3),  # left
            (1, 5, 6, 2),  # right
            (3, 2, 6, 7),  # top
            (0, 1, 5, 4),  # bottom
        ]
        tris = []
        for a, b, c_idx, d in faces:
            tris.append(Triangle(corners[a], corners[b], corners[c_idx], material_id))
            tris.append(Triangle(corners[a], corners[c_idx], corners[d], material_id))
        return cls(triangles=tris, material_id=material_id)

    def bounding_box(self) -> AABB:
        """Compute the AABB enclosing all triangles."""
        if not self.triangles:
            return AABB()
        box = self.triangles[0].bounding_box()
        for tri in self.triangles[1:]:
            box = AABB.surrounding_box(box, tri.bounding_box())
        return box


if __name__ == "__main__":
    # Demo: generate a cube mesh
    cube = Mesh.cube(Vec3(0, 0, 0), 2.0)
    print(f"Cube mesh: {len(cube.triangles)} triangles")
    bb = cube.bounding_box()
    print(f"Bounding box: {bb.minimum} -> {bb.maximum}")

    # Test a ray against the cube
    from .ray import Ray

    r = Ray(Vec3(0, 0, 5), Vec3(0, 0, -1))
    hits = [tri.hit(r, 0.001, 1e30) for tri in cube.triangles]
    hits = [h for h in hits if h is not None]
    if hits:
        nearest = min(hits, key=lambda h: h.t)
        print(f"Ray hit cube at t={nearest.t:.4f}, point={nearest.point}")
    else:
        print("Ray missed cube")
