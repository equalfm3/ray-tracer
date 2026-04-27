# Ray Tracer

A physically-based ray tracer implementing ray-sphere and ray-triangle intersection, bounding volume hierarchy (BVH) acceleration, material models (Lambertian, metal, dielectric), and global illumination via Monte Carlo path tracing. Renders photorealistic images from scene descriptions.

## Theory & Background

### How Ray Tracing Works

Ray tracing simulates light transport by working backwards from the camera. Instead of tracing photons from light sources (most of which never reach the camera), it casts rays from the camera through each pixel and follows them as they bounce around the scene. At each surface hit, the material determines what happens: diffuse surfaces scatter light in all directions, metals reflect it, and glass both reflects and refracts. After enough bounces, the accumulated light contributions produce a photorealistic image. This is the same core algorithm used by Pixar, Weta, and every major VFX studio.

A ray is parameterized as a point moving along a direction:

```math
\mathbf{r}(t) = \mathbf{o} + t\,\mathbf{d}, \quad t > 0
```

where $\mathbf{o}$ is the ray origin, $\mathbf{d}$ is the direction, and $t$ is the distance parameter. For each pixel, the renderer finds the closest surface intersection (smallest positive $t$) and evaluates the material response.

### Ray-Sphere Intersection

Spheres are the simplest geometric primitive and a good starting point for understanding intersection tests. A sphere centered at $\mathbf{c}$ with radius $R$ is defined by all points $\mathbf{p}$ satisfying:

```math
\|\mathbf{p} - \mathbf{c}\|^2 = R^2
```

Substituting the ray equation $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ and expanding gives a quadratic in $t$:

```math
(\mathbf{d} \cdot \mathbf{d})\,t^2 + 2\,\mathbf{d} \cdot (\mathbf{o} - \mathbf{c})\,t + (\mathbf{o} - \mathbf{c}) \cdot (\mathbf{o} - \mathbf{c}) - R^2 = 0
```

The discriminant $\Delta$ determines the hit count: $\Delta > 0$ means two intersections (ray passes through the sphere), $\Delta = 0$ means tangent (ray grazes the surface), $\Delta < 0$ means miss. The smallest positive $t$ gives the nearest hit point. This is fast — just a dot product, a square root, and a comparison.

### Ray-Triangle Intersection (Möller-Trumbore)

Real scenes are made of triangle meshes, not spheres. The Möller-Trumbore algorithm computes ray-triangle intersection efficiently using barycentric coordinates, without precomputing the triangle's plane equation. For a triangle with vertices $\mathbf{v}_0$, $\mathbf{v}_1$, $\mathbf{v}_2$:

```math
\begin{bmatrix} t \\ u \\ v \end{bmatrix} = \frac{1}{\mathbf{e}_1 \cdot \mathbf{h}} \begin{bmatrix} \mathbf{q} \cdot \mathbf{e}_2 \\ \mathbf{h} \cdot \mathbf{s} \\ \mathbf{q} \cdot \mathbf{d} \end{bmatrix}
```

where $\mathbf{e}_1 = \mathbf{v}_1 - \mathbf{v}_0$, $\mathbf{e}_2 = \mathbf{v}_2 - \mathbf{v}_0$, $\mathbf{h} = \mathbf{d} \times \mathbf{e}_2$, $\mathbf{s} = \mathbf{o} - \mathbf{v}_0$, and $\mathbf{q} = \mathbf{s} \times \mathbf{e}_1$. The intersection is valid when $u \geq 0$, $v \geq 0$, and $u + v \leq 1$ — these barycentric coordinates confirm the hit point lies inside the triangle. The algorithm requires only one cross product and a few dot products, making it one of the fastest known ray-triangle tests.

### Bounding Volume Hierarchy (BVH)

Testing every ray against every primitive is $O(n)$ per ray — far too slow for scenes with millions of triangles. A BVH organizes primitives into a binary tree of axis-aligned bounding boxes (AABBs). Ray traversal tests against bounding boxes first and only descends into children when the box is hit, skipping entire subtrees of geometry:

```math
T_{\text{BVH}} = O(\log n) \quad \text{average per ray, vs. } O(n) \text{ brute force}
```

The quality of the BVH depends on how primitives are partitioned. The surface area heuristic (SAH) minimizes the expected traversal cost by considering how likely a random ray is to hit each child's bounding box:

```math
C_{\text{SAH}}(S_L, S_R) = C_{\text{trav}} + \frac{A(S_L)}{A(S)} \cdot |S_L| \cdot C_{\text{isect}} + \frac{A(S_R)}{A(S)} \cdot |S_R| \cdot C_{\text{isect}}
```

where $A(S)$ is the surface area of the bounding box of set $S$, $|S_L|$ and $|S_R|$ are the primitive counts in each child, and $C_{\text{trav}}$, $C_{\text{isect}}$ are estimated costs for traversal and intersection tests. The SAH evaluates all candidate split planes along each axis and picks the one minimizing this cost. This typically yields 2-3x faster rendering than naive median-split partitioning.

### Material Models and BRDFs

Materials determine how light interacts with surfaces. The bidirectional reflectance distribution function (BRDF) describes the ratio of reflected radiance to incident irradiance — it is the mathematical description of a material's appearance:

```math
f_r(\omega_i, \omega_o) = \frac{dL_o(\omega_o)}{dE_i(\omega_i)}
```

**Lambertian (diffuse)**: Scatters light uniformly in all directions, like matte paint or chalk. The BRDF is constant:

```math
f_r = \frac{\rho}{\pi}
```

where $\rho$ is the albedo (surface color). The $\pi$ normalization ensures energy conservation — total reflected energy never exceeds incident energy. Sampling uses cosine-weighted hemisphere sampling, which matches the BRDF shape and reduces variance.

**Metal (specular)**: Reflects rays about the surface normal with optional fuzziness to simulate brushed or rough metals:

```math
\mathbf{d}_{\text{reflected}} = \mathbf{d} - 2(\mathbf{d} \cdot \mathbf{n})\,\mathbf{n} + \text{fuzz} \cdot \mathbf{r}_{\text{random}}
```

where $\text{fuzz} = 0$ gives a perfect mirror and $\text{fuzz} \to 1$ gives a rough, blurry reflection.

**Dielectric (glass)**: Both reflects and refracts according to Fresnel equations. Schlick's approximation for reflectance avoids the expensive full Fresnel computation:

```math
R(\theta) = R_0 + (1 - R_0)(1 - \cos\theta)^5, \quad R_0 = \left(\frac{n_1 - n_2}{n_1 + n_2}\right)^2
```

where $n_1$ and $n_2$ are the refractive indices of the two media. At each hit, the ray randomly reflects or refracts based on $R(\theta)$, naturally producing the characteristic bright rim of glass objects at grazing angles.

### The Rendering Equation

Global illumination solves the rendering equation (Kajiya, 1986), which describes the total outgoing radiance at a surface point as the sum of emitted light and all reflected light:

```math
L_o(\mathbf{x}, \omega_o) = L_e(\mathbf{x}, \omega_o) + \int_{\Omega} f_r(\omega_i, \omega_o) \, L_i(\mathbf{x}, \omega_i) \, (\omega_i \cdot \mathbf{n}) \, d\omega_i
```

where $L_e$ is emitted radiance, $f_r$ is the BRDF, $L_i$ is incoming radiance (which is itself the outgoing radiance from another surface — making this equation recursive), and the integral is over the hemisphere $\Omega$. This integral has no closed-form solution for general scenes.

Monte Carlo path tracing estimates it by sampling random directions and averaging:

```math
L_o \approx L_e + \frac{1}{N} \sum_{j=1}^{N} \frac{f_r(\omega_j, \omega_o) \, L_i(\mathbf{x}, \omega_j) \, (\omega_j \cdot \mathbf{n})}{p(\omega_j)}
```

where $p(\omega_j)$ is the probability density of the sampled direction. More samples means less noise but more computation — the variance decreases as $O(1/N)$, so reducing noise by half requires 4x the samples.

### Tradeoffs and Alternatives

**BVH vs. kd-tree**: Both are spatial acceleration structures with $O(\log n)$ average traversal. BVHs are simpler to build, handle dynamic scenes (objects can move without full rebuild), and have more predictable memory layout. Kd-trees can be slightly faster for static scenes with highly non-uniform geometry distribution, but they are harder to build well and cannot handle moving objects without full reconstruction.

**SAH vs. median split**: Median split is $O(n \log n)$ to build and produces balanced trees, but the balance is in primitive count, not in ray-hit probability. SAH is more expensive to build (evaluating all split candidates) but produces trees that are 2-3x faster to traverse. For offline rendering where build time is amortized over millions of rays, SAH is always worth it.

**Importance sampling vs. uniform sampling**: Uniform hemisphere sampling converges slowly because most sampled directions contribute little to the integral. Cosine-weighted sampling for diffuse surfaces and reflection-direction sampling for metals match the BRDF shape, reducing variance by orders of magnitude for the same sample count. The cost is a slightly more complex sampler — a worthwhile tradeoff.

**Russian roulette vs. fixed depth**: Fixed bounce depth (e.g., 10 bounces) introduces bias by cutting off light paths that would contribute energy. Russian roulette terminates paths probabilistically — at each bounce, the ray survives with probability proportional to the surface albedo. This is unbiased and naturally spends more computation on bright surfaces where deep bounces matter.

### Rendering Pipeline

```mermaid
flowchart TD
    Scene["Scene Description (JSON/OBJ)"] --> Parser["Scene Parser"]
    Parser --> BVH["BVH Construction (SAH)"]
    Parser --> Materials["Material Assignment"]

    subgraph Renderer["Path Tracer"]
        Camera["Camera Ray Generation"]
        Trace["Ray-Scene Intersection (BVH)"]
        Shade["Material Evaluation (BRDF)"]
        Bounce["Recursive Bounce (depth limit)"]
        Accumulate["Sample Accumulation"]
    end

    Camera --> Trace
    Trace --> |"hit"| Shade
    Shade --> Bounce
    Bounce --> Trace
    Trace --> |"miss"| SkyColor["Sky / Environment Map"]
    Shade --> Accumulate
    SkyColor --> Accumulate
    Accumulate --> Image["Output Image (PPM / PNG)"]

    BVH --> Trace
    Materials --> Shade
```

### Path Tracing Sequence

```mermaid
sequenceDiagram
    participant Camera
    participant BVH as BVH Traversal
    participant Material as Material BRDF
    participant Sampler
    participant Accumulator

    Camera->>BVH: Cast primary ray through pixel (u, v)
    BVH->>BVH: Traverse tree, find nearest hit
    BVH-->>Material: Hit point + surface normal
    Material->>Sampler: Request bounce direction
    Sampler-->>Material: Cosine-weighted sample ω_j
    Material->>BVH: Cast secondary ray (bounce)
    BVH->>BVH: Traverse tree, find nearest hit
    BVH-->>Material: Second hit point
    Material->>Material: Russian roulette (survive?)
    Material-->>Accumulator: Accumulated radiance for this path
    Accumulator->>Accumulator: Average over N samples
    Accumulator-->>Camera: Final pixel color
```

### BVH Traversal State Machine

```mermaid
stateDiagram-v2
    [*] --> TestRoot: Cast ray
    TestRoot --> TestLeftChild: Root AABB hit
    TestRoot --> Miss: Root AABB miss
    TestLeftChild --> TestLeftLeaf: Left is leaf
    TestLeftChild --> TestLeftChild: Descend left subtree
    TestLeftChild --> TestRightChild: Left AABB miss
    TestLeftLeaf --> UpdateNearest: Primitive hit
    TestLeftLeaf --> TestRightChild: Primitive miss
    TestRightChild --> TestRightLeaf: Right is leaf
    TestRightChild --> TestRightChild: Descend right subtree
    TestRightChild --> ReturnNearest: Right AABB miss
    TestRightLeaf --> UpdateNearest: Primitive hit
    TestRightLeaf --> ReturnNearest: Primitive miss
    UpdateNearest --> TestRightChild: Continue traversal
    UpdateNearest --> ReturnNearest: All nodes visited
    ReturnNearest --> [*]
    Miss --> [*]
```

### Rendering Convergence Timeline

```mermaid
gantt
    title Path Tracing Convergence (800×600 image)
    dateFormat X
    axisFormat %s

    section BVH Build
        Parse scene geometry    :0, 1
        SAH construction        :1, 3

    section Low-Quality Preview
        4 samples per pixel     :3, 5
        Gamma correction        :5, 5

    section Medium Quality
        16 samples per pixel    :5, 10
        Noise still visible     :10, 10

    section High Quality
        64 samples per pixel    :10, 22
        Acceptable noise level  :22, 22

    section Production Quality
        256 samples per pixel   :22, 50
        Tone mapping + output   :50, 51
```

### Key References

- Shirley, "Ray Tracing in One Weekend" (2020) — [raytracing.github.io](https://raytracing.github.io/books/RayTracingInOneWeekend.html)
- Pharr et al., "Physically Based Rendering: From Theory to Implementation" (2023) — [pbrt.org](https://www.pbrt.org/)
- Kajiya, "The Rendering Equation" (1986) — [SIGGRAPH](https://dl.acm.org/doi/10.1145/15886.15902)
- Möller & Trumbore, "Fast, Minimum Storage Ray-Triangle Intersection" (1997) — [JGT](https://doi.org/10.1080/10867651.1997.10487468)
- Wald, "On fast Construction of SAH-based Bounding Volume Hierarchies" (2007) — [IEEE RT](https://doi.org/10.1109/RT.2007.4342588)

## Real-World Applications

Ray tracing and path tracing are the standard for producing photorealistic images in any field where visual accuracy matters. The same algorithms that render movie frames also help architects preview buildings, engineers validate product designs, and scientists visualize data that cannot be photographed.

| Industry | Use Case | Impact |
|----------|----------|--------|
| Film & VFX | Rendering final-frame imagery for feature films, with physically accurate lighting, reflections, and shadows | Enables photorealistic characters and environments that are indistinguishable from live-action footage |
| Architecture | Generating interior and exterior visualizations of buildings before construction, with accurate natural lighting | Lets clients experience spaces before they are built, reducing costly design revisions by 30-50% |
| Product Design | Creating photorealistic product renders for catalogs, marketing, and design review without physical prototypes | Eliminates the need for expensive photo shoots, cutting product visualization costs by 60-80% |
| Gaming | Real-time ray tracing for reflections, global illumination, and shadows in interactive environments | Delivers cinematic visual quality in games, driving hardware adoption and player immersion |
| Scientific Visualization | Rendering volumetric data (medical scans, fluid simulations, molecular structures) with physically accurate light transport | Makes complex 3D data interpretable, helping researchers spot patterns invisible in 2D slices |

## Project Structure

```
ray-tracer/
├── src/
│   ├── __init__.py
│   ├── geometry/
│   │   ├── __init__.py
│   │   ├── vec3.py                # 3D vector and point operations
│   │   ├── ray.py                 # Ray class (origin + direction)
│   │   ├── sphere.py              # Ray-sphere intersection
│   │   ├── triangle.py            # Möller-Trumbore ray-triangle intersection
│   │   ├── aabb.py                # Axis-aligned bounding box
│   │   └── mesh.py                # Triangle mesh loader (OBJ format)
│   ├── acceleration/
│   │   ├── __init__.py
│   │   ├── bvh.py                 # BVH construction with SAH
│   │   └── traversal.py           # Iterative BVH ray traversal
│   ├── materials/
│   │   ├── __init__.py
│   │   ├── lambertian.py          # Diffuse material (cosine-weighted sampling)
│   │   ├── metal.py               # Specular reflection with fuzz
│   │   ├── dielectric.py          # Glass (Snell's law + Schlick's approximation)
│   │   └── emissive.py            # Light-emitting material
│   └── rendering/
│       ├── __init__.py
│       ├── camera.py              # Pinhole camera with defocus blur
│       ├── path_tracer.py         # Monte Carlo path tracing integrator
│       ├── sampler.py             # Stratified and importance sampling
│       └── image.py               # Image buffer and PPM/PNG output
├── scenes/
│   └── cornell_box.json
├── configs/
│   └── render_settings.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Render the Cornell Box scene
python -m src.rendering.path_tracer --scene scenes/cornell_box.json --width 800 --height 600 --samples 100

# Render with BVH stats
python -m src.acceleration.bvh --scene scenes/cornell_box.json --stats

# Quick preview (low samples)
python -m src.rendering.path_tracer --scene scenes/cornell_box.json --width 400 --height 300 --samples 4
```

## Implementation Details

### What makes this non-trivial

- **SAH-based BVH**: Naive median-split BVH works but produces suboptimal trees. The SAH evaluates all candidate split planes along each axis and picks the one minimizing expected traversal cost. This typically yields 2-3x faster rendering than median split.
- **Iterative traversal**: Recursive BVH traversal blows the stack on deep trees. The traversal uses an explicit stack with front-to-back ordering (testing the nearer child first) and early termination when the current best hit is closer than the far child's bounding box.
- **Importance sampling**: Naive uniform hemisphere sampling converges slowly. The path tracer uses cosine-weighted sampling for diffuse surfaces (matching the BRDF shape) and reflection-direction sampling for metals, reducing variance by orders of magnitude.
- **Russian roulette termination**: Instead of a fixed bounce depth, the path tracer uses Russian roulette — at each bounce, the ray survives with probability proportional to the surface albedo. This is unbiased and naturally terminates paths in dark regions while allowing deep bounces in bright ones.
- **Gamma correction and tone mapping**: Raw radiance values are in linear space. The image writer applies gamma correction ($\gamma = 2.2$) and optional Reinhard tone mapping to produce visually correct output.
