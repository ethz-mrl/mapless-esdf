# Implementation Notes

This file documents how the query is implemented, the build options, the tests, and
the layout of the repository. The [README](../README.md) covers installation and use.

## How the Query Works

The optimistic distance is the distance to the back-projected depth pixel closest to
the query point over all pixels of all buffered frames, which are evaluated in
parallel. To avoid evaluating every pixel, the search is formulated as a
branch-and-bound over a two-level hierarchy. On insertion of a frame, the minimum and
maximum depth are stored for every tile of 32×16 pixels and for every macro tile of
8×8 tiles. The depth range and the pixel extent of a tile define a box in camera
coordinates, whose distance to the query point is a lower bound on the distance to
any point in the tile. Tiles whose lower bound exceeds the current best distance are
pruned without reading their pixels.

The effectiveness of the pruning depends on how early a close candidate is found. The
query point is therefore projected into each frame, and the tile that contains its
projection is evaluated first. The search domain is then recomputed from the
resulting distance, and the remaining tiles are traversed outward from the projected
pixel, so that close candidates are evaluated early. Each candidate is encoded in a
single 64-bit key whose upper 32 bits hold its squared distance, so that the minimum
over all candidates is obtained with a single `atomicMin`.

For the conservative distance, occlusion boundaries are modelled as segments on the
camera rays of the depth pixels, each bounded by the depth of its pixel and the depth
of the adjacent pixel closest to the projection of the query point. The nearest
segment is determined by the same search, with the optimistic distance as the
truncation radius. The signed distances of all frames are then merged by taking
their maximum, so a point is reported as free if any frame has observed it as free.

Each frame can carry a pose covariance. Obstacles observed in a frame are then
inflated by a margin of *c* standard deviations of the pose uncertainty, propagated
to the query point through its lever arm from the camera center
(`pose_covariance_confidence`, default *c* = 4 as in the paper). This limits the
extent to which a frame with a large pose error can erode obstacles observed in
other frames. The effectiveness of this compensation depends on the accuracy of the
covariance.

All pruning bounds are scaled by a factor slightly below one before they are
compared, so candidates that tie the current minimum are never discarded, and the
result matches that of an exhaustive search over all pixels.

Section III of the paper gives a formal description of the method. The two-level tile
hierarchy, the search order, and the scaling of the bounds are implementation details
that the paper does not cover.

## Build Options

`CMAKE_CUDA_ARCHITECTURES` defaults to `native`, or to a list of architectures if no
GPU is visible during configuration. For cross-compilation it must be set explicitly,
for example `-DCMAKE_CUDA_ARCHITECTURES=87` for a Jetson Orin.

| Option | Description | Default |
|---|---|---|
| `CUDA_DEPTH_BUFFER_BUILD_TESTS` | Unit and system tests | `ON` |
| `CUDA_DEPTH_BUFFER_BUILD_EXAMPLES` | C++ examples | `ON` |
| `CUDA_DEPTH_BUFFER_BUILD_BENCHMARK` | Throughput benchmark | `OFF` |
| `CUDA_DEPTH_BUFFER_BUILD_PYTHON` | Python extension | `OFF` |
| `CUDA_DEPTH_BUFFER_ENABLE_PROFILING` | Per-stage timing | `ON` |

## Tests

The tests do not rely on recorded data. Scenes are composed of geometric primitives
with closed-form ray intersections, so depth images are computed analytically and the
geometry is known exactly. Query results are compared against an exhaustive search
over all pixels of all frames (`bruteForceDistances`).

The pruning bounds are tested separately. A bound that is too large discards valid
candidates, and the query then overestimates the clearance without any indication in
its output. Each bound is therefore verified against the complete set of points it
has to cover. The tile bound is verified against every pixel of the tile, with the
depth minimised in closed form, and the bound on the projected bounding box against
the entire pixel grid.

Four of the six test executables do not require a GPU, and `ctest -LE gpu` runs only
these.

## Repository Layout

```
include/mrl/cuda_depth_buffer/   public API, plain C++
src/                             implementation
src/kernels/                     one header per stage of the query
python/                          pybind11 bindings and their tests
ros/                             ROS 2 packages
examples/                        notebook, threading example, and RViz demonstration
benchmark/                       throughput benchmark on a generated scene
test/                            unit and system tests
```
