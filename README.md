# Mapless ESDF

GPU-accelerated Euclidean signed distance queries evaluated directly on a buffer of
posed depth images, without constructing a map. This repository contains the
implementation of the method presented in

> **Low-Latency Mapless ESDF Queries for MAV Reactive Collision Avoidance**<br>
> Leonard Freissmuth, Cedric Le Gentil, Helen Oleynikova, and Stefan Leutenegger<br>
> IEEE Robotics and Automation Letters (RA-L), vol. 12, no. 1, 2027

**[Paper](https://ieeexplore.ieee.org/document/11789712) | [arXiv](https://arxiv.org/abs/2610.13158) | [Project page](https://ethz-mrl.github.io/mapless-esdf) | [Video](https://youtu.be/LUt-1FCRhuY)**

![Optimistic and conservative signed distances in a horizontal slice through a generated forest](docs/channels.png)

## Overview

The library maintains a circular buffer of *N* posed depth images on the GPU and
evaluates each query directly on these images. A frame can be queried immediately
after insertion, the spatial resolution is determined by the pixel footprint of the
camera, and the memory footprint remains constant during operation.

Since the buffer covers only the space observed in the buffered frames, the library is
tailored to low-latency distance queries in close proximity of the sensor, as in
reactive collision avoidance on micro aerial vehicles. Other applications are
multi-view workspace monitoring and ESDF queries on single depth frames.

For each query point, the library returns the distance, its gradient, and the closest
point under two treatments of the space that no buffered frame has observed.

| | Unobserved Space Is Treated As | Distance To |
|---|---|---|
| **Optimistic** | free | the nearest point back-projected from a depth pixel |
| **Conservative** | occupied | the nearest observed surface or boundary of unknown space, signed |

In the figure above, blue denotes space that no frame has observed, red denotes space
observed as free, and the white band between them marks the boundary of unknown space.
The optimistic distance is returned with every query. The conservative distance is
computed only on request, and omitting it reduces the query time by nearly half.

Section III of the paper describes the method.
[`docs/implementation.md`](docs/implementation.md) documents implementation details
that the paper does not cover, the build options, and the tests.

## Getting Started

The library requires an NVIDIA GPU with the CUDA toolkit, CMake 3.20 or newer, Eigen,
and yaml-cpp. `Dockerfile.dev` builds and tests the library in a container, and
`Dockerfile.ros` builds the ROS 2 node.

### Python

```bash
pip install .        # builds from source against the local CUDA toolkit
```

```python
import numpy as np
from cuda_depth_buffer import BufferParams, CameraIntrinsics, CudaDepthBuffer

intrinsics = CameraIntrinsics(fx=400, fy=400, cx=319.5, cy=239.5,
                              width=640, height=480, z_near=0.2, z_far=20.0)
buffer = CudaDepthBuffer(intrinsics, BufferParams(num_frames=20))

buffer.set_posed_depth_image(depth, pose, stamp_ns=0)   # pose is x y z qx qy qz qw

result = buffer.query(points, conservative=True, truncation_radius=2.5)
result.conservative_distance   # (N,)   signed distance in metres
result.conservative_gradient   # (N, 3) gradient of the signed distance
result.conservative_closest    # (N, 3) closest point on a surface or occlusion boundary
```

Depth images and query points can be passed as NumPy arrays, or as PyTorch tensors and
CuPy arrays on the GPU, which are accessed without a copy. The notebook
[`examples/python/demo.ipynb`](examples/python/demo.ipynb) demonstrates the interface
on a camera trajectory past a procedurally generated forest.

### C++

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build
```

```cpp
#include <mrl/cuda_depth_buffer/depth_buffer.hpp>

mrl::CudaDepthBuffer buffer(intrinsics, params);
buffer.setPosedDepthImage(depth, pose, stamp_ns);

mrl::QueryResults results;
buffer.query(queries, num_queries, /*conservative=*/true, results, 2.5f);
```

```cmake
find_package(cuda_depth_buffer REQUIRED)
target_link_libraries(your_target PRIVATE mrl::cuda_depth_buffer)
```

### ROS 2

The ROS 2 node is documented in [`ros/README.md`](ros/README.md).
[`examples/ros/`](examples/ros/README.md) contains a demonstration that generates its
own bag file and visualizes the result in RViz.

![rviz](examples/ros/rviz.png)

## Parameters

The main parameters of `BufferParams` are listed below.

| Parameter | Effect |
|---|---|
| `num_frames` | Number *N* of buffered frames |
| `min_pool_size` | Min-pools each depth image with a *p*×*p* kernel on insertion, which trades accuracy for query time |
| `use_keyframing` | Keeps the latest frame in one slot and keyframes in the remaining slots |
| `pose_covariance_confidence` | Inflates the obstacles observed in a frame by *c* standard deviations of its pose uncertainty, if the frame carries a pose covariance (default *c* = 4, as in the paper) |

## Runtime

The following numbers are reported in the paper. They were measured on an NVIDIA Jetson
Orin NX with 16 GB of shared memory, on forest sequences recorded with a RealSense
D455, with *N* = 5 frames and a truncation radius of 1 m. Total latency denotes the
time from the start of the last frame integration to the answer of the last query.

| Metric | Value |
|---|---|
| Pre-processing per frame, median | 0.26 ms to 0.37 ms, depending on *p* |
| Total latency of 400 queries, full resolution (*p* = 1) | 6.2 ms |
| Total latency of 400 queries, all pooling levels | 3.3 ms to 6.2 ms |
| Memory of five full-resolution frames | 5.9 MiB |

Under the same conditions, NVBlox requires a total latency of 199 ms at a voxel size of
2 cm and 11 ms at 20 cm. The paper contains the complete comparison. The throughput on
other hardware can be measured with
[`benchmark/query_benchmark.cpp`](benchmark/query_benchmark.cpp), which is built with
`-DCUDA_DEPTH_BUFFER_BUILD_BENCHMARK=ON`.

## Citation

If you use this library in your research, please cite the paper. An open-access version
is available on [arXiv](https://arxiv.org/abs/2610.13158).

```bibtex
@article{freissmuth2026mapless,
    title={Low-Latency Mapless {ESDF} Queries for {MAV} Reactive Collision Avoidance},
    author={Freissmuth, Leonard and Le Gentil, Cedric and Oleynikova, Helen and Leutenegger, Stefan},
    journal={IEEE Robotics and Automation Letters},
    volume={12},
    number={1},
    pages={414--421},
    year={2027},
    doi={10.1109/LRA.2026.3752369}
}
```

## License

This project is released under the BSD 3-Clause License. See [`LICENSE`](LICENSE).
