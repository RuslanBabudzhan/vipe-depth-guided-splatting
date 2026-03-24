# ViPE + Gaussian Splatting Pipeline

This repository contains end-to-end pipelines for reconstructing a 3D scene from a sparse set of aerial images using ViPE and Gaussian splatting.

The repository contains two implementations:
* baseline — camera pose reconstruction using ViPE and training Gaussian Splatting via graphdeco-inria gaussian-splatting.
* depth regularization — undistortion and point cloud refinement using COLMAP, and training Gaussian Splatting with depth regularization.

![Roof-gif-comparison](assets/gifs/flights_roof.gif)


The baseline path follows the simplest ViPE-to-GS route from input frames to a renderable 3DGS scene. 
The refined path follows the same route, but adds geometry cleanup and monocular inverse-depth regularization before the splatting step to reduce geometric artifacts.

The creation and implementation of the depth pipeline was driven by the assumption that in some use cases, geometric plausibility takes precedence over fine-detail accuracy.

Below is the high-level pipeline of the solution.

```mermaid
flowchart LR
    IN[Input frames] -->|video| VIPE[ViPE]

    VIPE -->|poses + sparse cloud + frames| GS0[GS baseline]
    VIPE -->|poses + sparse cloud + frames| UND

    subgraph COLMAP
        direction TB
        UND[Undistortion]
        TRI[Feature matching / retriangulation]
        UND -->|undistorted frames| TRI
    end

    UND -->|undistorted frames| DA[Depth Anything V2]
    UND -->|undistorted frames| GS1[GS depth]
    TRI -->|refined poses + sparse cloud| GS1
    DA -->|inverse depth| GS1

    style COLMAP fill:transparent,stroke:#333,stroke-width:5px,stroke-dasharray: 5 5
```

## Depth regularization motivation

For certain applications, such as situational awareness or path planning, accurate geometric reconstruction matters more than texture detail. In the arbitrary-viewpoint renders above, we can see that the default ViPE → GS approach produces artifacts, for example on the roof of the building.

The reason is that, in the input data, this part of the scene is visible from similar viewpoints, so the surface points are underconstrained. This means that during GS training, we overfit to rendering in the image planes without properly accounting for the spatial structure.

Clearly, addressing this requires introducing some additional constraint. The most obvious choice is depth, since it contains information about the positions of points in space along the direction perpendicular to the image plane.

The practical viability of using GS in cases where the scene is intended for downstream analysis rather than final visualization remains an open question. In practice, for such tasks we would obviously prefer to use SfM + MVS, but here the attempt to solve the problem using GS-based tools is presented.

## Requirements

* Linux host
* NVIDIA GPU
* Docker
* NVIDIA Container Toolkit
* Input frames stored in a mounted data directory
* Depth Anything V2 checkpoint available at:

  * `/workspace/data/checkpoints/depth_anything_v2_vitl.pth` inside the container
  * `${HOST_DATA_DIR}/checkpoints/depth_anything_v2_vitl.pth` on the host

Depth Anything V2 is required only for depth regularization.



## Installation

### 1. Clone the repository with submodules

```bash
git clone --recurse-submodules vipe-depth-guided-splatting
cd vipe-depth-guided-splatting
```

### 2. Create the local config

```bash
cp .env.example .env
```

Edit `.env` and set at least:

```env
HOST_DATA_DIR=/absolute/path/to/your/data
```

### 3. Prepare the mounted data directory

Expected structure on the host:

```text
${HOST_DATA_DIR}/
├─ scenes/
│  └─ ${SCENE_NAME}/
│     └─ images_raw/
│        └─ <input frames matching FRAME_GLOB>
└─ checkpoints/
   └─ depth_anything_v2_vitl.pth  (optional, only for depth regularization)
```

Example checkpoint download:

```bash
mkdir -p "$HOST_DATA_DIR/checkpoints"
wget -O "$HOST_DATA_DIR/checkpoints/depth_anything_v2_vitl.pth" \
  "https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth?download=true"
```

### 4. Build the Docker image

```bash
make build
```

### 5. Validate the local setup

```bash
make check
```

### 6. Enter the container

```bash
make shell
```

All pipeline commands below are intended to be run **inside the container shell**.



## Configuration

This repository uses two config layers.

### Pipeline config

User-facing run configuration. `.env.example` contains the configuration used to produce the published results.


* `HOST_DATA_DIR` — absolute path to the mounted host data directory
* `TORCH_CUDA_ARCH_LIST` — CUDA compute capability used to compile PyTorch CUDA extensions
* `SCENE_NAME` — scene identifier
* `FRAME_GLOB` — input frame pattern inside `images_raw`
* `VIDEO_HEIGHT` — FFmpeg output height
* `VIDEO_FPS` — FFmpeg input frame rate (does not affect the result, only for visualization)
* `GS_RESOLUTION` — Gaussian Splatting training resolution factor
* `GS_ITERATIONS` — number of training iterations
* `DEPTH_L1_WEIGHT_INIT` — initial depth regularization weight
* `DEPTH_L1_WEIGHT_FINAL` — final depth regularization weight

To reproduce the results from the repository, please set the `HOST_DATA_DIR` and `TORCH_CUDA_ARCH_LIST`. `TORCH_CUDA_ARCH_LIST` depends on the GPU you are using; the list is available here: [CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus).

### ViPE config

Lower-level ViPE SLAM defaults are placed at `configs/vipe.env`. These settings control the SLAM module inside ViPE:

* `SLAM_FRONTEND_RADIUS` — frontend optimization window radius.
* `SLAM_BACKEND_RADIUS` — backend optimization window radius.
* `SLAM_WARMUP` — number of warmup frames before SLAM begins tracking.

<details>
  <summary>On ViPE SLAM parameters</summary>

  ViPE is designed as a keyframe-based SLAM system that generally follows the frontend/backend structure of DROID-SLAM ([paper](https://research.nvidia.com/labs/toronto-ai/vipe/assets/paper.pdf)). In ViPE, keyframe selection is based on the estimated motion from the current frame to the previous keyframe, combining two signals: weighted dense optical flow from the DROID-style dense-flow network and sparse keypoint tracks from cuVSLAM, where features are detected with Shi–Tomasi and tracked with Lucas–Kanade.

  In our 1 fps DJI aerial sequence, adjacent accepted frames are often too far apart for these local pairwise constraints to remain reliable. Empirically, the displacement of the same building corner between neighboring frames is about 300 px at 1440×1080 resolution, and the overlap between some temporally nearby frames is already low. In this regime, the default ViPE configuration becomes unstable on our data.

  The change `frontend_radius=1` and `backend_radius=1` reduces the size of the deterministic temporal neighborhood inserted into the BA graph. In the current ViPE code, rad=2 forces frame `i` to connect to `i-3`, `i-2`, `i-1`, while `rad=1` forces connections only to `i-2`, `i-1`. Therefore, reducing rad removes the weakest forced local temporal links from the graph and makes the optimization rely more on shorter-baseline pairs with better overlap. Here is what the overlap between these forced connections look like on our data:

  ![image-difference](assets/images/input_3235.png)
  ![image-difference](assets/images/input_3335.png)

  The change `warmup=4` makes ViPE initialize the frontend earlier. In the implementation, initialization starts exactly when the number of buffered keyframes reaches warmup. With the default `warmup=8`, the initialization window spans too much motion for this sparse sequence. Reducing it to 4 shortens that span, while still matching the assumptions of the current frontend code, which explicitly averages the last four disparity maps during initialization.


</details>


### Gaussian Splatting config

Lower-level Gaussian Splatting defaults are placed at `configs/gaussian_splatting.env`. These settings are chosen to fit Gaussian Splatting training within 8 GB of VRAM. Explanation:

* `DENSIFY_UNTIL_ITER` — iteration until which new Gaussians can still be added.
* `DENSIFICATION_INTERVAL` — how often densification is performed during training. 
* `DENSIFY_GRAD_THRESHOLD` — gradient threshold controlling how aggressively new Gaussians are added.
* `OPACITY_RESET_INTERVAL` — how often Gaussian opacities are reset to stabilize training.
* `PERCENT_DENSE` — controls how densely new Gaussians are added relative to scene size.
* `TEST_ITERATIONS` — iterations at which intermediate evaluation renders are produced; `-1` disables them.


## Baseline Workflow

The basic workflow for producing a Gaussian Splatting reconstruction.

### Compose video
This target converts the input image frames into an MP4 file.

```bash
make video
```

### Launch ViPE
This target runs ViPE and exports the resulting sparse 3D point cloud and camera poses in COLMAP format.

```bash
make vipe
```

### Visualize ViPE
Launches an interactive 3D viewer for inspecting the sparse reconstruction in a browser.

```bash
make vipe-visualize
```

Open the viewer in your browser: [Open Viser](http://localhost:20540/).

### Train Gaussian Splatting
This target trains Gaussian Splatting and renders the scene along the camera trajectory.

```bash
make splats
```

### Baseline output locations

`/workspace/data/scenes/${SCENE_NAME}/videos/${SCENE_NAME}_${VIDEO_HEIGHT}.mp4` — MP4 video used as input for ViPE.

`/workspace/data/scenes/${SCENE_NAME}/outputs/vipe_results/` — Raw ViPE outputs. Useful for inspection and debugging.

`/workspace/data/scenes/${SCENE_NAME}/outputs/gs/baseline/${SCENE_NAME}_${VIDEO_HEIGHT}/train` — Rendered Gaussian Splatting images.

## Depth-guided Workflow

The refined workflow for producing a depth-guided Gaussian Splatting reconstruction.

### Compose video
This target converts the input image frames into an MP4 file. This step is the same as in the baseline and does not need to be repeated.


```bash
make video
```

### Launch ViPE
This target runs ViPE and exports the resulting sparse 3D point cloud and camera poses in COLMAP format. This step is the same as in the baseline and does not need to be repeated.


```bash
make vipe
```

### Prepare refined COLMAP scene
This target performs the full refinement stage before training:

- patches COLMAP image names
- undistorts the scene
- retriangulates sparse geometry
- generates 16-bit inverse-depth maps with Depth Anything V2
- estimates depth scale parameters for Gaussian Splatting

```bash
make colmap-refine
```

### Train depth-guided Gaussian Splatting
This target trains Gaussian Splatting on the refined undistorted scene using monocular inverse-depth regularization, and then renders the result along the camera trajectory.

```bash
make splats-depth
```

### Depth-guided output locations

`/workspace/data/scenes/${SCENE_NAME}/outputs/vipe_results_colmap/${SCENE_NAME}_${VIDEO_HEIGHT}_patch/` — Patched COLMAP scene used as input for undistortion.

`/workspace/data/scenes/${SCENE_NAME}/outputs/vipe_results_colmap/${SCENE_NAME}_${VIDEO_HEIGHT}_undist/` — Undistorted and retriangulated COLMAP scene used for refined training.

`/workspace/data/scenes/${SCENE_NAME}/outputs/vipe_results_colmap/${SCENE_NAME}_${VIDEO_HEIGHT}_undist/depths_da2/` — 16-bit inverse-depth maps predicted by Depth Anything V2. Must be non-zero.

`/workspace/data/scenes/${SCENE_NAME}/outputs/vipe_results_colmap/${SCENE_NAME}_${VIDEO_HEIGHT}_undist/depth_params.json` — Depth scale parameters estimated for depth-guided Gaussian Splatting. Must be non-zero.

`/workspace/data/scenes/${SCENE_NAME}/outputs/gs/depth/${SCENE_NAME}_${VIDEO_HEIGHT}/train` — Rendered depth-guided Gaussian Splatting images.




## Results

The use of depth regularization has both positive and negative effects:

* Regularization helped significantly smooth out artifacts on the underconstrained surface.
* At the same time, regularization noticeably smoothed textures and reduced detail.

This is how it appears in the render of an area not covered by the camera flight path. Here, it is clear that with depth regularization, the Gaussians above the building roof protrude less, but texture detail is lost:

![Roof-image-comparison](assets/images/roof-mosaic.png)
![Roof-gif-comparison](assets/gifs/flights_roof.gif)

The detail loss is also visible in renders from the camera viewpoint:

![Camera-image-comparison](assets/images/camera-mosaic.png)

See-through holes are also smoothed out, but this does not worsen the geometry:
![Wall-image-comparison](assets/images/wall-mosaic.png)

The regression occurred on more complex shapes, such as trees:
![Tree-image-comparison](assets/images/trees-mosaic.png)
![Side-gif-comparison](assets/gifs/flights_side.gif)

The likely cause lies in the regularization design. The base splats use a combination of L1 and SSIM as a loss function, which helps preserve detail. For depth supervision, however, the standard L1 regularization is used, which can reduce fine detail. This is a well-known issue and is discussed, for example, in the [DET-GS paper](https://arxiv.org/abs/2508.04099).

From this, the following conclusions can be drawn:

1. Depth regularization improves the geometry of solid objects and large-area surfaces.
2. In its current form, this regularization reduces detail for small objects.

## Next steps

Depth regularization was used to address one specific issue in one specific part of the scene. This is clearly not a general solution, but rather a demonstration of the approach. The research motivation was also left unaddressed, and for the stated real-world goals, a different method would likely be more appropriate.

Still, as a continuation of research into 3D reconstruction of underconstrained scenes using Gaussian splatting, the following next steps can be identified:

1. Use a different approach for depth-guided training. For example, DN-Splatter ([paper](https://arxiv.org/html/2403.17822v2), [repo](https://github.com/maturk/dn-splatter)) looks quite promising. An example is shown under the spoiler.
    <details>
      <summary>DN-splatter example</summary>

      A preliminary run of DN-Splatter yielded depth handling that was several times better than the depth regularization in the INRIA repo. However, the method requires significantly more resources, so these renders were produced using extremely low training settings.


      ![DN-Splatter](assets/images/dn-mosaic.png)
    </details>



2. Move training to a machine with more VRAM. The settings provided in `configs/gaussian_splatting.env` are also very conservative. Simply increasing the number of Gaussians looks like low-hanging fruit.

3. A simple modification of the regularizer in gaussian-splats is unlikely to produce an order-of-magnitude better result, but at this point it is clear that not everything possible has been squeezed out of it yet, and it looks like a low-effort improvement.

4. It would be worth taking a more careful look at the ViPE -> GS-Depth transition without the additional dependency on COLMAP. Using COLMAP for undistortion and 2D-3D matching does not appear to be strictly necessary, and is driven by the fact that feeding ViPE outputs directly into depth-guided GS produced additional geometrical artifacts.

5. Exporting ViPE outputs to COLMAP format in ViPE repo has [not been implemented](https://github.com/nv-tlabs/vipe/blob/main/scripts/vipe_to_colmap.py#L58) yet, so undistorting inside ViPE (`pipeline=wide_angle`) is not currently possible. One option would be to contribute that feature. Alternatively, the images could be undistorted before ViPE, though that would be a workaround.

6. COLMAP installation in this repo currently does not support GPU, and that should be fixed.

7. The current regularizer weight is 100, which is 100 times higher than the default. The reason for this discrepancy is worth investigating. There are also minor issues in the implementation; for example, they [suggest](https://github.com/graphdeco-inria/gaussian-splatting?tab=readme-ov-file#depth-regularization) using the 8-bit output of Depth Anything 2, but then normalize it as if it were [16-bit](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/utils/camera_utils.py#L28). 

8. A proper quality metric should be designed instead of relying solely on visual inspection.

9. During the preparation of the refined scene, depth is estimated using `depth_anything_v2_vitl.pth`, which has to be downloaded separately. ViPE also uses a monocular depth model. It would be worth trying that one as well and comparing the results.
