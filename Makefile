SHELL := /bin/bash

-include .env
include configs/gaussian_splatting.env
include configs/vipe.env

IMAGE ?= vipesplat:latest
BASE_IMAGE ?= nvidia/cuda:12.8.0-devel-ubuntu22.04
TORCH_CUDA_ARCH_LIST ?= 8.9
CONTAINER_NAME ?= $(firstword $(subst :, ,$(IMAGE)))

APP_ROOT := /workspace
DATA_ROOT := $(APP_ROOT)/data
SUBMODULES_ROOT := $(APP_ROOT)/submodules

SCENE_ROOT := $(DATA_ROOT)/scenes/$(SCENE_NAME)
RAW_DIR := $(SCENE_ROOT)/images_raw
VIDEO_DIR := $(SCENE_ROOT)/videos
OUT_DIR := $(SCENE_ROOT)/outputs
CHECKPOINTS_DIR := $(DATA_ROOT)/checkpoints

RUN_ID := $(SCENE_NAME)_$(VIDEO_HEIGHT)
VIDEO_PATH := $(VIDEO_DIR)/$(RUN_ID).mp4
DA2_CKPT := $(CHECKPOINTS_DIR)/depth_anything_v2_vitl.pth

VIPE_OUT := $(OUT_DIR)/vipe_results
COLMAP_ROOT := $(OUT_DIR)/vipe_results_colmap
COLMAP_ORIG := $(COLMAP_ROOT)/$(RUN_ID)
COLMAP_PATCH := $(COLMAP_ROOT)/$(RUN_ID)_patch
COLMAP_UNDIST := $(COLMAP_ROOT)/$(RUN_ID)_undist
DB := $(COLMAP_UNDIST)/database.db
TRI := $(COLMAP_UNDIST)/sparse_triangulated
DEPTHS := $(COLMAP_UNDIST)/depths_da2

GS_ROOT := $(OUT_DIR)/gs
GS_BASELINE := $(GS_ROOT)/baseline/$(RUN_ID)
GS_DEPTH := $(GS_ROOT)/depth/$(RUN_ID)

.PHONY: build check shell video vipe vipe-visualize splats colmap-refine splats-depth

build:
	docker build \
		--build-arg BASE_IMAGE="$(BASE_IMAGE)" \
		--build-arg TORCH_CUDA_ARCH_LIST="$(TORCH_CUDA_ARCH_LIST)" \
		-t "$(IMAGE)" .

check:
	@if [ ! -f .env ]; then echo ".env not found"; exit 1; fi
	@if [ -d "$(DATA_ROOT)" ]; then ROOT="$(DATA_ROOT)"; else ROOT="$(HOST_DATA_DIR)"; fi; \
	test -n "$$ROOT" || { echo "HOST_DATA_DIR is empty"; exit 1; }; \
	test -d "$$ROOT/scenes/$(SCENE_NAME)/images_raw" || { echo "missing $$ROOT/scenes/$(SCENE_NAME)/images_raw"; exit 1; }; \
	compgen -G "$$ROOT/scenes/$(SCENE_NAME)/images_raw/$(FRAME_GLOB)" > /dev/null || { echo "Can't find $$ROOT/scenes/$(SCENE_NAME)/images_raw/$(FRAME_GLOB)"; exit 1; }; \
	if [ ! -f "$$ROOT/checkpoints/depth_anything_v2_vitl.pth" ]; then \
		echo "warning: missing $$ROOT/checkpoints/depth_anything_v2_vitl.pth"; \
	fi
	@echo "checks passed"

shell:
	@test -n "$(HOST_DATA_DIR)" || { echo "HOST_DATA_DIR is empty"; exit 1; }
	docker run --gpus all --rm -it \
		--name "$(CONTAINER_NAME)" \
		--ipc=host \
		-p 20540:20540 \
		-e PYTHONPATH="$(APP_ROOT)/submodules/vipe:$(APP_ROOT)/submodules/Depth-Anything-V2" \
		-e GRADIO_SERVER_NAME=0.0.0.0 \
		-v "$(PWD):$(APP_ROOT)" \
		-v "$(HOST_DATA_DIR):$(DATA_ROOT)" \
		-w "$(APP_ROOT)" \
		"$(IMAGE)"

video:
	mkdir -p "$(VIDEO_DIR)"
	cd "$(RAW_DIR)" && ffmpeg -y -framerate "$(VIDEO_FPS)" -pattern_type glob -i '$(FRAME_GLOB)' \
		-vf "scale=-2:$(VIDEO_HEIGHT)" -c:v libx264 -pix_fmt yuv420p -g 6 -preset fast -crf 18 \
		"$(VIDEO_PATH)"
	@echo "Video created: $(VIDEO_PATH)"

vipe:
	mkdir -p "$(VIPE_OUT)" "$(COLMAP_ROOT)"
	conda run --no-capture-output -n vipe python submodules/vipe/run.py \
		pipeline=no_vda \
		streams=raw_mp4_stream \
		streams.base_path="$(VIDEO_PATH)" \
		pipeline.output.path="$(VIPE_OUT)" \
		pipeline.output.save_artifacts=true \
		pipeline.output.save_slam_map=true \
		pipeline.output.save_viz=true \
		pipeline.slam.frontend_radius=$(SLAM_FRONTEND_RADIUS) \
		pipeline.slam.backend_radius=$(SLAM_BACKEND_RADIUS) \
		pipeline.slam.warmup=$(SLAM_WARMUP)
	conda run --no-capture-output -n vipe python submodules/vipe/scripts/vipe_to_colmap.py \
		"$(VIPE_OUT)" --sequence "$(RUN_ID)" --use_slam_map -o "$(COLMAP_ROOT)"
	mkdir -p "$(COLMAP_ORIG)/sparse/0"
	cp "$(COLMAP_ORIG)"/{cameras,images,points3D}.txt "$(COLMAP_ORIG)/sparse/0/"
	@echo "ViPE run finished. Poses: $(COLMAP_ORIG)/sparse/0/"

vipe-visualize:
	@echo "Please find ViPE scene visualization on http://localhost:20540/" 
	conda run --no-capture-output -n vipe vipe visualize "$(VIPE_OUT)"

splats:
	mkdir -p "$(dir $(GS_BASELINE))"
	conda run --no-capture-output -n gaussian_splatting python submodules/gaussian-splatting/train.py \
		-s "$(COLMAP_ORIG)" \
		-i . \
		-m "$(GS_BASELINE)" \
		-r "$(GS_RESOLUTION)" \
		--iterations "$(GS_ITERATIONS)" \
		--densify_until_iter "$(DENSIFY_UNTIL_ITER)" \
		--densification_interval "$(DENSIFICATION_INTERVAL)" \
		--densify_grad_threshold "$(DENSIFY_GRAD_THRESHOLD)" \
		--opacity_reset_interval "$(OPACITY_RESET_INTERVAL)" \
		--percent_dense "$(PERCENT_DENSE)" \
		--test_iterations "$(TEST_ITERATIONS)" \
		--save_iterations "$(GS_ITERATIONS)"
	conda run --no-capture-output -n gaussian_splatting python submodules/gaussian-splatting/render.py \
		-m "$(GS_BASELINE)" -s "$(COLMAP_ORIG)"

colmap-refine:
	rm -rf "$(COLMAP_PATCH)" "$(COLMAP_UNDIST)"
	mkdir -p "$(COLMAP_PATCH)" "$(COLMAP_UNDIST)"

	cp "$(COLMAP_ORIG)/sparse/0/cameras.txt"  "$(COLMAP_PATCH)/"
	cp "$(COLMAP_ORIG)/sparse/0/points3D.txt" "$(COLMAP_PATCH)/"
	cp "$(COLMAP_ORIG)/sparse/0/images.txt"   "$(COLMAP_PATCH)/"

	conda run --no-capture-output -n gaussian_splatting python scripts/patch_colmap_images.py "$(COLMAP_PATCH)/images.txt"

	colmap image_undistorter \
		--image_path "$(COLMAP_ORIG)/images" \
		--input_path "$(COLMAP_PATCH)" \
		--output_path "$(COLMAP_UNDIST)" \
		--output_type COLMAP
	mkdir -p "$(COLMAP_UNDIST)/sparse/0"
	cp "$(COLMAP_UNDIST)/sparse/"{cameras.bin,images.bin,points3D.bin} "$(COLMAP_UNDIST)/sparse/0/"
	rm -f "$(DB)"
	rm -rf "$(TRI)"
	mkdir -p "$(TRI)" "$(DEPTHS)"
	colmap feature_extractor \
		--database_path "$(DB)" \
		--image_path "$(COLMAP_UNDIST)/images" \
		--ImageReader.single_camera 1 \
		--ImageReader.camera_model PINHOLE \
		--SiftExtraction.use_gpu 0
	colmap sequential_matcher \
		--database_path "$(DB)" \
		--SiftMatching.use_gpu 0 \
		--SequentialMatching.overlap 20 \
		--SequentialMatching.quadratic_overlap 1
	colmap point_triangulator \
		--database_path "$(DB)" \
		--image_path "$(COLMAP_UNDIST)/images" \
		--input_path "$(COLMAP_UNDIST)/sparse/0" \
		--output_path "$(TRI)" \
		--clear_points 1 \
		--Mapper.ba_refine_focal_length 0 \
		--Mapper.ba_refine_principal_point 0 \
		--Mapper.ba_refine_extra_params 0
	cp "$(TRI)/"{cameras.bin,images.bin,points3D.bin} "$(COLMAP_UNDIST)/sparse/0/"
	rm -rf "$(DEPTHS)"
	mkdir -p "$(DEPTHS)"

	conda run --no-capture-output -n depthanything python scripts/run_uint16_invdepth.py \
		--encoder vitl \
		--img-path "$(COLMAP_UNDIST)/images" \
		--checkpoint-path "$(DA2_CKPT)" \
		--outdir "$(DEPTHS)" \
		--reserve-zero
	conda run --no-capture-output -n gaussian_splatting python submodules/gaussian-splatting/utils/make_depth_scale.py \
		--base_dir "$(COLMAP_UNDIST)" \
		--depths_dir "$(DEPTHS)" \
		--model_type bin

splats-depth:
	mkdir -p "$(dir $(GS_DEPTH))"
	conda run --no-capture-output -n gaussian_splatting python submodules/gaussian-splatting/train.py \
		-s "$(COLMAP_UNDIST)" \
		-i images \
		-m "$(GS_DEPTH)" \
		-d "$(DEPTHS)" \
		-r "$(GS_RESOLUTION)" \
		--iterations "$(GS_ITERATIONS)" \
		--densify_until_iter "$(DENSIFY_UNTIL_ITER)" \
		--densification_interval "$(DENSIFICATION_INTERVAL)" \
		--densify_grad_threshold "$(DENSIFY_GRAD_THRESHOLD)" \
		--opacity_reset_interval "$(OPACITY_RESET_INTERVAL)" \
		--percent_dense "$(PERCENT_DENSE)" \
		--test_iterations "$(TEST_ITERATIONS)" \
		--save_iterations "$(GS_ITERATIONS)" \
		--depth_l1_weight_init "$(DEPTH_L1_WEIGHT_INIT)" \
		--depth_l1_weight_final "$(DEPTH_L1_WEIGHT_FINAL)"
	conda run --no-capture-output -n gaussian_splatting python submodules/gaussian-splatting/render.py \
		-m "$(GS_DEPTH)" -s "$(COLMAP_UNDIST)"