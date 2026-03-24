ARG BASE_IMAGE=nvidia/cuda:12.8.0-devel-ubuntu22.04
FROM ${BASE_IMAGE}

ARG TORCH_CUDA_ARCH_LIST=8.9

ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=8 \
    DEBIAN_FRONTEND=noninteractive \
    TZ=Etc/UTC \
    CONDA_DIR=/opt/conda \
    PATH=/opt/conda/bin:$PATH \
    CUDA_HOME=/usr/local/cuda \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    FORCE_CUDA=1 \
    APP_ROOT=/workspace \
    SUBMODULES_ROOT=/workspace/submodules \
    PYTHONPATH=/workspace/submodules/Depth-Anything-V2

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    ca-certificates \
    curl \
    wget \
    git \
    git-lfs \
    ffmpeg \
    build-essential \
    pkg-config \
    ninja-build \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && wget -O /tmp/colmap_3.7-2_amd64.deb \
       https://ubuntu.mirror.root.lu/ubuntu/pool/universe/c/colmap/colmap_3.7-2_amd64.deb \
    && dpkg -i /tmp/colmap_3.7-2_amd64.deb || true \
    && apt-get install -f -y \
    && colmap -h >/dev/null \
    && rm -f /tmp/colmap_3.7-2_amd64.deb \
    && rm -rf /var/lib/apt/lists/*

RUN wget -qO /tmp/miniforge.sh \
      https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
    && bash /tmp/miniforge.sh -b -p "${CONDA_DIR}" \
    && rm -f /tmp/miniforge.sh \
    && conda config --system --set auto_activate_base false \
    && conda clean -afy

SHELL ["/bin/bash", "-lc"]

WORKDIR ${APP_ROOT}
COPY . ${APP_ROOT}

RUN test -f ${SUBMODULES_ROOT}/gaussian-splatting/submodules/diff-gaussian-rasterization/setup.py \
 && test -f ${SUBMODULES_ROOT}/gaussian-splatting/submodules/simple-knn/setup.py \
 && test -f ${SUBMODULES_ROOT}/gaussian-splatting/submodules/fused-ssim/setup.py

WORKDIR ${SUBMODULES_ROOT}/vipe
RUN conda env create -f envs/base.yml \
    && conda run -n vipe python -m pip install -r envs/requirements.txt \
         --extra-index-url https://download.pytorch.org/whl/cu128 \
    && conda run -n vipe python -m pip install --no-build-isolation .

WORKDIR ${SUBMODULES_ROOT}/gaussian-splatting
RUN conda create -y -n gaussian_splatting python=3.10 pip \
    && conda run -n gaussian_splatting python -m pip install --upgrade pip setuptools wheel ninja \
    && conda run -n gaussian_splatting python -m pip install \
         torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
         --index-url https://download.pytorch.org/whl/cu128 \
    && conda run -n gaussian_splatting python -m pip install \
         plyfile tqdm opencv-python joblib \
    && conda run -n gaussian_splatting python -m pip install --no-build-isolation \
         submodules/diff-gaussian-rasterization \
    && conda run -n gaussian_splatting python -m pip install --no-build-isolation \
         submodules/simple-knn \
    && conda run -n gaussian_splatting python -m pip install --no-build-isolation \
         submodules/fused-ssim

WORKDIR ${SUBMODULES_ROOT}/Depth-Anything-V2
RUN conda create -y -n depthanything python=3.10 pip \
    && conda run -n depthanything pip install -r requirements.txt

RUN echo 'source /opt/conda/etc/profile.d/conda.sh' >> /etc/bash.bashrc \
    && conda clean -afy

WORKDIR ${APP_ROOT}
CMD ["/bin/bash"]