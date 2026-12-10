#!/bin/bash
# Build the pyuipc wheel (IPC cloth for genesis_fold_tshirt) into .cache/wheels, for GPUs the PyPI wheel has no
# kernels for (it covers sm_75, 80, 86, 89 and 120). ARCHS defaults to the compute capabilities of this machine's GPUs.
set -euo pipefail

UIPC_TAG=${UIPC_TAG:-v0.0.30}
VCPKG_TAG=${VCPKG_TAG:-2025.07.25}
ARCHS=${ARCHS:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d . | sort -u | sed 's/$/-real/' | paste -sd';')}
PYTHON=${PYTHON:-3.12}
TOOLS=${TOOLS:-$(cd "$(dirname "$0")/.." && pwd)/.cache/toolchains}
WORK=${WORK:-$TOOLS/libuipc-$UIPC_TAG}
OUT=${OUT:-$(dirname $TOOLS)/wheels}
UV=${UV:-$(command -v uv || echo $HOME/.local/bin/uv)}
CUDA=$TOOLS/cuda12.8

mkdir -p $TOOLS $OUT
cd $TOOLS

if [ ! -x bin/micromamba ]; then
  curl -sL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
fi

if [ ! -x $CUDA/bin/nvcc ]; then
  MAMBA_ROOT_PREFIX=$TOOLS/mamba ./bin/micromamba create -y -p $CUDA \
    -c nvidia/label/cuda-12.8.1 -c conda-forge cuda-toolkit
fi

if [ ! -x vcpkg/vcpkg ]; then
  [ -d vcpkg ] || git clone https://github.com/microsoft/vcpkg
  git -C vcpkg checkout -q $VCPKG_TAG
  ./vcpkg/bootstrap-vcpkg.sh -disableMetrics
fi

if [ ! -d $WORK/src ]; then
  mkdir -p $WORK
  git clone --depth 1 --branch $UIPC_TAG --recurse-submodules https://github.com/spiriMirror/libuipc $WORK/src
fi

export VCPKG_ROOT=$TOOLS/vcpkg
export CMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake
export CUDACXX=$CUDA/bin/nvcc CUDAHOSTCXX=/usr/bin/g++ CUDAToolkit_ROOT=$CUDA
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export CMAKE_BUILD_PARALLEL_LEVEL=${JOBS:-$(nproc)} VCPKG_MAX_CONCURRENCY=${JOBS:-$(nproc)}

cd $WORK/src
$UV build --wheel --python $PYTHON -o $WORK/dist \
  -C build-dir=$WORK/build \
  -C "cmake.define.UIPC_CUDA_ARCHITECTURES=$ARCHS" \
  -C cmake.define.CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -C cmake.define.CUDAToolkit_ROOT=$CUDA

WHL=$(ls -t $WORK/dist/pyuipc-*.whl | head -1)
SO=$(mktemp -d)
unzip -q -o $WHL 'uipc/_native/libuipc_backend_cuda.so' -d $SO
$CUDA/bin/cuobjdump --list-elf $SO/uipc/_native/libuipc_backend_cuda.so | grep -o 'sm_[0-9]*' | sort -u
rm -rf $SO
cp $WHL $OUT/
echo "built $OUT/$(basename $WHL)"
