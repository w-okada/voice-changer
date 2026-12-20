# source this: build / runtime environment of the TensorRT tools (TensorRT-RTX 1.7.1 for CUDA 12.9 + CUDA 12.9 redist).
# Defaults: both unpacked under <project>/sdk (nothing is installed system-wide).  Set TENSORRT_RTX_ROOT and CUDA_PATH
# to use other locations.
RVCN_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RVCN_ROOT=$(cd "$RVCN_DIR/../../.." && pwd)
export TENSORRT_RTX_ROOT=${TENSORRT_RTX_ROOT:-$RVCN_ROOT/sdk/trt-cu129/TensorRT-RTX-1.7.1.116}
export CUDA_PATH=${CUDA_PATH:-$RVCN_ROOT/sdk/cuda-12.9}
export LD_LIBRARY_PATH=$TENSORRT_RTX_ROOT/lib:$CUDA_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
