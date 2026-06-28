#!/bin/bash
# Build OpenCV 4.10.0 with CUDA support for Jetson Nano (JetPack 4.6.x, L4T R32.7.x)
#
# Prerequisites already on this system:
#   - CUDA 10.2 at /usr/local/cuda-10.2
#   - cuDNN 8.2.1 (libcudnn8-dev installed)
#   - nvcc at /usr/local/cuda-10.2/bin/nvcc
#   - Python 3.6 venv at /home/user/new_project
#
# Runtime: ~3-4 hours on Jetson Nano. Run in a tmux/screen session.
# After completion: restart detector.service, verify GR3D_FREQ > 0 in tegrastats.

set -euo pipefail

OPENCV_VERSION="4.10.0"
VENV="/home/user/new_project"
BUILD_DIR="/tmp/opencv_build"
CUDA_ARCH="5.3"  # Jetson Nano Maxwell GPU

export PATH="/usr/local/cuda-10.2/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-10.2/lib64:${LD_LIBRARY_PATH:-}"

echo "=== Installing build dependencies ==="
sudo apt-get update -q
sudo apt-get install -y \
    build-essential cmake git pkg-config \
    libjpeg-dev libpng-dev libtiff-dev \
    libavcodec-dev libavformat-dev libswscale-dev \
    libv4l-dev libxvidcore-dev libx264-dev \
    libgtk-3-dev libatlas-base-dev gfortran \
    python3-dev

echo "=== Removing pip-installed OpenCV ==="
"$VENV/bin/pip" uninstall -y opencv-python opencv-contrib-python opencv-python-headless 2>/dev/null || true

echo "=== Downloading OpenCV $OPENCV_VERSION source ==="
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

if [ ! -d "opencv" ]; then
    git clone --branch "$OPENCV_VERSION" --depth 1 https://github.com/opencv/opencv.git
fi
if [ ! -d "opencv_contrib" ]; then
    git clone --branch "$OPENCV_VERSION" --depth 1 https://github.com/opencv/opencv_contrib.git
fi

echo "=== Configuring build ==="
mkdir -p opencv/build && cd opencv/build

cmake \
    -D CMAKE_BUILD_TYPE=RELEASE \
    -D CMAKE_INSTALL_PREFIX="$VENV" \
    -D OPENCV_EXTRA_MODULES_PATH="$BUILD_DIR/opencv_contrib/modules" \
    -D PYTHON3_EXECUTABLE="$VENV/bin/python3" \
    -D PYTHON3_INCLUDE_DIR="$($VENV/bin/python3 -c 'from distutils.sysconfig import get_python_inc; print(get_python_inc())')" \
    -D PYTHON3_PACKAGES_PATH="$($VENV/bin/python3 -c 'import site; print(site.getsitepackages()[0])')" \
    -D WITH_CUDA=ON \
    -D WITH_CUDNN=ON \
    -D OPENCV_DNN_CUDA=ON \
    -D CUDA_ARCH_BIN="$CUDA_ARCH" \
    -D CUDA_ARCH_PTX="" \
    -D CUDA_FAST_MATH=ON \
    -D WITH_CUBLAS=ON \
    -D CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-10.2 \
    -D CUDNN_INCLUDE_DIR=/usr/include \
    -D CUDNN_LIBRARY=/usr/lib/aarch64-linux-gnu/libcudnn.so \
    -D WITH_GSTREAMER=ON \
    -D WITH_FFMPEG=ON \
    -D WITH_V4L=ON \
    -D WITH_OPENGL=ON \
    -D BUILD_opencv_python3=ON \
    -D BUILD_opencv_python2=OFF \
    -D BUILD_EXAMPLES=OFF \
    -D BUILD_TESTS=OFF \
    -D BUILD_PERF_TESTS=OFF \
    -D INSTALL_PYTHON_EXAMPLES=OFF \
    -D OPENCV_GENERATE_PKGCONFIG=ON \
    ..

echo "=== Building (this takes ~3-4 hours) ==="
# Use swap to avoid OOM on 4GB Nano during link phase
sudo fallocate -l 4G /swapfile_build 2>/dev/null || true
sudo chmod 600 /swapfile_build 2>/dev/null || true
sudo mkswap /swapfile_build 2>/dev/null || true
sudo swapon /swapfile_build 2>/dev/null || true

make -j$(nproc)

echo "=== Installing ==="
make install

sudo swapoff /swapfile_build 2>/dev/null || true
sudo rm -f /swapfile_build

echo "=== Verifying ==="
"$VENV/bin/python3" -c "
import cv2
print('OpenCV version:', cv2.__version__)
count = cv2.cuda.getCudaEnabledDeviceCount()
print('CUDA devices:', count)
if count > 0:
    print('SUCCESS: GPU backend available')
else:
    print('WARNING: CUDA still not available - check cmake output for errors')
"

echo "=== Done. Restart detector: sudo systemctl restart detector.service ==="
