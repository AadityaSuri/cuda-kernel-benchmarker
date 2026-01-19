#!/bin/bash
# Setup script for CUDA Kernel Benchmarker

set -e  # Exit on error

echo "=========================================="
echo "CUDA Kernel Benchmarker - Setup"
echo "=========================================="
echo ""

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check for CUDA
echo "Checking prerequisites..."
echo ""

if ! command -v nvcc &> /dev/null; then
    echo -e "${RED}✗ nvcc not found${NC}"
    echo "  Please install NVIDIA CUDA Toolkit from:"
    echo "  https://developer.nvidia.com/cuda-downloads"
    exit 1
else
    echo -e "${GREEN}✓ nvcc found${NC}"
    nvcc --version | grep "release"
fi

# Check for ncu (Nsight Compute)
if ! command -v ncu &> /dev/null; then
    echo -e "${YELLOW}⚠ ncu (Nsight Compute) not found${NC}"
    echo "  Profiling features will be limited."
    echo "  Install from: https://developer.nvidia.com/nsight-compute"
else
    echo -e "${GREEN}✓ ncu (Nsight Compute) found${NC}"
fi

# Check for nsys (Nsight Systems)
if ! command -v nsys &> /dev/null; then
    echo -e "${YELLOW}⚠ nsys (Nsight Systems) not found${NC}"
    echo "  Timeline profiling will not be available."
    echo "  Install from: https://developer.nvidia.com/nsight-systems"
else
    echo -e "${GREEN}✓ nsys (Nsight Systems) found${NC}"
fi

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}✗ python3 not found${NC}"
    echo "  Please install Python 3.6 or later."
    exit 1
else
    echo -e "${GREEN}✓ python3 found${NC}"
    python3 --version
fi

# Check for nvidia-smi
echo ""
echo "Checking GPU..."
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${RED}✗ nvidia-smi not found${NC}"
    echo "  Cannot detect GPU. Please check NVIDIA driver installation."
    exit 1
else
    echo -e "${GREEN}✓ nvidia-smi found${NC}"
    echo ""
    nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
fi

echo ""
echo "=========================================="
echo "Optional: Install Python visualization dependencies"
echo "=========================================="
echo ""
echo "For chart generation, install: matplotlib, numpy"
echo ""
read -p "Install Python dependencies now? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python3 -m pip install --upgrade pip
    python3 -m pip install matplotlib numpy pandas
    echo -e "${GREEN}✓ Python dependencies installed${NC}"
fi

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Run example: ./scripts/run_example.sh"
echo "  2. Read the guide: cat docs/USER_GUIDE.md"
echo "  3. Try your own kernels: python cuda_benchmark.py your_kernel.cu"
echo ""
echo -e "${GREEN}Happy benchmarking! 🚀${NC}"
