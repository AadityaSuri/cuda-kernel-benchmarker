#!/bin/bash
# Quick Start Script for CUDA Kernel Benchmarking Tool

echo "=========================================="
echo "CUDA Kernel Benchmarking Tool - Quick Start"
echo "=========================================="
echo ""

# Check prerequisites
echo "Checking prerequisites..."

if ! command -v nvcc &> /dev/null; then
    echo "❌ nvcc not found. Please install NVIDIA CUDA Toolkit."
    exit 1
fi
echo "✓ nvcc found: $(nvcc --version | grep release)"

if ! command -v ncu &> /dev/null; then
    echo "❌ ncu not found. Please install NVIDIA Nsight Compute."
    exit 1
fi
echo "✓ ncu found"

if ! command -v python3 &> /dev/null; then
    echo "❌ python3 not found. Please install Python 3.6+."
    exit 1
fi
echo "✓ python3 found: $(python3 --version)"

echo ""
echo "=========================================="
echo "Running Example Benchmark"
echo "=========================================="
echo ""

# Make the Python script executable
chmod +x cuda_benchmark.py

# Run benchmark on example kernels
echo "Benchmarking vector addition kernels..."
echo ""

python3 cuda_benchmark.py \
    vector_add_basic.cu \
    vector_add_gridstride.cu \
    vector_add_vectorized.cu \
    --output-dir example_results

echo ""
echo "=========================================="
echo "Benchmark Complete!"
echo "=========================================="
echo ""
echo "Results saved to: example_results/"
echo ""
echo "View results:"
echo "  - Summary: cat example_results/benchmark_report.txt"
echo "  - JSON data: cat example_results/benchmark_results.json"
echo "  - Nsight Systems timeline: nsys-ui example_results/*.qdrep"
echo ""
echo "Next steps:"
echo "  1. Review the benchmark report"
echo "  2. Analyze Nsight Compute metrics"
echo "  3. Modify kernels based on insights"
echo "  4. Re-run benchmark to measure improvements"
echo ""
