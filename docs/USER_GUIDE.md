# CUDA Kernel Benchmarking Tool - User Guide

## Table of Contents
1. [Overview](#overview)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [Creating Benchmark-Compatible Kernels](#creating-benchmark-compatible-kernels)
5. [Running Benchmarks](#running-benchmarks)
6. [Understanding Results](#understanding-results)
7. [Visualization](#visualization)
8. [Advanced Usage](#advanced-usage)
9. [Optimization Workflow](#optimization-workflow)
10. [Troubleshooting](#troubleshooting)

## Overview

This tool automates the process of benchmarking and profiling multiple CUDA kernel implementations. It provides:

- **Compilation**: Automatic compilation with optimization flags
- **Execution Benchmarking**: Statistical analysis of kernel execution time
- **Profiling**: Integration with NVIDIA Nsight Compute and Nsight Systems
- **Comparison**: Side-by-side comparison of all implementations
- **Visualization**: Charts and graphs for easy interpretation

## Installation

### Step 1: Install CUDA Toolkit

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install nvidia-cuda-toolkit

# Verify installation
nvcc --version
```

### Step 2: Install NVIDIA Profiling Tools

```bash
# Nsight Compute (usually included with CUDA Toolkit)
ncu --version

# Nsight Systems (download from NVIDIA website if not included)
nsys --version
```

### Step 3: Install Python Dependencies

```bash
# For visualization (optional)
pip install matplotlib numpy pandas
```

### Step 4: Verify GPU Setup

```bash
nvidia-smi
```

## Quick Start

### 1. Clone or Download the Tool

```bash
# Navigate to tool directory
cd cuda-benchmark-tool
```

### 2. Run Example Benchmark

```bash
# Make scripts executable
chmod +x run_example.sh

# Run example
./run_example.sh
```

This will benchmark three example vector addition kernels and generate results.

### 3. View Results

```bash
# View summary report
cat example_results/benchmark_report.txt

# View detailed JSON
cat example_results/benchmark_results.json
```

## Creating Benchmark-Compatible Kernels

### Basic Structure

Your CUDA kernel file should follow this template:

```cuda
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// ============================================================================
// YOUR KERNEL IMPLEMENTATION
// ============================================================================

__global__ void myKernel(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Your computation here
        output[idx] = input[idx] * 2.0f;
    }
}

#define BLOCK_SIZE 256
#define N 1048576  // Problem size

void setupInputData(float* h_input, int n) {
    // Initialize your input data
    for (int i = 0; i < n; i++) {
        h_input[i] = (float)rand() / RAND_MAX;
    }
}

void launchKernel(float* d_input, float* d_output, int n) {
    // Configure and launch your kernel
    int gridSize = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    myKernel<<<gridSize, BLOCK_SIZE>>>(d_input, d_output, n);
}

// ============================================================================
// STANDARD BENCHMARK WRAPPER (copy from kernel_template.cu)
// ============================================================================

void checkCudaError(cudaError_t error, const char* msg) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s - %s\n", msg, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}

void warmup(float* d_input, float* d_output, int n) {
    for (int i = 0; i < 5; i++) {
        launchKernel(d_input, d_output, n);
    }
    cudaDeviceSynchronize();
}

void benchmark(float* d_input, float* d_output, int n, int iterations) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    float totalTime = 0.0f;
    float minTime = 1e9f;
    float maxTime = 0.0f;
    
    for (int i = 0; i < iterations; i++) {
        cudaEventRecord(start);
        launchKernel(d_input, d_output, n);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float milliseconds = 0;
        cudaEventElapsedTime(&milliseconds, start, stop);
        
        totalTime += milliseconds;
        if (milliseconds < minTime) minTime = milliseconds;
        if (milliseconds > maxTime) maxTime = milliseconds;
    }
    
    float avgTime = totalTime / iterations;
    
    printf("\nBENCHMARK RESULTS\n");
    printf("=================================================================\n");
    printf("Average Time:     %.6f ms\n", avgTime);
    printf("Min Time:         %.6f ms\n", minTime);
    printf("Max Time:         %.6f ms\n", maxTime);
    printf("=================================================================\n");
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int main(int argc, char** argv) {
    int iterations = 100;
    if (argc > 1) {
        iterations = atoi(argv[1]);
    }
    
    // Allocate and initialize data
    size_t size = N * sizeof(float);
    float *h_input = (float*)malloc(size);
    float *h_output = (float*)malloc(size);
    
    srand(time(NULL));
    setupInputData(h_input, N);
    
    float *d_input, *d_output;
    checkCudaError(cudaMalloc(&d_input, size), "cudaMalloc input");
    checkCudaError(cudaMalloc(&d_output, size), "cudaMalloc output");
    
    checkCudaError(cudaMemcpy(d_input, h_input, size, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    
    warmup(d_input, d_output, N);
    benchmark(d_input, d_output, N, iterations);
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    free(h_input);
    free(h_output);
    
    return 0;
}
```

### Tips for Writing Benchmark-Compatible Kernels

1. **Use consistent problem size**: All kernels should process the same amount of data
2. **Keep I/O consistent**: Same input/output interface across implementations
3. **Include verification**: Add correctness checks (can be disabled for pure benchmarking)
4. **Document optimizations**: Comment on what optimization each kernel implements

## Running Benchmarks

### Basic Command

```bash
python cuda_benchmark.py kernel1.cu kernel2.cu kernel3.cu
```

### Specify Output Directory

```bash
python cuda_benchmark.py *.cu --output-dir my_results
```

### Profile Specific Kernel Function

```bash
python cuda_benchmark.py *.cu --kernel-name vectorAdd
```

### Complete Example

```bash
# Benchmark all vector addition implementations
python cuda_benchmark.py \
    vector_add_basic.cu \
    vector_add_gridstride.cu \
    vector_add_vectorized.cu \
    --output-dir vector_add_comparison \
    --kernel-name vectorAdd

# View results
cat vector_add_comparison/benchmark_report.txt
```

## Understanding Results

### Execution Time Report

```
EXECUTION TIME COMPARISON
--------------------------------------------------------------------------------
Kernel                         Avg Time (ms)   Min Time (ms)   Max Time (ms)
--------------------------------------------------------------------------------
vector_add_basic               0.123456        0.120000        0.130000
vector_add_gridstride          0.098765        0.095000        0.105000
vector_add_vectorized          0.087654        0.085000        0.092000
```

**Interpretation:**
- Lower is better
- Look at both average and min times
- Low standard deviation (max-min) indicates consistent performance

### Nsight Compute Metrics

#### Memory Metrics

```
DRAM Throughput: 85.3%
  - How well you're using available memory bandwidth
  - Target: >80% for memory-bound kernels

Memory Efficiency: 92.1%
  - Percentage of useful memory transactions
  - Target: >90% (indicates good coalescing)

L1 Cache Hit Rate: 45.2%
  - Higher is better for data reuse
  - Low rate suggests streaming pattern
```

#### Compute Metrics

```
SM Efficiency: 76.5%
  - Percentage of time SMs are doing work
  - Target: >70%

Achieved Occupancy: 58.3%
  - Percentage of maximum concurrent warps
  - Sweet spot: 50-70% (diminishing returns after)

Warp Execution Efficiency: 98.7%
  - Percentage of active threads in warps
  - Target: >95% (low suggests branch divergence)
```

### Performance Classification

**Memory-Bound Kernel:**
- DRAM Throughput: >60%
- SM Efficiency: <50%
- Optimization: Focus on memory access patterns

**Compute-Bound Kernel:**
- SM Efficiency: >70%
- DRAM Throughput: <40%
- Optimization: Focus on arithmetic efficiency

**Balanced Kernel:**
- Both metrics in 50-70% range
- Optimization: Address both aspects

## Visualization

### Generate Charts

```bash
python visualize_benchmarks.py benchmark_results/benchmark_results.json
```

This creates:
- `execution_time_comparison.png` - Bar chart of execution times
- `speedup_comparison.png` - Speedup relative to baseline
- `memory_metrics_comparison.png` - Memory performance metrics
- `occupancy_comparison.png` - Compute efficiency metrics

### Interpreting Charts

**Execution Time Chart:**
- Green bar = fastest implementation
- Error bars = performance variance
- Lower is better

**Speedup Chart:**
- First kernel = baseline (1.0x)
- Values >1.0x = faster than baseline
- Values <1.0x = slower than baseline

**Memory Metrics:**
- DRAM Throughput: How much bandwidth used
- Memory Efficiency: How well it's used
- Target: Both above 80%

**Occupancy Chart:**
- Occupancy: Concurrent warp utilization
- SM Throughput: SM usage efficiency
- Sweet spot: 50-70%

## Advanced Usage

### Custom Metrics Collection

Edit `cuda_benchmark.py` to collect specific metrics:

```python
metrics = [
    # Execution metrics
    "sm__cycles_elapsed.avg",
    
    # Memory metrics
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum",
    
    # Compute metrics
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    
    # Add custom metrics here
]
```

Find available metrics:
```bash
ncu --query-metrics
```

### Adjusting GPU Architecture

For different GPU architectures, modify compilation flags:

```python
compile_cmd = [
    "nvcc",
    "-arch=sm_86",  # Change based on your GPU
    # ...
]
```

Common architectures:
- `sm_70`: Volta (V100)
- `sm_75`: Turing (T4, RTX 2080)
- `sm_80`: Ampere (A100)
- `sm_86`: Ampere (RTX 3090)
- `sm_89`: Ada Lovelace (RTX 4090)

Check your GPU:
```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

### Batch Processing

Process multiple kernel sets:

```bash
#!/bin/bash
for algo in matmul reduction scan; do
    python cuda_benchmark.py ${algo}_*.cu --output-dir results_${algo}
done
```

### Integration with CI/CD

```yaml
# .github/workflows/benchmark.yml
name: CUDA Kernel Benchmarks

on: [push, pull_request]

jobs:
  benchmark:
    runs-on: self-hosted  # Requires GPU runner
    steps:
      - uses: actions/checkout@v2
      
      - name: Run Benchmarks
        run: |
          python cuda_benchmark.py kernels/*.cu --output-dir results
          
      - name: Check Performance Regression
        run: |
          python check_regression.py results/benchmark_results.json
          
      - name: Upload Results
        uses: actions/upload-artifact@v2
        with:
          name: benchmark-results
          path: results/
```

## Optimization Workflow

### Step 1: Baseline Implementation

Start with a simple, correct implementation:

```bash
# Create from template
cp kernel_template.cu my_kernel_v1.cu

# Edit to implement your algorithm
vim my_kernel_v1.cu

# Test correctness
nvcc my_kernel_v1.cu -o test && ./test
```

### Step 2: Profile Baseline

```bash
python cuda_benchmark.py my_kernel_v1.cu --output-dir baseline
cat baseline/benchmark_report.txt
```

### Step 3: Identify Bottlenecks

Look at profiling results:
- Low memory efficiency → Focus on memory coalescing
- Low occupancy → Reduce register/shared memory usage
- High warp divergence → Minimize branching

### Step 4: Apply Optimizations

Create optimized version:

```bash
cp my_kernel_v1.cu my_kernel_v2.cu
# Apply targeted optimizations
```

Common optimizations:
- **Memory coalescing**: Align memory accesses
- **Shared memory**: Cache frequently reused data
- **Vectorized loads**: Use float4/float2
- **Loop unrolling**: Reduce loop overhead
- **Occupancy tuning**: Adjust block size

### Step 5: Compare Results

```bash
python cuda_benchmark.py my_kernel_v1.cu my_kernel_v2.cu --output-dir comparison
python visualize_benchmarks.py comparison/benchmark_results.json
```

### Step 6: Iterate

Repeat steps 3-5 until performance goals are met.

### Optimization Checklist

- [ ] Memory accesses are coalesced
- [ ] Shared memory is used for data reuse
- [ ] Occupancy is in sweet spot (50-70%)
- [ ] No warp divergence in critical paths
- [ ] Register usage is reasonable
- [ ] Bank conflicts are avoided
- [ ] Computation is balanced with memory access

## Troubleshooting

### Compilation Fails

```
Error: nvcc not found
```
**Solution**: Add CUDA to PATH:
```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### Profiling Permission Denied

```
Error: Permission denied for profiling
```
**Solution**: Run with elevated privileges or configure permissions:
```bash
# Option 1: Run with sudo
sudo python cuda_benchmark.py kernels/*.cu

# Option 2: Configure user permissions
echo 'options nvidia "NVreg_RestrictProfilingToAdminUsers=0"' | \
    sudo tee /etc/modprobe.d/nvidia-profiling.conf
sudo update-initramfs -u
sudo reboot
```

### Profiling Timeout

```
Error: Profiling timed out
```
**Solution**: Increase timeout in `cuda_benchmark.py`:
```python
result = subprocess.run(
    ncu_cmd,
    timeout=600  # Increase to 10 minutes
)
```

### Missing Metrics

```
Warning: Metric not found
```
**Solution**: Check available metrics for your GPU:
```bash
ncu --query-metrics
```

### Inconsistent Results

**Symptoms**: Large variance in execution times

**Solutions**:
1. Lock GPU clocks:
   ```bash
   sudo nvidia-smi -pm 1
   sudo nvidia-smi -lgc <min>,<max>
   ```

2. Increase iterations:
   ```bash
   python cuda_benchmark.py kernels/*.cu --iterations 200
   ```

3. Close other GPU applications

4. Run warmup iterations (already in template)

### Out of Memory

```
Error: out of memory
```
**Solutions**:
1. Reduce problem size in your kernels
2. Check for memory leaks
3. Adjust block/grid dimensions

## Best Practices

1. **Always verify correctness first** before optimizing
2. **Use consistent test conditions** (closed apps, locked clocks)
3. **Run sufficient iterations** (100+ for statistical significance)
4. **Document changes** between kernel versions
5. **Commit to version control** after each optimization
6. **Compare against industry benchmarks** when available
7. **Profile on target hardware** (laptop GPU != datacenter GPU)

## Getting Help

For issues with:
- **This tool**: Create an issue in the repository
- **CUDA programming**: NVIDIA CUDA forums
- **Nsight tools**: NVIDIA Nsight documentation
- **Performance optimization**: CUDA Best Practices Guide

## References

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)
- [Nsight Systems Documentation](https://docs.nvidia.com/nsight-systems/)
- [GPU Performance Analysis](https://developer.nvidia.com/blog/gpu-performance-analysis/)
