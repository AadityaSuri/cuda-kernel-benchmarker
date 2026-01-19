# Example CUDA Kernels

This directory contains example CUDA kernel implementations that demonstrate different optimization techniques and serve as templates for creating your own benchmarks.

## Available Examples

### kernel_template.cu
A template for creating benchmark-compatible kernels. This includes:
- Standard benchmarking wrapper code
- CUDA event timing
- Memory allocation and management
- Input data initialization
- Result verification

**Usage:**
```bash
cp kernel_template.cu my_kernel.cu
# Edit my_kernel.cu to implement your algorithm
python ../cuda_benchmark.py my_kernel.cu
```

### Vector Addition Examples

Three implementations of vector addition demonstrating different optimization approaches:

#### 1. vector_add_basic.cu
**Description:** Simple, straightforward implementation
- One thread per element
- Basic indexing: `idx = blockIdx.x * blockDim.x + threadIdx.x`
- Good baseline for comparison

**Key Characteristics:**
- Easy to understand
- Minimal optimizations
- Good for learning CUDA basics

#### 2. vector_add_gridstride.cu
**Description:** Grid-stride loop implementation
- Processes multiple elements per thread
- Better for large arrays
- More flexible grid configuration

**Key Characteristics:**
- Reusable kernel design
- Better scalability
- Reduced grid launch overhead for large problems

**Code Pattern:**
```cuda
int idx = blockIdx.x * blockDim.x + threadIdx.x;
int stride = blockDim.x * gridDim.x;
for (int i = idx; i < n; i += stride) {
    c[i] = a[i] + b[i];
}
```

#### 3. vector_add_vectorized.cu
**Description:** Vectorized loads using float4
- Processes 4 elements at once
- Improved memory coalescing
- Higher memory bandwidth utilization

**Key Characteristics:**
- Better memory access patterns
- 2-4x speedup over basic version
- Demonstrates vectorized memory operations

**Code Pattern:**
```cuda
float4* a4 = (float4*)a;
float4 va = a4[i];
// Process all 4 components
```

## Comparing the Examples

Run all three examples together:
```bash
cd ..
python cuda_benchmark.py \
    examples/vector_add_basic.cu \
    examples/vector_add_gridstride.cu \
    examples/vector_add_vectorized.cu \
    --output-dir vector_comparison
```

View results:
```bash
cat vector_comparison/benchmark_report.txt
```

Generate visualizations:
```bash
python visualize_benchmarks.py vector_comparison/benchmark_results.json
```

## Expected Performance

On most modern GPUs (RTX 30 series, A100, etc.):
- **Basic**: ~120-140 µs (baseline)
- **Grid-stride**: ~95-110 µs (15-20% faster)
- **Vectorized**: ~85-95 µs (25-35% faster)

Note: Actual performance depends on:
- GPU architecture
- Problem size
- Memory clock speed
- System configuration

## Learning Path

1. **Start with basic**: Understand the fundamentals
2. **Study grid-stride**: Learn flexible kernel patterns
3. **Explore vectorized**: Master memory optimization
4. **Create your own**: Apply techniques to your problems

## Optimization Techniques Demonstrated

### Memory Optimization
- ✓ Coalesced memory access
- ✓ Vectorized loads (float4)
- ✓ Reduced memory transactions

### Execution Optimization
- ✓ Grid-stride loops for flexibility
- ✓ Proper grid/block sizing
- ✓ Minimal branch divergence

### Best Practices
- ✓ Input validation
- ✓ Error checking
- ✓ Warmup runs
- ✓ Statistical benchmarking
- ✓ Result verification

## Creating Your Own Examples

### Template Structure

```cuda
// 1. Include headers
#include <cuda_runtime.h>
#include <stdio.h>

// 2. Your kernel
__global__ void myKernel(...) {
    // Your implementation
}

// 3. Constants
#define BLOCK_SIZE 256
#define N 1048576

// 4. Setup function
void setupInputData(...) {
    // Initialize data
}

// 5. Launch function
void launchKernel(...) {
    // Configure and launch
}

// 6. Benchmarking wrapper (from template)
void benchmark(...) { ... }
int main(...) { ... }
```

### Tips for Writing Examples

1. **Keep it focused**: One optimization technique per example
2. **Document clearly**: Explain what and why
3. **Use consistent problem sizes**: For fair comparison
4. **Include verification**: Ensure correctness
5. **Add comments**: Help others learn

## Contributing Examples

We welcome new examples! Please ensure:
- [ ] Follows the template structure
- [ ] Compiles without errors
- [ ] Includes clear documentation
- [ ] Demonstrates a useful technique
- [ ] Has meaningful variable names
- [ ] Includes performance expectations

Submit via pull request to the main repository.

## Additional Resources

- **CUDA Programming Guide**: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- **Best Practices Guide**: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- **Sample Codes**: https://github.com/NVIDIA/cuda-samples

## Questions?

- Check the [User Guide](../docs/USER_GUIDE.md)
- Open an issue on GitHub
- Join CUDA programming forums
