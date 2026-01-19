# CUDA Kernel Benchmarker - Quick Reference

## 🚀 Quick Start Commands

```bash
# Setup
./setup.sh

# Run example
./scripts/run_example.sh

# Benchmark your kernels
python cuda_benchmark.py kernel1.cu kernel2.cu kernel3.cu

# Generate visualizations
python visualize_benchmarks.py benchmark_results/benchmark_results.json
```

## 📁 Project Structure

```
cuda-kernel-benchmarker/
├── cuda_benchmark.py           # Main benchmarking tool
├── visualize_benchmarks.py     # Visualization generator
├── setup.sh                    # Setup script
├── README.md                   # Project overview
├── LICENSE                     # MIT License
├── requirements.txt            # Python dependencies
├── CONTRIBUTING.md             # Contribution guidelines
├── CHANGELOG.md                # Version history
├── GITHUB_SETUP.md            # GitHub push instructions
│
├── .github/workflows/
│   └── ci.yml                 # CI/CD configuration
│
├── examples/
│   ├── README.md              # Examples documentation
│   ├── kernel_template.cu     # Template for new kernels
│   ├── vector_add_basic.cu    # Basic implementation
│   ├── vector_add_gridstride.cu
│   └── vector_add_vectorized.cu
│
├── scripts/
│   └── run_example.sh         # Quick start script
│
└── docs/
    └── USER_GUIDE.md          # Comprehensive guide
```

## 🎯 Common Use Cases

### Compare Multiple Implementations
```bash
python cuda_benchmark.py impl1.cu impl2.cu impl3.cu --output-dir comparison
```

### Profile Specific Kernel
```bash
python cuda_benchmark.py kernel.cu --kernel-name myKernel
```

### Batch Process Multiple Sets
```bash
for algo in matmul reduction scan; do
    python cuda_benchmark.py ${algo}_*.cu --output-dir results_${algo}
done
```

## 📊 Output Files

After benchmarking:
```
benchmark_results/
├── benchmark_results.json       # Machine-readable results
├── benchmark_report.txt         # Human-readable report
├── kernel1_ncu.json            # Nsight Compute metrics
├── kernel1_nsys.qdrep          # Nsight Systems timeline
├── execution_time_comparison.png
├── speedup_comparison.png
├── memory_metrics_comparison.png
└── occupancy_comparison.png
```

## 🔑 Key Metrics

### Execution Time
- Average, Min, Max
- Standard Deviation
- Throughput (GB/s)

### Memory
- DRAM Throughput (% of peak)
- Memory Efficiency (coalescing)
- L1/L2 Cache Hit Rates

### Compute
- SM Efficiency
- Achieved Occupancy
- Warp Execution Efficiency

## 🛠️ Creating Your Own Kernels

1. Copy template:
   ```bash
   cp examples/kernel_template.cu my_kernel.cu
   ```

2. Edit the kernel section (keep wrapper code)

3. Benchmark:
   ```bash
   python cuda_benchmark.py my_kernel.cu
   ```

## 📝 Kernel Structure

```cuda
// Your kernel
__global__ void myKernel(...) { /* your code */ }

// Constants
#define BLOCK_SIZE 256
#define N 1048576

// Setup and launch functions
void setupInputData(...) { /* initialize */ }
void launchKernel(...) { /* configure and launch */ }

// Standard wrapper (from template)
void benchmark(...) { /* timing code */ }
int main(...) { /* allocation and cleanup */ }
```

## 🔧 Configuration

### Adjust GPU Architecture
Edit `cuda_benchmark.py`:
```python
"-arch=sm_86",  # Change to your compute capability
```

### Custom Metrics
Edit `cuda_benchmark.py`:
```python
metrics = [
    "sm__cycles_elapsed.avg",
    "your_custom_metric",  # Add here
]
```

Find metrics: `ncu --query-metrics`

## 🐛 Troubleshooting

### Compilation Error
```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### Profiling Permission Denied
```bash
echo 'options nvidia "NVreg_RestrictProfilingToAdminUsers=0"' | \
    sudo tee /etc/modprobe.d/nvidia-profiling.conf
sudo update-initramfs -u
sudo reboot
```

### Lock GPU Clocks (for consistent results)
```bash
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc MIN,MAX
```

## 📚 Documentation

- **README.md** - Overview and quick start
- **docs/USER_GUIDE.md** - Comprehensive guide
- **examples/README.md** - Example documentation
- **CONTRIBUTING.md** - How to contribute
- **GITHUB_SETUP.md** - Push to GitHub instructions

## 🚀 Pushing to GitHub

```bash
# Initialize
git init
git add .
git commit -m "Initial commit"

# Create on GitHub (replace YOUR_USERNAME)
git remote add origin https://github.com/YOUR_USERNAME/cuda-kernel-benchmarker.git
git branch -M main
git push -u origin main

# Or use GitHub CLI
gh repo create cuda-kernel-benchmarker --public --source=. --remote=origin
```

See `GITHUB_SETUP.md` for detailed instructions.

## 💡 Tips

1. **Always verify correctness** before optimizing
2. **Run warmup iterations** (included in template)
3. **Use consistent test conditions**
4. **Lock GPU clocks** for reproducibility
5. **Document your changes** between versions
6. **Compare against baselines**

## 🎓 Learning Resources

- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Nsight Compute Docs](https://docs.nvidia.com/nsight-compute/)
- [Nsight Systems Docs](https://docs.nvidia.com/nsight-systems/)

## 📞 Getting Help

- Open an issue on GitHub
- Check docs/USER_GUIDE.md
- NVIDIA CUDA forums
- CUDA tag on Stack Overflow

## ✅ Prerequisites Checklist

- [ ] NVIDIA GPU with CUDA support
- [ ] CUDA Toolkit (11.0+)
- [ ] Nsight Compute (`ncu`)
- [ ] Nsight Systems (`nsys`) - optional
- [ ] Python 3.6+
- [ ] Git (for version control)

## 🎉 Success Indicators

Your benchmark is working if you see:
- ✓ All kernels compile successfully
- ✓ Timing results are consistent (low std dev)
- ✓ Nsight metrics are collected
- ✓ Visualizations generate correctly
- ✓ Results make sense (faster kernels have lower times)

---

**For detailed information, see README.md and docs/USER_GUIDE.md**
