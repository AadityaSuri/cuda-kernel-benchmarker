# CUDA Kernel Benchmarker

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CUDA](https://img.shields.io/badge/CUDA-11.0%2B-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Python](https://img.shields.io/badge/Python-3.6%2B-3776AB?logo=python)](https://www.python.org/)

A comprehensive automated tool for benchmarking and profiling multiple CUDA kernel implementations. Compare performance, identify bottlenecks, and optimize your GPU code systematically.

![Benchmark Example](https://via.placeholder.com/800x400/1e1e1e/00ff00?text=CUDA+Kernel+Benchmarking)

## ✨ Features

- 🚀 **Automated Pipeline** - Compiles, benchmarks, and profiles kernels automatically
- 📊 **Statistical Analysis** - Detailed timing metrics with 100+ iterations
- 🔍 **Deep Profiling** - Integration with NVIDIA Nsight Compute and Nsight Systems
- 📈 **Visualization** - Generate comparison charts and performance graphs
- 🎯 **Easy to Use** - Just provide `.cu` files and let the tool handle everything
- 📝 **Comprehensive Reports** - Both JSON and human-readable formats

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
- [Usage](#usage)
- [Example](#example)
- [Metrics](#metrics)
- [Project Structure](#project-structure)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/yourusername/cuda-kernel-benchmarker.git
cd cuda-kernel-benchmarker

# Run the example
chmod +x scripts/run_example.sh
./scripts/run_example.sh

# View results
cat benchmark_results/benchmark_report.txt
```

## 📦 Installation

### Prerequisites

- **NVIDIA GPU** with CUDA support (compute capability 7.5+ recommended)
- **NVIDIA CUDA Toolkit** (11.0 or later)
- **NVIDIA Nsight Compute** (`ncu` command)
- **NVIDIA Nsight Systems** (`nsys` command) - optional but recommended
- **Python 3.6+**

### Install CUDA Toolkit

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install nvidia-cuda-toolkit

# Verify installation
nvcc --version
ncu --version
```

### Install Python Dependencies (Optional - for visualization)

```bash
pip install matplotlib numpy
```

## 💻 Usage

### Basic Usage

Compare multiple kernel implementations:

```bash
python cuda_benchmark.py kernel1.cu kernel2.cu kernel3.cu
```

### Advanced Options

```bash
# Specify output directory
python cuda_benchmark.py *.cu --output-dir my_results

# Profile specific kernel function
python cuda_benchmark.py *.cu --kernel-name myKernelFunction

# Generate visualizations
python visualize_benchmarks.py benchmark_results/benchmark_results.json
```

### Creating Your Own Benchmarks

1. Start with the template:
   ```bash
   cp examples/kernel_template.cu my_kernel.cu
   ```

2. Implement your kernel in the designated section

3. Benchmark it:
   ```bash
   python cuda_benchmark.py my_kernel.cu
   ```

## 📊 Example

Let's compare three vector addition implementations:

```bash
python cuda_benchmark.py \
    examples/vector_add_basic.cu \
    examples/vector_add_gridstride.cu \
    examples/vector_add_vectorized.cu \
    --output-dir vector_comparison
```

**Output:**
```
EXECUTION TIME COMPARISON
--------------------------------------------------------------------------------
Kernel                         Avg Time (ms)   Min Time (ms)   Max Time (ms)
--------------------------------------------------------------------------------
vector_add_basic               0.123456        0.120000        0.130000
vector_add_gridstride          0.098765        0.095000        0.105000
vector_add_vectorized          0.087654        0.085000        0.092000  ← 29% faster!
```

Generate visualizations:
```bash
python visualize_benchmarks.py vector_comparison/benchmark_results.json
```

## 📈 Metrics

The tool collects comprehensive performance metrics:

### Execution Metrics
- Average, minimum, and maximum execution time
- Standard deviation for consistency analysis
- Throughput (GB/s)

### Memory Metrics
- DRAM throughput (% of peak)
- Memory efficiency (coalescing)
- L1/L2 cache hit rates

### Compute Metrics
- SM (Streaming Multiprocessor) efficiency
- Achieved occupancy
- Warp execution efficiency
- Instructions per cycle (IPC)

### Bottleneck Analysis
- Memory vs compute bound classification
- Stall reasons
- Resource usage (registers, shared memory)

## 📁 Project Structure

```
cuda-kernel-benchmarker/
├── cuda_benchmark.py          # Main benchmarking tool
├── visualize_benchmarks.py    # Visualization generator
├── README.md                  # This file
├── LICENSE                    # MIT License
├── requirements.txt           # Python dependencies
├── .gitignore                # Git ignore patterns
│
├── examples/                  # Example kernels
│   ├── kernel_template.cu    # Template for new kernels
│   ├── vector_add_basic.cu   # Basic implementation
│   ├── vector_add_gridstride.cu
│   └── vector_add_vectorized.cu
│
├── scripts/                   # Helper scripts
│   └── run_example.sh        # Quick start script
│
├── docs/                      # Documentation
│   └── USER_GUIDE.md         # Comprehensive guide
│
└── tests/                     # Test files
    └── (coming soon)
```

## 📚 Documentation

- **[User Guide](docs/USER_GUIDE.md)** - Comprehensive guide with examples and troubleshooting
- **[Examples](examples/)** - Sample kernel implementations
- **[Scripts](scripts/)** - Helper scripts

## 🎯 Use Cases

- **Algorithm Comparison** - Compare different algorithmic approaches
- **Optimization Validation** - Verify that optimizations improve performance
- **Parameter Tuning** - Test different block sizes and configurations
- **Platform Analysis** - Benchmark across different GPU architectures
- **CI/CD Integration** - Catch performance regressions automatically

## 🔧 Configuration

### Adjust GPU Architecture

Edit `cuda_benchmark.py` to match your GPU:

```python
compile_cmd = [
    "nvcc",
    "-arch=sm_86",  # Change to your compute capability
    # ...
]
```

Common architectures:
- `sm_75`: Turing (RTX 20 series, T4)
- `sm_80`: Ampere (A100)
- `sm_86`: Ampere (RTX 30 series)
- `sm_89`: Ada Lovelace (RTX 40 series)

Check your GPU:
```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Areas for Contribution

- Additional example kernels
- Support for more profiling tools
- Enhanced visualization options
- Test suite development
- Documentation improvements

## 🐛 Troubleshooting

### Common Issues

**Compilation fails:**
```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

**Profiling permission denied:**
```bash
echo 'options nvidia "NVreg_RestrictProfilingToAdminUsers=0"' | \
    sudo tee /etc/modprobe.d/nvidia-profiling.conf
sudo update-initramfs -u
sudo reboot
```

See the [User Guide](docs/USER_GUIDE.md) for more troubleshooting tips.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- NVIDIA for CUDA Toolkit and Nsight tools
- The CUDA programming community for optimization techniques

## 📞 Contact

- **Issues**: [GitHub Issues](https://github.com/yourusername/cuda-kernel-benchmarker/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/cuda-kernel-benchmarker/discussions)

## ⭐ Star History

If you find this tool useful, please consider giving it a star!

---

**Made with ❤️ for the CUDA community**
