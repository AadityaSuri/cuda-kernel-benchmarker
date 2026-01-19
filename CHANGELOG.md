# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-01-19

### Added
- Initial release of CUDA Kernel Benchmarker
- Automated compilation of multiple CUDA kernels
- Execution time benchmarking with statistical analysis
- Integration with NVIDIA Nsight Compute for detailed profiling
- Integration with NVIDIA Nsight Systems for timeline analysis
- Visualization module for generating comparison charts
- Three example vector addition kernels (basic, grid-stride, vectorized)
- Kernel template for easy creation of benchmark-compatible kernels
- Comprehensive documentation (README, User Guide)
- MIT License
- GitHub Actions CI workflow

### Features
- Execution metrics: average, min, max, standard deviation
- Memory metrics: DRAM throughput, memory efficiency, cache hit rates
- Compute metrics: SM efficiency, occupancy, warp efficiency
- JSON export for machine-readable results
- Human-readable text reports
- Chart generation: execution time, speedup, memory metrics, occupancy

### Documentation
- README with quick start guide
- Comprehensive User Guide with examples
- Contributing guidelines
- Example kernels with comments
- Troubleshooting section

## [Unreleased]

### Planned
- Automated test suite
- Support for more profiling tools
- Windows compatibility improvements
- ROCm/HIP support for AMD GPUs
- Performance regression detection
- Historical benchmark comparison
- Web-based dashboard for results
- Docker container for reproducible benchmarks
