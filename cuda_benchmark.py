#!/usr/bin/env python3
"""
CUDA Kernel Benchmarking and Profiling Tool

This tool automatically compiles, runs, and profiles multiple CUDA kernel implementations
that perform the same computation, providing detailed performance metrics for comparison.
"""

import subprocess
import json
import os
import sys
import argparse
import re
from pathlib import Path
from typing import List, Dict, Any
import tempfile


class CUDAKernelBenchmark:
    def __init__(self, output_dir: str = "benchmark_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = []
        
    def compile_kernel(self, cu_file: Path, output_binary: Path) -> bool:
        """Compile a CUDA kernel file."""
        print(f"Compiling {cu_file.name}...")
        
        compile_cmd = [
            "nvcc",
            str(cu_file),
            "-o", str(output_binary),
            "-O3",
            "--generate-line-info",  # For profiling
            "-arch=sm_75",  # Adjust based on your GPU
            "-std=c++14"
        ]
        
        try:
            result = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                check=True
            )
            print(f"✓ Successfully compiled {cu_file.name}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"✗ Compilation failed for {cu_file.name}")
            print(f"Error: {e.stderr}")
            return False
    
    def profile_with_nsight_compute(self, binary: Path, kernel_name: str = None) -> Dict[str, Any]:
        """Profile using NVIDIA Nsight Compute."""
        print(f"Profiling {binary.name} with Nsight Compute...")
        
        output_file = self.output_dir / f"{binary.stem}_ncu.json"
        
        # Key metrics to collect
        metrics = [
            "sm__cycles_elapsed.avg",
            "sm__cycles_elapsed.avg.per_second",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
            "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
            "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
            "launch__occupancy_limit_warps",
            "launch__occupancy_limit_blocks",
            "launch__waves_per_multiprocessor",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
        ]
        
        ncu_cmd = [
            "ncu",
            "--target-processes", "all",
            "--metrics", ",".join(metrics),
            "--csv",
            str(binary)
        ]
        
        if kernel_name:
            ncu_cmd.extend(["--kernel-name", kernel_name])
        
        try:
            result = subprocess.run(
                ncu_cmd,
                capture_output=True,
                text=True,
                timeout=300
            )
            
            # Parse CSV output
            metrics_dict = self._parse_ncu_csv(result.stdout)
            
            with open(output_file, 'w') as f:
                json.dump(metrics_dict, f, indent=2)
            
            print(f"✓ Profiling complete for {binary.name}")
            return metrics_dict
            
        except subprocess.TimeoutExpired:
            print(f"✗ Profiling timed out for {binary.name}")
            return {}
        except Exception as e:
            print(f"✗ Profiling failed for {binary.name}: {e}")
            return {}
    
    def _parse_ncu_csv(self, csv_output: str) -> Dict[str, Any]:
        """Parse Nsight Compute CSV output."""
        lines = csv_output.strip().split('\n')
        
        metrics = {}
        for line in lines:
            if line.startswith('"ID"') or not line.strip():
                continue
            
            parts = [p.strip('"') for p in line.split(',')]
            if len(parts) >= 2:
                metric_name = parts[0]
                metric_value = parts[1] if len(parts) > 1 else ""
                
                # Try to convert to number
                try:
                    if '.' in metric_value:
                        metrics[metric_name] = float(metric_value)
                    else:
                        metrics[metric_name] = int(metric_value)
                except ValueError:
                    metrics[metric_name] = metric_value
        
        return metrics
    
    def profile_with_nsight_systems(self, binary: Path) -> Dict[str, Any]:
        """Profile using NVIDIA Nsight Systems for timeline analysis."""
        print(f"Profiling {binary.name} with Nsight Systems...")
        
        output_file = self.output_dir / f"{binary.stem}_nsys.qdrep"
        
        nsys_cmd = [
            "nsys", "profile",
            "--stats=true",
            "--output", str(output_file),
            str(binary)
        ]
        
        try:
            result = subprocess.run(
                nsys_cmd,
                capture_output=True,
                text=True,
                timeout=300
            )
            
            # Parse statistics from output
            stats = self._parse_nsys_output(result.stdout + result.stderr)
            
            print(f"✓ System profiling complete for {binary.name}")
            return stats
            
        except subprocess.TimeoutExpired:
            print(f"✗ System profiling timed out for {binary.name}")
            return {}
        except Exception as e:
            print(f"✗ System profiling failed for {binary.name}: {e}")
            return {}
    
    def _parse_nsys_output(self, output: str) -> Dict[str, Any]:
        """Parse Nsight Systems text output."""
        stats = {}
        
        # Extract kernel execution times
        kernel_time_pattern = r'(\w+)\s+\((\d+)\)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)'
        matches = re.findall(kernel_time_pattern, output)
        
        if matches:
            stats['kernels'] = []
            for match in matches:
                stats['kernels'].append({
                    'name': match[0],
                    'calls': int(match[1]),
                    'total_time_ms': float(match[2]),
                    'avg_time_ms': float(match[3]),
                    'min_time_ms': float(match[4]) if len(match) > 4 else 0
                })
        
        return stats
    
    def benchmark_execution_time(self, binary: Path, iterations: int = 100) -> Dict[str, float]:
        """Benchmark raw execution time using CUDA events in the binary."""
        print(f"Benchmarking execution time for {binary.name} ({iterations} iterations)...")
        
        try:
            result = subprocess.run(
                [str(binary), str(iterations)],
                capture_output=True,
                text=True,
                timeout=300
            )
            
            # Parse timing output (assumes binary prints timing info)
            timing = self._parse_timing_output(result.stdout)
            
            print(f"✓ Benchmark complete for {binary.name}")
            return timing
            
        except subprocess.TimeoutExpired:
            print(f"✗ Benchmark timed out for {binary.name}")
            return {}
        except Exception as e:
            print(f"✗ Benchmark failed for {binary.name}: {e}")
            return {}
    
    def _parse_timing_output(self, output: str) -> Dict[str, float]:
        """Parse timing information from binary output."""
        timing = {}
        
        # Look for common timing patterns
        patterns = {
            'avg_time_ms': r'Average.*?:\s*(\d+\.?\d*)\s*ms',
            'min_time_ms': r'Min.*?:\s*(\d+\.?\d*)\s*ms',
            'max_time_ms': r'Max.*?:\s*(\d+\.?\d*)\s*ms',
            'total_time_ms': r'Total.*?:\s*(\d+\.?\d*)\s*ms',
        }
        
        for key, pattern in patterns.items():
            match = re.search(pattern, output, re.IGNORECASE)
            if match:
                timing[key] = float(match.group(1))
        
        return timing
    
    def benchmark_kernel(self, cu_file: Path, kernel_name: str = None) -> Dict[str, Any]:
        """Complete benchmark of a single kernel file."""
        result = {
            'kernel_file': str(cu_file),
            'kernel_name': kernel_name or cu_file.stem,
            'compiled': False,
            'timing': {},
            'ncu_metrics': {},
            'nsys_metrics': {}
        }
        
        # Compile
        binary = self.output_dir / f"{cu_file.stem}_bin"
        if not self.compile_kernel(cu_file, binary):
            return result
        
        result['compiled'] = True
        
        # Benchmark execution time
        result['timing'] = self.benchmark_execution_time(binary)
        
        # Profile with Nsight Compute
        result['ncu_metrics'] = self.profile_with_nsight_compute(binary, kernel_name)
        
        # Profile with Nsight Systems
        result['nsys_metrics'] = self.profile_with_nsight_systems(binary)
        
        # Cleanup binary
        if binary.exists():
            binary.unlink()
        
        return result
    
    def benchmark_all(self, kernel_files: List[Path], kernel_name: str = None):
        """Benchmark all kernel files."""
        print(f"\n{'='*60}")
        print(f"CUDA Kernel Benchmarking Tool")
        print(f"{'='*60}\n")
        
        for cu_file in kernel_files:
            print(f"\nProcessing: {cu_file.name}")
            print("-" * 60)
            
            result = self.benchmark_kernel(cu_file, kernel_name)
            self.results.append(result)
        
        # Save results
        self.save_results()
        
        # Generate comparison report
        self.generate_report()
    
    def save_results(self):
        """Save all results to JSON file."""
        output_file = self.output_dir / "benchmark_results.json"
        
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n✓ Results saved to {output_file}")
    
    def generate_report(self):
        """Generate a human-readable comparison report."""
        report_file = self.output_dir / "benchmark_report.txt"
        
        with open(report_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("CUDA KERNEL BENCHMARK REPORT\n")
            f.write("="*80 + "\n\n")
            
            # Summary table
            f.write("EXECUTION TIME COMPARISON\n")
            f.write("-"*80 + "\n")
            f.write(f"{'Kernel':<30} {'Avg Time (ms)':<15} {'Min Time (ms)':<15} {'Max Time (ms)':<15}\n")
            f.write("-"*80 + "\n")
            
            for result in self.results:
                if not result['compiled']:
                    continue
                
                name = Path(result['kernel_file']).stem
                timing = result.get('timing', {})
                avg = timing.get('avg_time_ms', 'N/A')
                min_t = timing.get('min_time_ms', 'N/A')
                max_t = timing.get('max_time_ms', 'N/A')
                
                f.write(f"{name:<30} {str(avg):<15} {str(min_t):<15} {str(max_t):<15}\n")
            
            f.write("\n\n")
            
            # Detailed metrics for each kernel
            for result in self.results:
                if not result['compiled']:
                    continue
                
                f.write("="*80 + "\n")
                f.write(f"KERNEL: {Path(result['kernel_file']).stem}\n")
                f.write("="*80 + "\n\n")
                
                # NCU Metrics
                if result['ncu_metrics']:
                    f.write("Nsight Compute Metrics:\n")
                    f.write("-"*40 + "\n")
                    for metric, value in result['ncu_metrics'].items():
                        f.write(f"  {metric}: {value}\n")
                    f.write("\n")
                
                # Nsys Metrics
                if result['nsys_metrics']:
                    f.write("Nsight Systems Metrics:\n")
                    f.write("-"*40 + "\n")
                    for metric, value in result['nsys_metrics'].items():
                        f.write(f"  {metric}: {value}\n")
                    f.write("\n")
                
                f.write("\n")
        
        print(f"✓ Report saved to {report_file}")


def main():
    parser = argparse.ArgumentParser(
        description="CUDA Kernel Benchmarking and Profiling Tool"
    )
    parser.add_argument(
        "kernel_files",
        nargs="+",
        type=Path,
        help="CUDA kernel files (.cu) to benchmark"
    )
    parser.add_argument(
        "--kernel-name",
        help="Specific kernel function name to profile"
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_results",
        help="Output directory for results (default: benchmark_results)"
    )
    
    args = parser.parse_args()
    
    # Verify files exist
    for f in args.kernel_files:
        if not f.exists():
            print(f"Error: File not found: {f}")
            sys.exit(1)
        if f.suffix != ".cu":
            print(f"Warning: {f} doesn't have .cu extension")
    
    # Run benchmark
    benchmark = CUDAKernelBenchmark(output_dir=args.output_dir)
    benchmark.benchmark_all(args.kernel_files, args.kernel_name)
    
    print("\n" + "="*60)
    print("Benchmarking complete!")
    print(f"Results available in: {args.output_dir}/")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
