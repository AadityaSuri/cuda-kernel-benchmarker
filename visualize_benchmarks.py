#!/usr/bin/env python3
"""
Visualization module for CUDA kernel benchmark results.
Generates comparison charts and performance analysis plots.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Any


class BenchmarkVisualizer:
    def __init__(self, results_file: str):
        self.results_file = Path(results_file)
        with open(self.results_file, 'r') as f:
            self.results = json.load(f)
        
        self.output_dir = self.results_file.parent
        
    def plot_execution_times(self):
        """Create bar chart comparing execution times."""
        kernel_names = []
        avg_times = []
        std_devs = []
        
        for result in self.results:
            if not result.get('compiled', False):
                continue
            
            name = Path(result['kernel_file']).stem
            kernel_names.append(name)
            
            timing = result.get('timing', {})
            avg = timing.get('avg_time_ms', 0)
            # Calculate std from min/max if not available
            min_t = timing.get('min_time_ms', avg)
            max_t = timing.get('max_time_ms', avg)
            std = (max_t - min_t) / 4  # Rough estimate
            
            avg_times.append(avg)
            std_devs.append(std)
        
        if not kernel_names:
            print("No data to visualize")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(kernel_names))
        bars = ax.bar(x, avg_times, yerr=std_devs, capsize=5, 
                     color='steelblue', alpha=0.8, edgecolor='black')
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, avg_times)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.4f}ms',
                   ha='center', va='bottom', fontsize=10)
        
        ax.set_xlabel('Kernel Implementation', fontsize=12, fontweight='bold')
        ax.set_ylabel('Execution Time (ms)', fontsize=12, fontweight='bold')
        ax.set_title('CUDA Kernel Execution Time Comparison', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(kernel_names, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        # Highlight fastest kernel
        if avg_times:
            min_idx = np.argmin(avg_times)
            bars[min_idx].set_color('lightgreen')
            bars[min_idx].set_edgecolor('darkgreen')
            bars[min_idx].set_linewidth(2)
        
        plt.tight_layout()
        output_file = self.output_dir / 'execution_time_comparison.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved execution time chart to {output_file}")
        plt.close()
    
    def plot_speedup(self):
        """Create speedup chart relative to baseline (first kernel)."""
        kernel_names = []
        avg_times = []
        
        for result in self.results:
            if not result.get('compiled', False):
                continue
            
            name = Path(result['kernel_file']).stem
            kernel_names.append(name)
            
            timing = result.get('timing', {})
            avg = timing.get('avg_time_ms', 0)
            avg_times.append(avg)
        
        if len(kernel_names) < 2:
            print("Need at least 2 kernels to calculate speedup")
            return
        
        baseline = avg_times[0]
        speedups = [baseline / t if t > 0 else 0 for t in avg_times]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(kernel_names))
        colors = ['gray'] + ['steelblue'] * (len(kernel_names) - 1)
        bars = ax.bar(x, speedups, color=colors, alpha=0.8, edgecolor='black')
        
        # Add speedup labels
        for i, (bar, val) in enumerate(zip(bars, speedups)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.2f}x',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Highlight best speedup
        if len(speedups) > 1:
            max_idx = np.argmax(speedups[1:]) + 1  # Skip baseline
            bars[max_idx].set_color('lightgreen')
            bars[max_idx].set_edgecolor('darkgreen')
            bars[max_idx].set_linewidth(2)
        
        ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, 
                  label='Baseline', alpha=0.7)
        
        ax.set_xlabel('Kernel Implementation', fontsize=12, fontweight='bold')
        ax.set_ylabel('Speedup (relative to baseline)', fontsize=12, fontweight='bold')
        ax.set_title(f'Speedup Comparison (Baseline: {kernel_names[0]})', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(kernel_names, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        ax.legend()
        
        plt.tight_layout()
        output_file = self.output_dir / 'speedup_comparison.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved speedup chart to {output_file}")
        plt.close()
    
    def plot_memory_metrics(self):
        """Create chart comparing memory-related metrics."""
        kernel_names = []
        dram_throughput = []
        memory_efficiency = []
        
        for result in self.results:
            if not result.get('compiled', False):
                continue
            
            name = Path(result['kernel_file']).stem
            kernel_names.append(name)
            
            ncu = result.get('ncu_metrics', {})
            dram = ncu.get('dram__throughput.avg.pct_of_peak_sustained_elapsed', 0)
            mem_eff = ncu.get('gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed', 0)
            
            dram_throughput.append(dram)
            memory_efficiency.append(mem_eff)
        
        if not kernel_names or all(x == 0 for x in dram_throughput):
            print("No memory metrics available")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(kernel_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, dram_throughput, width, label='DRAM Throughput',
                      color='coral', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width/2, memory_efficiency, width, label='Memory Efficiency',
                      color='skyblue', alpha=0.8, edgecolor='black')
        
        ax.set_xlabel('Kernel Implementation', fontsize=12, fontweight='bold')
        ax.set_ylabel('Percentage of Peak (%)', fontsize=12, fontweight='bold')
        ax.set_title('Memory Performance Metrics', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(kernel_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 100])
        
        plt.tight_layout()
        output_file = self.output_dir / 'memory_metrics_comparison.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved memory metrics chart to {output_file}")
        plt.close()
    
    def plot_occupancy(self):
        """Create chart comparing occupancy metrics."""
        kernel_names = []
        occupancy = []
        warp_efficiency = []
        
        for result in self.results:
            if not result.get('compiled', False):
                continue
            
            name = Path(result['kernel_file']).stem
            kernel_names.append(name)
            
            ncu = result.get('ncu_metrics', {})
            occ = ncu.get('sm__warps_active.avg.pct_of_peak_sustained_active', 0)
            warp_eff = ncu.get('sm__throughput.avg.pct_of_peak_sustained_elapsed', 0)
            
            occupancy.append(occ)
            warp_efficiency.append(warp_eff)
        
        if not kernel_names or all(x == 0 for x in occupancy):
            print("No occupancy metrics available")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(kernel_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, occupancy, width, label='Occupancy',
                      color='mediumpurple', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width/2, warp_efficiency, width, label='SM Throughput',
                      color='lightseagreen', alpha=0.8, edgecolor='black')
        
        ax.set_xlabel('Kernel Implementation', fontsize=12, fontweight='bold')
        ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
        ax.set_title('Compute Efficiency Metrics', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(kernel_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 100])
        
        plt.tight_layout()
        output_file = self.output_dir / 'occupancy_comparison.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved occupancy chart to {output_file}")
        plt.close()
    
    def create_dashboard(self):
        """Create a comprehensive dashboard with all metrics."""
        print("\nGenerating visualization dashboard...")
        
        self.plot_execution_times()
        self.plot_speedup()
        self.plot_memory_metrics()
        self.plot_occupancy()
        
        print(f"\n✓ Dashboard complete! Charts saved to {self.output_dir}/")


def main():
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python visualize_benchmarks.py <benchmark_results.json>")
        sys.exit(1)
    
    results_file = sys.argv[1]
    
    try:
        visualizer = BenchmarkVisualizer(results_file)
        visualizer.create_dashboard()
    except FileNotFoundError:
        print(f"Error: Results file not found: {results_file}")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON in results file: {results_file}")
        sys.exit(1)
    except ImportError as e:
        print(f"Error: Missing required module: {e}")
        print("Install with: pip install matplotlib numpy")
        sys.exit(1)


if __name__ == "__main__":
    main()
