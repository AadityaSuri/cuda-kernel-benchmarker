/*
 * Template CUDA Kernel for Benchmarking
 * 
 * This template provides a standardized interface for benchmarking CUDA kernels.
 * Replace the kernel implementation with your own, keeping the wrapper code intact.
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// ============================================================================
// REPLACE THIS SECTION WITH YOUR KERNEL IMPLEMENTATION
// ============================================================================

// Example: Vector addition kernel
__global__ void myKernel(float* a, float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// Kernel configuration
#define BLOCK_SIZE 256
#define N 1048576  // 1M elements

void setupInputData(float* h_a, float* h_b, int n) {
    for (int i = 0; i < n; i++) {
        h_a[i] = (float)rand() / RAND_MAX;
        h_b[i] = (float)rand() / RAND_MAX;
    }
}

void launchKernel(float* d_a, float* d_b, float* d_c, int n) {
    int gridSize = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    myKernel<<<gridSize, BLOCK_SIZE>>>(d_a, d_b, d_c, n);
}

// ============================================================================
// END OF REPLACEABLE SECTION
// ============================================================================

// Benchmarking wrapper code
void checkCudaError(cudaError_t error, const char* msg) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s - %s\n", msg, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}

void warmup(float* d_a, float* d_b, float* d_c, int n) {
    // Warmup runs to stabilize GPU clocks
    for (int i = 0; i < 5; i++) {
        launchKernel(d_a, d_b, d_c, n);
    }
    cudaDeviceSynchronize();
}

void benchmark(float* d_a, float* d_b, float* d_c, int n, int iterations) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    float* times = (float*)malloc(iterations * sizeof(float));
    float totalTime = 0.0f;
    float minTime = 1e9f;
    float maxTime = 0.0f;
    
    printf("Running %d iterations...\n", iterations);
    
    for (int i = 0; i < iterations; i++) {
        cudaEventRecord(start);
        launchKernel(d_a, d_b, d_c, n);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float milliseconds = 0;
        cudaEventElapsedTime(&milliseconds, start, stop);
        
        times[i] = milliseconds;
        totalTime += milliseconds;
        
        if (milliseconds < minTime) minTime = milliseconds;
        if (milliseconds > maxTime) maxTime = milliseconds;
        
        if ((i + 1) % 10 == 0) {
            printf("  Completed %d/%d iterations\n", i + 1, iterations);
        }
    }
    
    float avgTime = totalTime / iterations;
    
    // Calculate standard deviation
    float variance = 0.0f;
    for (int i = 0; i < iterations; i++) {
        float diff = times[i] - avgTime;
        variance += diff * diff;
    }
    float stddev = sqrt(variance / iterations);
    
    printf("\n");
    printf("=================================================================\n");
    printf("BENCHMARK RESULTS\n");
    printf("=================================================================\n");
    printf("Iterations:       %d\n", iterations);
    printf("Average Time:     %.6f ms\n", avgTime);
    printf("Min Time:         %.6f ms\n", minTime);
    printf("Max Time:         %.6f ms\n", maxTime);
    printf("Std Deviation:    %.6f ms\n", stddev);
    printf("Total Time:       %.6f ms\n", totalTime);
    printf("=================================================================\n");
    
    // Calculate performance metrics
    size_t bytes = 3 * n * sizeof(float);  // 2 reads + 1 write
    float bandwidth_gbps = (bytes / (avgTime / 1000.0)) / 1e9;
    printf("Memory Bandwidth: %.2f GB/s\n", bandwidth_gbps);
    printf("=================================================================\n");
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    free(times);
}

int main(int argc, char** argv) {
    int iterations = 100;
    
    if (argc > 1) {
        iterations = atoi(argv[1]);
    }
    
    printf("CUDA Kernel Benchmark\n");
    printf("=================================================================\n");
    
    // Print device info
    int deviceId = 0;
    cudaSetDevice(deviceId);
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, deviceId);
    printf("Device:           %s\n", prop.name);
    printf("Compute Cap:      %d.%d\n", prop.major, prop.minor);
    printf("Global Memory:    %.2f GB\n", prop.totalGlobalMem / 1e9);
    printf("SM Count:         %d\n", prop.multiProcessorCount);
    printf("Max Threads/Block:%d\n", prop.maxThreadsPerBlock);
    printf("=================================================================\n\n");
    
    // Allocate host memory
    size_t size = N * sizeof(float);
    float *h_a, *h_b, *h_c;
    h_a = (float*)malloc(size);
    h_b = (float*)malloc(size);
    h_c = (float*)malloc(size);
    
    // Initialize input data
    srand(time(NULL));
    setupInputData(h_a, h_b, N);
    
    // Allocate device memory
    float *d_a, *d_b, *d_c;
    checkCudaError(cudaMalloc(&d_a, size), "cudaMalloc d_a");
    checkCudaError(cudaMalloc(&d_b, size), "cudaMalloc d_b");
    checkCudaError(cudaMalloc(&d_c, size), "cudaMalloc d_c");
    
    // Copy data to device
    checkCudaError(cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice), "cudaMemcpy H2D a");
    checkCudaError(cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice), "cudaMemcpy H2D b");
    
    // Warmup
    printf("Warming up GPU...\n");
    warmup(d_a, d_b, d_c, N);
    
    // Benchmark
    printf("\n");
    benchmark(d_a, d_b, d_c, N, iterations);
    
    // Copy result back (for verification if needed)
    checkCudaError(cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost), "cudaMemcpy D2H c");
    
    // Verify result (optional - comment out for pure benchmarking)
    bool correct = true;
    for (int i = 0; i < N && correct; i++) {
        float expected = h_a[i] + h_b[i];
        if (fabs(h_c[i] - expected) > 1e-5) {
            correct = false;
            printf("Verification failed at index %d: expected %f, got %f\n", 
                   i, expected, h_c[i]);
        }
    }
    if (correct) {
        printf("\n✓ Result verification: PASSED\n");
    } else {
        printf("\n✗ Result verification: FAILED\n");
    }
    
    // Cleanup
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
    
    return 0;
}
