/*
 * Vector Addition - Vectorized Implementation
 * Uses float4 for coalesced memory access
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

__global__ void vectorAddVectorized(float* a, float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Process 4 elements at a time using float4
    int n4 = n / 4;
    float4* a4 = (float4*)a;
    float4* b4 = (float4*)b;
    float4* c4 = (float4*)c;
    
    for (int i = idx; i < n4; i += stride) {
        float4 va = a4[i];
        float4 vb = b4[i];
        float4 vc;
        
        vc.x = va.x + vb.x;
        vc.y = va.y + vb.y;
        vc.z = va.z + vb.z;
        vc.w = va.w + vb.w;
        
        c4[i] = vc;
    }
    
    // Handle remaining elements
    int remaining_start = n4 * 4;
    for (int i = remaining_start + idx; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}

#define BLOCK_SIZE 256
#define N 1048576

void setupInputData(float* h_a, float* h_b, int n) {
    for (int i = 0; i < n; i++) {
        h_a[i] = (float)rand() / RAND_MAX;
        h_b[i] = (float)rand() / RAND_MAX;
    }
}

void launchKernel(float* d_a, float* d_b, float* d_c, int n) {
    int gridSize = min(32, (n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    vectorAddVectorized<<<gridSize, BLOCK_SIZE>>>(d_a, d_b, d_c, n);
}

void checkCudaError(cudaError_t error, const char* msg) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s - %s\n", msg, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}

void warmup(float* d_a, float* d_b, float* d_c, int n) {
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
    }
    
    float avgTime = totalTime / iterations;
    float variance = 0.0f;
    for (int i = 0; i < iterations; i++) {
        float diff = times[i] - avgTime;
        variance += diff * diff;
    }
    float stddev = sqrt(variance / iterations);
    
    printf("\nBENCHMARK RESULTS\n");
    printf("=================================================================\n");
    printf("Average Time:     %.6f ms\n", avgTime);
    printf("Min Time:         %.6f ms\n", minTime);
    printf("Max Time:         %.6f ms\n", maxTime);
    printf("Std Deviation:    %.6f ms\n", stddev);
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
    
    size_t size = N * sizeof(float);
    float *h_a = (float*)malloc(size);
    float *h_b = (float*)malloc(size);
    float *h_c = (float*)malloc(size);
    
    srand(time(NULL));
    setupInputData(h_a, h_b, N);
    
    float *d_a, *d_b, *d_c;
    checkCudaError(cudaMalloc(&d_a, size), "cudaMalloc d_a");
    checkCudaError(cudaMalloc(&d_b, size), "cudaMalloc d_b");
    checkCudaError(cudaMalloc(&d_c, size), "cudaMalloc d_c");
    
    checkCudaError(cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice), "cudaMemcpy a");
    checkCudaError(cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice), "cudaMemcpy b");
    
    warmup(d_a, d_b, d_c, N);
    benchmark(d_a, d_b, d_c, N, iterations);
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
    
    return 0;
}
