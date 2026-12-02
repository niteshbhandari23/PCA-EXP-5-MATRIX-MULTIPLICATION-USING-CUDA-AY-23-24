# PCA-EXP-5-MATRIX-MULTIPLICATION-USING-CUDA-AY-23-24
<h3>Name : Nitesh Bhandari K</h3>
<h3>ENTER YOUR REGISTER NO: 212225230101</h3>
<h3>EX. NO: 05</h3>
<h3>DATE: 02.12.2026</h3>
<h1> <align=center> MATRIX MULTIPLICATION USING CUDA </h3>
  Implement Matrix Multiplication using GPU.</h3>

## AIM:
To perform Matrix Multiplication using CUDA and check its performance with nvprof.
## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler
## PROCEDURE:
1.	Define Constants: Define the size of the matrices (SIZE) and the size of the CUDA blocks (BLOCK_SIZE).
2.	Kernel Function: Define a CUDA kernel function matrixMultiply that performs the matrix multiplication.
3.	In the main function, perform the following steps:
4.	Initialize Matrices: Initialize the input matrices ‘a’ and ‘b’ with some values.
5.	Allocate Device Memory: Allocate memory on the GPU for the input matrices ‘a’ and ‘b’, and the output matrix ‘c’.
6.	Copy Matrices to Device: Copy the input matrices from host (CPU) memory to device (GPU) memory.
7.	Set Grid and Block Sizes: Set the grid and block sizes for the CUDA kernel launch.
8.	Start Timer: Start a timer to measure the execution time of the kernel.
9.	Launch Kernel: Launch the matrixMultiply kernel with the appropriate grid and block sizes, and the input and output matrices as arguments.
10.	Copy Result to Host: After the kernel execution, copy the result matrix from device memory to host memory.
11.	Stop Timer: Stop the timer and calculate the elapsed time.
12.	Print Result: Print the result matrix and the elapsed time.
13.	Free Device Memory: Finally, free the device memory that was allocated for the matrices.
## PROGRAM:
```
%%writefile matrix_mul.cu

#include <stdio.h>
#include <cuda.h>
#include <chrono>

#define SIZE 4
#define BLOCK_SIZE 2

using namespace std::chrono;

__global__ void matrixMultiply(int *a, int *b, int *c)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < SIZE && col < SIZE)
    {
        int sum = 0;

        for (int k = 0; k < SIZE; k++)
        {
            sum += a[row * SIZE + k] *
                   b[k * SIZE + col];
        }

        c[row * SIZE + col] = sum;
    }
}

int main()
{
    int a[SIZE * SIZE], b[SIZE * SIZE], c[SIZE * SIZE];

    int *da, *db, *dc;

    // Initialize matrices
    for (int i = 0; i < SIZE * SIZE; i++)
    {
        a[i] = i + 1;
        b[i] = i + 1;
    }

    // Allocate GPU memory
    cudaMalloc((void**)&da, sizeof(int) * SIZE * SIZE);
    cudaMalloc((void**)&db, sizeof(int) * SIZE * SIZE);
    cudaMalloc((void**)&dc, sizeof(int) * SIZE * SIZE);

    // Copy matrices from CPU to GPU
    cudaMemcpy(da, a, sizeof(int) * SIZE * SIZE,
               cudaMemcpyHostToDevice);

    cudaMemcpy(db, b, sizeof(int) * SIZE * SIZE,
               cudaMemcpyHostToDevice);

    // Define grid and block dimensions
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid(2, 2);

    // Create CUDA events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Ensure GPU is ready
    cudaDeviceSynchronize();

    // Start device timer
    cudaEventRecord(start);

    // Start host timer
    auto host_start = high_resolution_clock::now();

    // Execute CUDA kernel
    matrixMultiply<<<grid, block>>>(da, db, dc);

    // Stop device timer
    cudaEventRecord(stop);

    // Wait for GPU execution to complete
    cudaEventSynchronize(stop);

    // Stop host timer
    auto host_end = high_resolution_clock::now();

    // Calculate device execution time
    float device_time = 0;
    cudaEventElapsedTime(&device_time, start, stop);

    // Calculate host execution time
    double host_time =
        duration<double, std::milli>(host_end - host_start).count();

    // Copy result from GPU to CPU
    cudaMemcpy(c, dc, sizeof(int) * SIZE * SIZE,
               cudaMemcpyDeviceToHost);

    // Display result matrix
    printf("Result Matrix C:\n");

    for (int i = 0; i < SIZE; i++)
    {
        for (int j = 0; j < SIZE; j++)
            printf("%6d", c[i * SIZE + j]);

        printf("\n");
    }

    // Display execution times
    printf("\nDevice Execution Time: %f ms\n", device_time);
    printf("Host Execution Time: %f ms\n", host_time);

    // Destroy CUDA events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Free GPU memory
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);

    return 0;
}
```

## OUTPUT:
<img width="1359" height="582" alt="image" src="https://github.com/user-attachments/assets/194646ba-2f09-4965-84a5-db42dd8cc10e" />


## RESULT:
Thus the program has been executed by using CUDA to multiiply two matrices. It is observed that there are variations in host and device elapsed time. Device took 0.104288 time and host took 0.103353 time.
