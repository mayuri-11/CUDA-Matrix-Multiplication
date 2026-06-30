#include <iostream>
#include <cuda_runtime.h>

#define N 512
#define TILE_WIDTH 16

__global__ void matrixMulShared(int *A, int *B, int *C)
{
    __shared__ int tileA[TILE_WIDTH][TILE_WIDTH];
    __shared__ int tileB[TILE_WIDTH][TILE_WIDTH];

    int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
    int col = blockIdx.x * TILE_WIDTH + threadIdx.x;

    int sum = 0;

    for(int t = 0; t < (N + TILE_WIDTH - 1)/TILE_WIDTH; t++)
    {
        if(row < N && (t * TILE_WIDTH + threadIdx.x) < N)
            tileA[threadIdx.y][threadIdx.x] =
                A[row * N + t * TILE_WIDTH + threadIdx.x];
        else
            tileA[threadIdx.y][threadIdx.x] = 0;

        if(col < N && (t * TILE_WIDTH + threadIdx.y) < N)
            tileB[threadIdx.y][threadIdx.x] =
                B[(t * TILE_WIDTH + threadIdx.y) * N + col];
        else
            tileB[threadIdx.y][threadIdx.x] = 0;

        __syncthreads();

        for(int k = 0; k < TILE_WIDTH; k++)
        {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if(row < N && col < N)
        C[row * N + col] = sum;
}

int main()
{
    int size = N * N * sizeof(int);

    int *h_A = new int[N * N];
    int *h_B = new int[N * N];
    int *h_C = new int[N * N];

    for(int i = 0; i < N * N; i++)
    {
        h_A[i] = 1;
        h_B[i] = 2;
    }

    int *d_A, *d_B, *d_C;

    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_C, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    dim3 threads(TILE_WIDTH, TILE_WIDTH);
    dim3 blocks((N + TILE_WIDTH - 1)/TILE_WIDTH,
                (N + TILE_WIDTH - 1)/TILE_WIDTH);

    matrixMulShared<<<blocks, threads>>>(d_A, d_B, d_C);

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    std::cout << "Shared Memory CUDA Matrix Multiplication Completed\n";
    std::cout << "Sample Output C[0] = " << h_C[0] << std::endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    return 0;
}