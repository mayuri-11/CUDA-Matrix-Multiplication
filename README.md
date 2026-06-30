# CUDA Matrix Multiplication

A CUDA-based implementation of matrix multiplication that demonstrates GPU parallel programming concepts using NVIDIA CUDA. The project includes a basic CUDA implementation, an optimized shared memory version, and a CPU implementation for comparison and learning.

---

## Architecture

<p align="center">
  <img src="docs/architecture.png" alt="CUDA Matrix Multiplication Workflow" width="900"/>
</p>

### Workflow

1. Initialize input matrices on the Host (CPU).
2. Allocate memory on the GPU using `cudaMalloc()`.
3. Transfer matrices from CPU to GPU using `cudaMemcpy()`.
4. Launch the CUDA kernel for parallel matrix multiplication.
5. Each GPU thread computes one element of the output matrix.
6. Copy the result matrix back to the CPU.
7. Free allocated GPU memory.

---

## Features

- CPU Matrix Multiplication
- Basic CUDA Matrix Multiplication
- Shared Memory Optimized CUDA Implementation
- Parallel Matrix Computation
- Thread and Block Indexing
- CUDA Memory Management
- Host-to-Device and Device-to-Host Data Transfer
- CUDA Synchronization using `__syncthreads()`

---

## Project Structure

```text
CUDA-Matrix-Multiplication/
│
├── src/
│   ├── cpu_matrix_mul.cpp
│   ├── matrix_mul.cu
│   └── matrix_mul_shared.cu
│
├── docs/
│   └── architecture.png
│
├── README.md
├── Makefile
├── LICENSE
└── .gitignore
```

---

## CUDA Concepts Used

- CUDA Kernels
- Thread Hierarchy
- Thread Blocks
- Grid Configuration
- Global Memory
- Shared Memory
- `cudaMalloc()`
- `cudaMemcpy()`
- `cudaFree()`
- `__global__`
- `__shared__`
- `__syncthreads()`

---

## Source Files

| File | Description |
|------|-------------|
| `cpu_matrix_mul.cpp` | Sequential CPU implementation of matrix multiplication. |
| `matrix_mul.cu` | Basic CUDA implementation using global memory. |
| `matrix_mul_shared.cu` | Optimized CUDA implementation using shared memory (tiling). |

---

## Technologies Used

- C++
- NVIDIA CUDA
- CUDA Runtime API
- Visual Studio Code
- Git & GitHub

---

## Learning Outcomes

Through this project, I gained practical understanding of:

- GPU programming with CUDA
- Parallel execution using threads and thread blocks
- CUDA memory hierarchy
- Shared memory optimization
- Host and Device memory management
- Kernel design and execution

---

## Future Improvements

- Tensor Core implementation
- WMMA API support
- cuBLAS performance comparison
- CUDA Events for execution time measurement
- Performance benchmarking on different matrix sizes
- Multi-GPU implementation
- Unified Memory implementation
- Stream-based asynchronous execution

---

## Author

**Mayuri Umaretiya**

B.Tech Computer Science Engineering  
Passionate about GPU Programming, High-Performance Computing, AI, and Software Engineering.

---

## License

This project is licensed under the MIT License.
