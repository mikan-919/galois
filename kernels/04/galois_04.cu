// Galois-04 public frozen CUDA entry unit (`kernels/04/galois_04.cu`).
// Strictly BF16 Tensor Core + FP32 Accumulator (`sm_120`, NO FP8).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" int galois_04_cuda_abi_version(void) {
    return 500;
}
