// CUDA managed-memory (unified memory) allocator for torch.cuda.memory.CUDAPluggableAllocator.
//
// Used ONLY for the reference dumps / cross-checks whose working set (fp32 weights + fp32 KV cache,
// ~9 GB) exceeds the 8 GB of the RTX 4070 Laptop GPU: managed pages are migrated between host and
// device by the driver, so the very same CUDA kernels run on the very same data (outputs unchanged),
// only slower. Never used for benchmarks.
//
// Prototypes are declared here (no CUDA headers needed); the library is linked against the
// libcudart.so.12 that torch itself loads, so both share one runtime instance.
#include <cstddef>
#include <sys/types.h>

extern "C" {
typedef struct CUstream_st *cudaStream_t;
int cudaMallocManaged(void **devPtr, size_t size, unsigned int flags);
int cudaFree(void *devPtr);

void *managed_malloc(ssize_t size, int device, cudaStream_t stream) {
  void *p = nullptr;
  if (size == 0) size = 1;
  if (cudaMallocManaged(&p, (size_t)size, 1 /* cudaMemAttachGlobal */) != 0) return nullptr;
  return p;
}

void managed_free(void *ptr, ssize_t size, int device, cudaStream_t stream) { cudaFree(ptr); }
}
