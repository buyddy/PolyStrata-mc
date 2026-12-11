/* macuda_compat.c - Additional CUDA Runtime, CUDA Driver (VMM through the shim), and cuBLAS
 * entry points needed by PolyStrata on macOS x86_64 via intel-mac-cuda (macuda).
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include "tinynv.h"
#include "tinycudart_vmm.h"

#undef cudaStreamCreate
#undef cudaStreamCreateWithPriority
#undef cudaEventCreate
#undef cudaEventElapsedTime
#undef cudaMemcpy2D
#undef cudaMemcpyToSymbol
#undef cudaMemcpyFromSymbol
#undef cudaGetSymbolAddress
#undef cudaMemcpyBatchAsync
#undef cudaPointerGetAttributes
#undef cudaGraphInstantiateWithFlags
#undef cudaGraphUpload
#undef cudaStreamGetCaptureInfo
#undef cudaLaunchHostFunc
#undef cudaOccupancyMaxActiveBlocksPerMultiprocessor
#undef cudaOccupancyMaxActiveClusters
#undef cudaGetDriverEntryPoint
#undef cudaGetDriverEntryPointByVersion
#undef cudaInitDevice

extern int tinycudart_host_owns(const void *p);
extern int tinycudart_device_owns(const void *p);
extern int tinycudart_host_mapped(const void *p);
extern tinynv_device_t tinycudart_device(void);
extern int tinycudart_current_device(void);
extern int tinycudart_lookup_var(const void *hostVar, tinynv_module_t *mod_out,
                                 const char **name_out, size_t *size_out);
extern void tinycudart_set_error(int e);

/* --- Streams & Events --- */
cudaError_t cudaStreamCreate(cudaStream_t *pStream) {
  return cudaStreamCreateWithFlags(pStream, 0);
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t *pStream, unsigned int flags, int priority) {
  (void)priority;
  return cudaStreamCreateWithFlags(pStream, flags);
}

cudaError_t cudaDeviceGetStreamPriorityRange(int *leastPriority, int *greatestPriority) {
  if (leastPriority) *leastPriority = 0;
  if (greatestPriority) *greatestPriority = 0;
  tinycudart_set_error(cudaSuccess);
  return cudaSuccess;
}

cudaError_t cudaEventCreate(cudaEvent_t *event) {
  return cudaEventCreateWithFlags(event, 0);
}

cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end) {
  (void)start;
  (void)end;
  if (!ms) {
    tinycudart_set_error(cudaErrorInvalidValue);
    return cudaErrorInvalidValue;
  }
  *ms = 0.0f;
  tinycudart_set_error(cudaSuccess);
  return cudaSuccess;
}

/* --- Device & Version --- */
cudaError_t cudaDriverGetVersion(int *driverVersion) {
  if (!driverVersion) {
    tinycudart_set_error(cudaErrorInvalidValue);
    return cudaErrorInvalidValue;
  }
  *driverVersion = CUDART_VERSION;
  tinycudart_set_error(cudaSuccess);
  return cudaSuccess;
}

cudaError_t cudaInitDevice(int device, unsigned int deviceFlags, unsigned int flags) {
  (void)deviceFlags;
  (void)flags;
  return cudaSetDevice(device);
}

cudaError_t cudaDeviceDisablePeerAccess(int peerDevice) {
  (void)peerDevice;
  tinycudart_set_error(cudaErrorPeerAccessNotEnabled);
  return cudaErrorPeerAccessNotEnabled;
}

cudaError_t cudaDeviceGetP2PAttribute(int *value, enum cudaDeviceP2PAttr attr, int srcDevice, int dstDevice) {
  (void)attr;
  (void)srcDevice;
  (void)dstDevice;
  if (value) *value = 0;
  tinycudart_set_error(cudaErrorNotSupported);
  return cudaErrorNotSupported;
}

cudaError_t cudaMemcpyPeer(void *dst, int dstDevice, const void *src, int srcDevice, size_t count) {
  return cudaMemcpyPeerAsync(dst, dstDevice, src, srcDevice, count, NULL);
}

/* --- Memory & Symbols --- */
cudaError_t cudaMemcpy2D(void *dst, size_t dpitch, const void *src, size_t spitch,
                         size_t width, size_t height, enum cudaMemcpyKind kind) {
  cudaError_t e = cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, NULL);
  if (e != cudaSuccess) return e;
  return cudaDeviceSynchronize();
}

cudaError_t cudaMemcpyBatchAsync(void *const *dsts, const void *const *srcs, const size_t *sizes,
                                 size_t count, struct cudaMemcpyAttributes *attrs, size_t *attrsIdxs,
                                 size_t numAttrs, cudaStream_t stream) {
  (void)attrs;
  (void)attrsIdxs;
  (void)numAttrs;
  for (size_t i = 0; i < count; ++i) {
    cudaError_t e = cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDefault, stream);
    if (e != cudaSuccess) return e;
  }
  tinycudart_set_error(cudaSuccess);
  return cudaSuccess;
}

cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes *attributes, const void *ptr) {
  if (!attributes) {
    tinycudart_set_error(cudaErrorInvalidValue);
    return cudaErrorInvalidValue;
  }
  memset(attributes, 0, sizeof(*attributes));
  if (!ptr) {
    attributes->type = cudaMemoryTypeUnregistered;
    tinycudart_set_error(cudaSuccess);
    return cudaSuccess;
  }
  if (tinycudart_host_owns(ptr)) {
    attributes->type = cudaMemoryTypeHost;
    attributes->device = 0;
    attributes->hostPointer = (void *)ptr;
  } else if (!tinycudart_device_owns(ptr) && tinycudart_host_mapped(ptr)) {
    // pageable host memory (malloc, posix_memalign, a mapped file): not the card's. Calling it device memory sent
    // a host address to the copy engine as a GPU one (copy2() on macuda), an mmu fault.
    attributes->type = cudaMemoryTypeUnregistered;
    attributes->device = -2;
    attributes->hostPointer = (void *)ptr;
  } else {
    attributes->type = cudaMemoryTypeDevice;
    attributes->device = 0;
    attributes->devicePointer = (void *)ptr;
  }
  tinycudart_set_error(cudaSuccess);
  return cudaSuccess;
}

static cudaError_t resolve_symbol(const void *symbol, tinynv_devptr_t *va_out, size_t *sz_out) {
  tinynv_module_t mod = NULL;
  const char *name = NULL;
  size_t sz = 0;
  if (tinycudart_lookup_var(symbol, &mod, &name, &sz) != 0) {
    tinycudart_set_error(cudaErrorInvalidSymbol);
    return cudaErrorInvalidSymbol;
  }
  tinynv_devptr_t va = 0;
  size_t got_sz = 0;
  if (tinynv_get_global(mod, name, &va, &got_sz) != TINYNV_OK) {
    tinycudart_set_error(cudaErrorInvalidSymbol);
    return cudaErrorInvalidSymbol;
  }
  *va_out = va;
  if (sz_out) *sz_out = got_sz ? got_sz : sz;
  return cudaSuccess;
}

cudaError_t cudaGetSymbolAddress(void **devPtr, const void *symbol) {
  if (!devPtr) {
    tinycudart_set_error(cudaErrorInvalidValue);
    return cudaErrorInvalidValue;
  }
  tinynv_devptr_t va = 0;
  cudaError_t e = resolve_symbol(symbol, &va, NULL);
  if (e == cudaSuccess) *devPtr = (void *)(uintptr_t)va;
  return e;
}

cudaError_t cudaMemcpyToSymbol(const void *symbol, const void *src, size_t count, size_t offset,
                               enum cudaMemcpyKind kind) {
  tinynv_devptr_t va = 0;
  size_t sz = 0;
  cudaError_t e = resolve_symbol(symbol, &va, &sz);
  if (e != cudaSuccess) return e;
  if (offset + count > sz) {
    tinycudart_set_error(cudaErrorInvalidValue);
    return cudaErrorInvalidValue;
  }
  return cudaMemcpy((void *)(uintptr_t)(va + offset), src, count, kind);
}

cudaError_t cudaMemcpyFromSymbol(void *dst, const void *symbol, size_t count, size_t offset,
                                 enum cudaMemcpyKind kind) {
  tinynv_devptr_t va = 0;
  size_t sz = 0;
  cudaError_t e = resolve_symbol(symbol, &va, &sz);
  if (e != cudaSuccess) return e;
  if (offset + count > sz) {
    tinycudart_set_error(cudaErrorInvalidValue);
    return cudaErrorInvalidValue;
  }
  return cudaMemcpy(dst, (const void *)(uintptr_t)(va + offset), count, kind);
}

/* --- Graphs, Host Callbacks, Occupancy --- */
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags) {
  return cudaGraphInstantiate(pGraphExec, graph, flags);
}

cudaError_t cudaGraphUpload(cudaGraphExec_t graphExec, cudaStream_t stream) {
  (void)graphExec;
  (void)stream;
  tinycudart_set_error(cudaSuccess);
  return cudaSuccess;
}

cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream,
                                     enum cudaStreamCaptureStatus *captureStatus_out,
                                     unsigned long long *id_out,
                                     cudaGraph_t *graph_out,
                                     const cudaGraphNode_t **dependencies_out,
                                     const cudaGraphEdgeData **edgeData_out,
                                     size_t *numDependencies_out) {
  enum cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(stream, &st);
  if (captureStatus_out) *captureStatus_out = st;
  if (id_out) *id_out = 0;
  if (graph_out) *graph_out = NULL;
  if (dependencies_out) *dependencies_out = NULL;
  if (edgeData_out) *edgeData_out = NULL;
  if (numDependencies_out) *numDependencies_out = 0;
  tinycudart_set_error(cudaSuccess);
  return cudaSuccess;
}

cudaError_t cudaStreamGetCaptureInfo_v3(cudaStream_t stream,
                                        enum cudaStreamCaptureStatus *captureStatus_out,
                                        unsigned long long *id_out,
                                        cudaGraph_t *graph_out,
                                        const cudaGraphNode_t **dependencies_out,
                                        const cudaGraphEdgeData **edgeData_out,
                                        size_t *numDependencies_out) {
  return cudaStreamGetCaptureInfo(stream, captureStatus_out, id_out, graph_out,
                                  dependencies_out, edgeData_out, numDependencies_out);
}

cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void *userData) {
  if (!fn) {
    tinycudart_set_error(cudaErrorInvalidValue);
    return cudaErrorInvalidValue;
  }
  cudaError_t e = cudaStreamSynchronize(stream);
  if (e != cudaSuccess) return e;
  fn(userData);
  tinycudart_set_error(cudaSuccess);
  return cudaSuccess;
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, const void *func,
                                                          int blockSize, size_t dynamicSMemSize) {
  return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, func, blockSize, dynamicSMemSize, 0);
}

cudaError_t cudaOccupancyMaxActiveClusters(int *numClusters, const void *func,
                                           const cudaLaunchConfig_t *launchConfig) {
  (void)func;
  (void)launchConfig;
  if (numClusters) *numClusters = 0;
  tinycudart_set_error(cudaErrorNotSupported);
  return cudaErrorNotSupported;
}

/* --- CUDA Driver API: the few entry points the engine resolves through cudaGetDriverEntryPoint ---
 * Virtual memory management (cuMem*) goes to the shim's tinycudart_vmm_*, which needs a firmware server with VMM
 * (tinygpu-fw-server 1.5.0+). Without one, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED reads 0 and the
 * engine keeps its path without VMM, as before; TINYCUDART_VMM=0 forces that path. Shareable handles (export and
 * import between processes) are not offered. */
static void *driver_entry(const char *symbol);

static cudaError_t entry_point(const char *symbol, void **funcPtr, enum cudaDriverEntryPointQueryResult *driverStatus) {
  void *p = symbol ? driver_entry(symbol) : NULL;
  if (funcPtr) *funcPtr = p;
  if (driverStatus) *driverStatus = p ? cudaDriverEntryPointSuccess : cudaDriverEntryPointSymbolNotFound;
  if (!funcPtr) {
    tinycudart_set_error(cudaErrorInvalidValue);
    return cudaErrorInvalidValue;
  }
  /* a symbol this layer does not offer fails as it always has here, so a caller that checks only the return value
   * never takes a null function */
  tinycudart_set_error(p ? cudaSuccess : cudaErrorNotSupported);
  return p ? cudaSuccess : cudaErrorNotSupported;
}

cudaError_t cudaGetDriverEntryPoint(const char *symbol, void **funcPtr, unsigned long long flags,
                                    enum cudaDriverEntryPointQueryResult *driverStatus) {
  (void)flags;
  return entry_point(symbol, funcPtr, driverStatus);
}

cudaError_t cudaGetDriverEntryPointByVersion(const char *symbol, void **funcPtr, unsigned int cudaVersion,
                                             unsigned long long flags,
                                             enum cudaDriverEntryPointQueryResult *driverStatus) {
  (void)cudaVersion;
  (void)flags;
  return entry_point(symbol, funcPtr, driverStatus);
}

CUresult CUDAAPI cuDeviceGet(CUdevice *device, int ordinal) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || ordinal < 0 || ordinal >= count) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  if (device) *device = (CUdevice)ordinal;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev) {
  if (!pi) return CUDA_ERROR_INVALID_VALUE;
  if (attrib == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) {
    *pi = tinycudart_vmm_supported((int)dev) ? 1 : 0;
    return CUDA_SUCCESS;
  }
  *pi = 0;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuGetErrorString(CUresult error, const char **pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  switch (error) {
    case CUDA_SUCCESS: *pStr = "no error"; break;
    case CUDA_ERROR_NOT_SUPPORTED: *pStr = "operation not supported (macuda)"; break;
    case CUDA_ERROR_INVALID_DEVICE: *pStr = "invalid device"; break;
    case CUDA_ERROR_INVALID_VALUE: *pStr = "invalid argument"; break;
    case CUDA_ERROR_OUT_OF_MEMORY: *pStr = "out of memory"; break;
    default: *pStr = "macuda driver error"; break;
  }
  return CUDA_SUCCESS;
}

static CUresult vmm_result(int rc) {
  switch (rc) {
    case TINYCUDART_VMM_OK: return CUDA_SUCCESS;
    case TINYCUDART_VMM_INVALID: return CUDA_ERROR_INVALID_VALUE;
    case TINYCUDART_VMM_NOMEM: return CUDA_ERROR_OUT_OF_MEMORY;
    case TINYCUDART_VMM_UNSUPPORTED: return CUDA_ERROR_NOT_SUPPORTED;
    default: return CUDA_ERROR_UNKNOWN;
  }
}

/* where a cuMemCreate allocation lives: 0 the card (id = its ordinal), 1 pinned host memory the card maps, -1 refused */
static int vmm_location(const CUmemAllocationProp *prop, int *ord) {
  if (!prop || prop->type != CU_MEM_ALLOCATION_TYPE_PINNED) return -1;
  switch (prop->location.type) {
    case CU_MEM_LOCATION_TYPE_DEVICE:
      *ord = prop->location.id;
      return 0;
    case CU_MEM_LOCATION_TYPE_HOST:
    case CU_MEM_LOCATION_TYPE_HOST_NUMA:
    case CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT:
      *ord = tinycudart_current_device();
      return 1;
    default:
      return -1;
  }
}

CUresult CUDAAPI cuMemGetAllocationGranularity(size_t *granularity, const CUmemAllocationProp *prop,
                                               CUmemAllocationGranularity_flags option) {
  (void)option;   /* minimum and recommended are the same: the 2 MiB large page */
  int ord = 0;
  if (!granularity || vmm_location(prop, &ord) < 0) return CUDA_ERROR_INVALID_VALUE;
  if (!tinycudart_vmm_supported(ord)) {
    *granularity = 0;
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  *granularity = tinycudart_vmm_granularity();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAddressReserve(CUdeviceptr *ptr, size_t size, size_t alignment, CUdeviceptr addr,
                                     unsigned long long flags) {
  (void)addr;   /* a hint CUDA may ignore */
  if (!ptr || flags) return CUDA_ERROR_INVALID_VALUE;
  uint64_t va = 0;
  CUresult r = vmm_result(tinycudart_vmm_reserve(&va, size, alignment));
  *ptr = r == CUDA_SUCCESS ? (CUdeviceptr)va : 0;
  return r;
}

CUresult CUDAAPI cuMemAddressFree(CUdeviceptr ptr, size_t size) {
  return vmm_result(tinycudart_vmm_free((uint64_t)ptr, size));
}

CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size,
                             const CUmemAllocationProp *prop, unsigned long long flags) {
  int ord = 0;
  if (!handle || flags) return CUDA_ERROR_INVALID_VALUE;
  *handle = 0;
  const int host = vmm_location(prop, &ord);
  if (host < 0) return CUDA_ERROR_INVALID_VALUE;
  if (prop->requestedHandleTypes != CU_MEM_HANDLE_TYPE_NONE) return CUDA_ERROR_NOT_SUPPORTED;
  void *h = NULL;
  CUresult r = vmm_result(tinycudart_vmm_create(&h, size, host, ord));
  if (r == CUDA_SUCCESS) *handle = (CUmemGenericAllocationHandle)(uintptr_t)h;
  return r;
}

CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle handle) {
  return vmm_result(tinycudart_vmm_release((void *)(uintptr_t)handle));
}

CUresult CUDAAPI cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                          CUmemGenericAllocationHandle handle, unsigned long long flags) {
  if (flags) return CUDA_ERROR_INVALID_VALUE;
  return vmm_result(tinycudart_vmm_map((uint64_t)ptr, size, offset, (void *)(uintptr_t)handle));
}

CUresult CUDAAPI cuMemUnmap(CUdeviceptr ptr, size_t size) {
  return vmm_result(tinycudart_vmm_unmap((uint64_t)ptr, size));
}

/* The card maps everything read-write the moment cuMemMap returns, so access is only checked: read-write for the
 * card that owns the range. Read-only, none, and access for another card are refused rather than pretended. */
CUresult CUDAAPI cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc *desc, size_t count) {
  if (!desc || count == 0) return CUDA_ERROR_INVALID_VALUE;
  const int ord = tinycudart_current_device();
  for (size_t i = 0; i < count; i++) {
    if (desc[i].location.type != CU_MEM_LOCATION_TYPE_DEVICE) return CUDA_ERROR_INVALID_VALUE;
    if (desc[i].location.id != ord || desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
      return CUDA_ERROR_NOT_SUPPORTED;
  }
  return vmm_result(tinycudart_vmm_access((uint64_t)ptr, size));
}

static void *driver_entry(const char *symbol) {
  static const struct { const char *name; void *fn; } table[] = {
    {"cuDeviceGet", (void *)cuDeviceGet},
    {"cuDeviceGetAttribute", (void *)cuDeviceGetAttribute},
    {"cuGetErrorString", (void *)cuGetErrorString},
    {"cuMemGetAllocationGranularity", (void *)cuMemGetAllocationGranularity},
    {"cuMemAddressReserve", (void *)cuMemAddressReserve},
    {"cuMemAddressFree", (void *)cuMemAddressFree},
    {"cuMemCreate", (void *)cuMemCreate},
    {"cuMemRelease", (void *)cuMemRelease},
    {"cuMemMap", (void *)cuMemMap},
    {"cuMemUnmap", (void *)cuMemUnmap},
    {"cuMemSetAccess", (void *)cuMemSetAccess},
  };
  for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++)
    if (strcmp(table[i].name, symbol) == 0) return table[i].fn;
  return NULL;
}
