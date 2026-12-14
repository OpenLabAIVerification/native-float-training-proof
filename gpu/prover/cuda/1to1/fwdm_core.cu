// Forward module (fwdmod) harness entries: arena scrub and the layer-end read.
#include <cuda_runtime.h>
#include <stddef.h>

extern "C" int zkml_1to1_fwdm_memset(void* p, int v, size_t bytes, cudaStream_t s) {
    (void)cudaGetLastError();
    if (cudaMemsetAsync(p, v, bytes, s) != cudaSuccess) return (int)cudaGetLastError();
    return (int)cudaGetLastError();
}

// One D2H of a small region (refusal words, scalar words) and the sync that
// makes it readable. The only sync of a layer call.
extern "C" int zkml_1to1_fwdm_read(void* host, const void* dev, size_t bytes, cudaStream_t s) {
    (void)cudaGetLastError();
    if (cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, s) != cudaSuccess) return (int)cudaGetLastError();
    if (cudaStreamSynchronize(s) != cudaSuccess) return (int)cudaGetLastError();
    return (int)cudaGetLastError();
}

// Free and total device bytes (the ForwardRun memory guard).
extern "C" int zkml_1to1_fwdm_mem_free(size_t* free_b, size_t* total_b) {
    (void)cudaGetLastError();
    if (cudaMemGetInfo(free_b, total_b) != cudaSuccess) return (int)cudaGetLastError();
    return (int)cudaGetLastError();
}

// Events and one pinned slot for the split layer-end read (finish_enqueue,
// finish_read): the copy is queued on the stream, an event follows it, and the
// host (or another stream) waits on the event only.
extern "C" int zkml_1to1_fwdm_pin_alloc(void** p, size_t bytes) {
    (void)cudaGetLastError();
    if (cudaHostAlloc(p, bytes, cudaHostAllocDefault) != cudaSuccess) return (int)cudaGetLastError();
    return (int)cudaGetLastError();
}
extern "C" int zkml_1to1_fwdm_pin_free(void* p) {
    (void)cudaGetLastError();
    if (cudaFreeHost(p) != cudaSuccess) return (int)cudaGetLastError();
    return (int)cudaGetLastError();
}
extern "C" int zkml_1to1_fwdm_d2h_async(void* host, const void* dev, size_t bytes, cudaStream_t s) {
    (void)cudaGetLastError();
    if (cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, s) != cudaSuccess) return (int)cudaGetLastError();
    return (int)cudaGetLastError();
}
extern "C" int zkml_1to1_fwdm_event_create(void** ev) {
    (void)cudaGetLastError();
    cudaEvent_t e;
    if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) return (int)cudaGetLastError();
    *ev = (void*)e;
    return (int)cudaGetLastError();
}
extern "C" int zkml_1to1_fwdm_event_record(void* ev, cudaStream_t s) {
    (void)cudaGetLastError();
    if (cudaEventRecord((cudaEvent_t)ev, s) != cudaSuccess) return (int)cudaGetLastError();
    return (int)cudaGetLastError();
}
// Host waits for the event.
extern "C" int zkml_1to1_fwdm_event_sync(void* ev) {
    (void)cudaGetLastError();
    if (cudaEventSynchronize((cudaEvent_t)ev) != cudaSuccess) return (int)cudaGetLastError();
    return (int)cudaGetLastError();
}
// Stream `s` waits for the event (cudaStreamWaitEvent), no host block.
extern "C" int zkml_1to1_fwdm_event_wait(cudaStream_t s, void* ev) {
    (void)cudaGetLastError();
    if (cudaStreamWaitEvent(s, (cudaEvent_t)ev, 0) != cudaSuccess) return (int)cudaGetLastError();
    return (int)cudaGetLastError();
}
extern "C" int zkml_1to1_fwdm_event_destroy(void* ev) {
    (void)cudaGetLastError();
    if (cudaEventDestroy((cudaEvent_t)ev) != cudaSuccess) return (int)cudaGetLastError();
    return (int)cudaGetLastError();
}

// Host <-> region copies for tests and the weight upload (pageable host memory).
extern "C" int zkml_1to1_fwdm_write(void* dev, const void* host, size_t bytes, cudaStream_t s) {
    (void)cudaGetLastError();
    if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) return (int)cudaGetLastError();
    if (cudaStreamSynchronize(s) != cudaSuccess) return (int)cudaGetLastError();
    return (int)cudaGetLastError();
}
