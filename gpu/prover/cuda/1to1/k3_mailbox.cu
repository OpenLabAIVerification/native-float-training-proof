// K3 mailbox: mapped pinned host words the round
// kernels post to, and the stream query the host spin uses.
#include <cuda_runtime.h>
#include <string.h>
#include "k3.cuh"

// words u64 of cudaHostAllocMapped memory (not write-combined: the host reads
// it), zeroed; *dev is the device alias.
extern "C" int zkml_1to1_k3_mailbox_alloc(size_t words, uint64_t** host, uint64_t** dev) {
    (void)cudaGetLastError();
    if (host == nullptr || dev == nullptr || words == 0) return -1;
    *host = nullptr;
    *dev = nullptr;
    void* h = nullptr;
    cudaError_t e = cudaHostAlloc(&h, words * sizeof(uint64_t), cudaHostAllocMapped);
    if (e != cudaSuccess || h == nullptr) { (void)cudaGetLastError(); return e != cudaSuccess ? (int)e : -2; }
    memset(h, 0, words * sizeof(uint64_t));
    void* d = nullptr;
    e = cudaHostGetDevicePointer(&d, h, 0);
    if (e != cudaSuccess || d == nullptr) {
        (void)cudaGetLastError();
        cudaFreeHost(h);
        return e != cudaSuccess ? (int)e : -3;
    }
    *host = (uint64_t*)h;
    *dev = (uint64_t*)d;
    return 0;
}

extern "C" int zkml_1to1_k3_mailbox_free(uint64_t* host) {
    (void)cudaGetLastError();
    if (host == nullptr) return 0;
    return (int)cudaFreeHost(host);
}

// cudaStreamQuery: 0 idle, cudaErrorNotReady (600) busy, else an error.
extern "C" int zkml_1to1_k3_stream_query(cudaStream_t s) {
    (void)cudaGetLastError();
    cudaError_t e = cudaStreamQuery(s);
    if (e == cudaErrorNotReady) (void)cudaGetLastError();
    return (int)e;
}

// Waits for stream s; an aborted resident tail exits within its poll loop.
extern "C" int zkml_1to1_k3_stream_sync(cudaStream_t s) {
    (void)cudaGetLastError();
    cudaError_t e = cudaStreamSynchronize(s);
    (void)cudaGetLastError();
    return (int)e;
}

static __global__ void k3_post8_k(const uint64_t* d_msg8, uint64_t* mb, uint64_t seq) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint64_t w[k3::MB_WORDS];
    for (int i = 0; i < k3::MB_WORDS; ++i) w[i] = d_msg8[i];
    k3::mailbox_post(mb, seq, w, k3::MB_WORDS);
}

// The stacked round-0 message (MB_WORDS = 4 E at d_msg8) to the mailbox, in
// stream order.
extern "C" int zkml_1to1_k3_post8(const uint64_t* d_msg8, uint64_t* mb, uint64_t seq, cudaStream_t s) {
    (void)cudaGetLastError();
    if (d_msg8 == nullptr || mb == nullptr) return -1;
    k3_post8_k<<<1, 1, 0, s>>>(d_msg8, mb, seq);
    return (int)cudaGetLastError();
}

extern "C" size_t zkml_1to1_k3_stacked_scratch_bytes(size_t n) { return k3::scratch_bytes(n); }

#ifdef ZKML_1TO1_TEST
static __global__ void k3_test_nop_k() {}

// Leaves a pending launch error (a zero grid), for the hook error-clear test.
extern "C" int zkml_1to1_k3_test_bad_launch(void) {
    k3_test_nop_k<<<0, 1>>>();
    return (int)cudaPeekAtLastError();
}
#endif  // ZKML_1TO1_TEST
