// C2' per-proof secret seed (spec v1.3.1 10.5): 32 B from OS entropy, fresh
// per attempt. The host copy is zeroed after upload; the device copy is
// zeroed before free. Kernels read it only through a device pointer.
#ifndef C2P_SEED_CUH
#define C2P_SEED_CUH

#include <cstdint>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <cuda_runtime.h>
#if defined(__linux__)
#include <sys/random.h>
#endif

namespace c2p {

inline void secure_zero(void* p, size_t n) {
  volatile uint8_t* v = static_cast<volatile uint8_t*>(p);
  for (size_t i = 0; i < n; i++) v[i] = 0;
}

class DevSeed {
 public:
  // Uploads 32 B and zeroes the caller's buffer.
  explicit DevSeed(uint8_t* host32) {
    if (cudaMalloc(&d_, 32) != cudaSuccess || cudaMemcpy(d_, host32, 32, cudaMemcpyHostToDevice) != cudaSuccess) {
      secure_zero(host32, 32);
      if (d_) cudaFree(d_);
      d_ = nullptr;
      throw std::runtime_error("DevSeed upload failed");
    }
    secure_zero(host32, 32);
  }
  static DevSeed from_os() {
    uint8_t b[32];
    size_t got = 0;
#if defined(__linux__)
    while (got < 32) {
      ssize_t r = getrandom(b + got, 32 - got, 0);
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) break;
      got += (size_t)r;
    }
#endif
    if (got != 32) {
      secure_zero(b, 32);
      throw std::runtime_error("no OS entropy");
    }
    return DevSeed(b);
  }
  DevSeed(const DevSeed&) = delete;
  DevSeed& operator=(const DevSeed&) = delete;
  DevSeed(DevSeed&& o) noexcept : d_(o.d_) { o.d_ = nullptr; }
  ~DevSeed() { wipe(); }
  const uint32_t* get() const { return d_; }
  // Zeroes the device copy, reads it back, frees it. 0 ok, 1 a device call
  // failed, 2 the read-back is not zero. The buffer is freed in every case.
  int wipe_checked() {
    if (!d_) return 0;
    int rc = 0;
    if (cudaDeviceSynchronize() != cudaSuccess) rc = 1;
    if (cudaMemset(d_, 0, 32) != cudaSuccess) rc = 1;
    if (cudaDeviceSynchronize() != cudaSuccess) rc = 1;
    uint32_t back[8];
    if (cudaMemcpy(back, d_, 32, cudaMemcpyDeviceToHost) != cudaSuccess) {
      rc = 1;
    } else {
      uint32_t acc = 0;
      for (int i = 0; i < 8; i++) acc |= back[i];
      if (acc != 0 && rc == 0) rc = 2;
    }
    secure_zero(reinterpret_cast<uint8_t*>(back), 32);
    if (cudaFree(d_) != cudaSuccess && rc == 0) rc = 1;
    d_ = nullptr;
    return rc;
  }
  void wipe() {
    int rc = wipe_checked();
    if (rc != 0 || cudaGetLastError() != cudaSuccess) fprintf(stderr, "[SEED] scrub failed (rc %d)\n", rc);
  }

 private:
  uint32_t* d_ = nullptr;
};

}  // namespace c2p
#endif
