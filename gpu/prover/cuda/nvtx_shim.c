// NVTX3 is header-only: no link step beyond libdl, and no new crate.
#include <stddef.h>
#include <string.h>
#include <nvtx3/nvToolsExt.h>

// Rust names are not NUL-terminated; NVTX copies the text during the call.
#define ZKML_NVTX_NAME 128

static void zkml_nvtx_name(char* b, const char* p, size_t n) {
    if (n > ZKML_NVTX_NAME - 1) n = ZKML_NVTX_NAME - 1;
    memcpy(b, p, n);
    b[n] = 0;
}

int zkml_nvtx_push(const char* p, size_t n) {
    char b[ZKML_NVTX_NAME];
    zkml_nvtx_name(b, p, n);
    return nvtxRangePushA(b);
}

int zkml_nvtx_pop(void) {
    return nvtxRangePop();
}

void zkml_nvtx_mark(const char* p, size_t n) {
    char b[ZKML_NVTX_NAME];
    zkml_nvtx_name(b, p, n);
    nvtxMarkA(b);
}
