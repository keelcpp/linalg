#include "keel/algo.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg.h"
#include "keel/memory.h"
#include "linalg_internal.h"

namespace keel::linalg::blas {

template <ComplexScalar C>
void transpose_complex_2d(const C* src, C* dst, usize rows, usize cols, bool conjugate) noexcept {
    if (rows == 0 || cols == 0) return;
    if (conjugate) {
        for (usize j = 0; j < cols; ++j) {
            for (usize i = 0; i < rows; ++i) {
                dst[j + i * cols] = keel::conj(src[i + j * rows]);
            }
        }
    } else {
        for (usize j = 0; j < cols; ++j) {
            for (usize i = 0; i < rows; ++i) {
                dst[j + i * cols] = src[i + j * rows];
            }
        }
    }
}

void transpose_bytes_2d(const void* src, void* dst, usize rows, usize cols, usize elem_size) noexcept {
    if (rows == 0 || cols == 0 || elem_size == 0) return;
    if (rows == 1 || cols == 1) {
        keel::mem_copy(dst, src, rows * cols * elem_size);
        return;
    }
    const auto* s = static_cast<const u8*>(src);
    auto* d = static_cast<u8*>(dst);
    for (usize j = 0; j < cols; ++j) {
        for (usize i = 0; i < rows; ++i) {
            keel::mem_copy(d + (j + i * cols) * elem_size, s + (i + j * rows) * elem_size, elem_size);
        }
    }
}

template void transpose_complex_2d<c32>(const c32*, c32*, usize, usize, bool) noexcept;
template void transpose_complex_2d<c64>(const c64*, c64*, usize, usize, bool) noexcept;

} // namespace keel::linalg::blas
