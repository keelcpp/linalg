// Note: Intentionally omits `#pragma once` because Highway's `<hwy/foreach_target.h>`
// includes this file multiple times inside distinct `HWY_NAMESPACE` blocks.

template <typename T>
struct GemmBlocking;

template <>
struct GemmBlocking<keel::f64> {
    static constexpr keel::usize kMc = 144;
    static constexpr keel::usize kKc = 256;
    static constexpr keel::usize kNc = 1008;
    static constexpr keel::usize kUnpackedMaxM = 64;
    static constexpr keel::usize kUnpackedMaxN = 64;
    static constexpr keel::usize kUnpackedMaxK = 64;
};

template <>
struct GemmBlocking<keel::f32> {
    static constexpr keel::usize kMc = 240;
    static constexpr keel::usize kKc = 512;
    static constexpr keel::usize kNc = 2016;
    static constexpr keel::usize kUnpackedMaxM = 128;
    static constexpr keel::usize kUnpackedMaxN = 128;
    static constexpr keel::usize kUnpackedMaxK = 128;
};

template <>
struct GemmBlocking<keel::c64> {
    static constexpr keel::usize kMc = 96;
    static constexpr keel::usize kKc = 256;
    static constexpr keel::usize kNc = 1008;
    static constexpr keel::usize kUnpackedMaxM = 64;
    static constexpr keel::usize kUnpackedMaxN = 64;
    static constexpr keel::usize kUnpackedMaxK = 64;
};

template <>
struct GemmBlocking<keel::c32> {
    static constexpr keel::usize kMc = 192;
    static constexpr keel::usize kKc = 256;
    static constexpr keel::usize kNc = 2016;
    static constexpr keel::usize kUnpackedMaxM = 64;
    static constexpr keel::usize kUnpackedMaxN = 64;
    static constexpr keel::usize kUnpackedMaxK = 64;
};

struct Blas3TileConfig {
#if HWY_ARCH_ARM_A64 || (HWY_ARCH_X86 && defined(HWY_AVX3) && HWY_TARGET <= HWY_AVX3)
    static constexpr keel::usize kRealMrVec = 3;
    static constexpr keel::usize kRealNr = 8;
    static constexpr keel::usize kCplxMrRealVec = 3;
    static constexpr keel::usize kCplxNr = 4;
#else
    static constexpr keel::usize kRealMrVec = 2;
    static constexpr keel::usize kRealNr = 6;
    static constexpr keel::usize kCplxMrRealVec = 2;
    static constexpr keel::usize kCplxNr = 3;
#endif
};

template <typename R>
[[nodiscard]] inline keel::usize RoundUpSize(keel::usize x, keel::usize align) noexcept {
    return ((x + align - 1) / align) * align;
}

template <RealScalar R>
void PackBRealStrided(keel::usize kc, keel::usize nc, keel::usize nr, keel::usize kc_stride, MatrixTranspose transb,
                      const R* B, keel::usize ldb, R* B_pack) noexcept {
    const bool notrans = (transb == MatrixTranspose::NoTrans);
    if (notrans) {
        for (keel::usize jr = 0; jr < nc; jr += nr) {
            const keel::usize cur_nr = keel::min(nr, nc - jr);
            R* b_p = B_pack + jr * kc_stride;
            if (cur_nr == Blas3TileConfig::kRealNr && nr == Blas3TileConfig::kRealNr) {
                constexpr keel::usize kNr = Blas3TileConfig::kRealNr;
                const R* b_base = B + jr * ldb;
                keel::usize kk = 0;
                for (; kk + 8 <= kc; kk += 8) {
                    if (kk + 32 < kc) {
                        for (keel::usize c = 0; c < kNr; ++c) {
                            hwy::Prefetch(b_base + c * ldb + kk + 32);
                        }
                    }
                    for (keel::usize c = 0; c < kNr; ++c) {
                        const R* bc = b_base + c * ldb + kk;
                        b_p[(kk + 0) * kNr + c] = bc[0];
                        b_p[(kk + 1) * kNr + c] = bc[1];
                        b_p[(kk + 2) * kNr + c] = bc[2];
                        b_p[(kk + 3) * kNr + c] = bc[3];
                        b_p[(kk + 4) * kNr + c] = bc[4];
                        b_p[(kk + 5) * kNr + c] = bc[5];
                        b_p[(kk + 6) * kNr + c] = bc[6];
                        b_p[(kk + 7) * kNr + c] = bc[7];
                    }
                }
                for (; kk < kc; ++kk) {
                    for (keel::usize c = 0; c < kNr; ++c) {
                        b_p[kk * kNr + c] = b_base[c * ldb + kk];
                    }
                }
            } else if (cur_nr == nr) {
                const R* b_base = B + jr * ldb;
                keel::usize kk = 0;
                for (; kk + 4 <= kc; kk += 4) {
                    for (keel::usize c = 0; c < nr; ++c) {
                        const R* bc = b_base + c * ldb + kk;
                        b_p[(kk + 0) * nr + c] = bc[0];
                        b_p[(kk + 1) * nr + c] = bc[1];
                        b_p[(kk + 2) * nr + c] = bc[2];
                        b_p[(kk + 3) * nr + c] = bc[3];
                    }
                }
                for (; kk < kc; ++kk) {
                    for (keel::usize c = 0; c < nr; ++c) {
                        b_p[kk * nr + c] = b_base[c * ldb + kk];
                    }
                }
            } else {
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    for (keel::usize c = 0; c < cur_nr; ++c) {
                        b_p[kk * nr + c] = B[kk + (jr + c) * ldb];
                    }
                    for (keel::usize c = cur_nr; c < nr; ++c) {
                        b_p[kk * nr + c] = R(0);
                    }
                }
            }
        }
    } else {
        // Tile kk by 6 (<= 8-way L1D associativity) so even 4KB-aliased ldb (e.g. N=512 f64)
        // keeps all kk rows hot in L1D across jr strips without set-conflict thrashing.
        constexpr keel::usize kKTile = 6;
        for (keel::usize kk0 = 0; kk0 < kc; kk0 += kKTile) {
            const keel::usize kk_lim = keel::min(kc, kk0 + kKTile);
            for (keel::usize jr = 0; jr < nc; jr += nr) {
                const keel::usize cur_nr = keel::min(nr, nc - jr);
                R* b_p = B_pack + jr * kc_stride;
                if (cur_nr == Blas3TileConfig::kRealNr && nr == Blas3TileConfig::kRealNr) {
                    constexpr keel::usize kNr = Blas3TileConfig::kRealNr;
                    for (keel::usize kk = kk0; kk < kk_lim; ++kk) {
                        const R* b_row = B + jr + kk * ldb;
                        R* dst = b_p + kk * kNr;
                        for (keel::usize c = 0; c < kNr; ++c) {
                            dst[c] = b_row[c];
                        }
                    }
                } else {
                    for (keel::usize kk = kk0; kk < kk_lim; ++kk) {
                        const R* b_row = B + jr + kk * ldb;
                        for (keel::usize c = 0; c < cur_nr; ++c) {
                            b_p[kk * nr + c] = b_row[c];
                        }
                        for (keel::usize c = cur_nr; c < nr; ++c) {
                            b_p[kk * nr + c] = R(0);
                        }
                    }
                }
            }
        }
    }
}

template <RealScalar R>
inline void PackBReal(keel::usize kc, keel::usize nc, keel::usize nr, MatrixTranspose transb, const R* B,
                      keel::usize ldb, R* B_pack) noexcept {
    PackBRealStrided(kc, nc, nr, kc, transb, B, ldb, B_pack);
}

template <keel::usize kMrVec, RealScalar R>
void PackAReal(keel::usize mc, keel::usize kc, MatrixTranspose transa, const R* A, keel::usize lda, R* A_pack) noexcept {
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize mr = kMrVec * N;
    const bool notrans = (transa == MatrixTranspose::NoTrans);

    if (notrans) {
        for (keel::usize ii = 0; ii < mc; ii += mr) {
            const keel::usize cur_mr = keel::min(mr, mc - ii);
            R* a_p = A_pack + ii * kc;
            if (cur_mr == mr) {
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    const R* a_col = A + ii + kk * lda;
                    if (kk + 4 < kc) {
                        hwy::Prefetch(a_col + 4 * lda);
                    }
                    R* dst = a_p + kk * mr;
                    for (keel::usize v = 0; v < kMrVec; ++v) {
                        hn::Store(hn::LoadU(d, a_col + v * N), d, dst + v * N);
                    }
                }
            } else {
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    const R* a_col = A + ii + kk * lda;
                    R* dst = a_p + kk * mr;
                    for (keel::usize r = 0; r < cur_mr; ++r) {
                        dst[r] = a_col[r];
                    }
                    for (keel::usize r = cur_mr; r < mr; ++r) {
                        dst[r] = R(0);
                    }
                }
            }
        }
    } else {
        for (keel::usize ii = 0; ii < mc; ii += mr) {
            const keel::usize cur_mr = keel::min(mr, mc - ii);
            R* a_p = A_pack + ii * kc;
            keel::usize kk = 0;
            for (; kk + 4 <= kc; kk += 4) {
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    const R* src = A + kk + (ii + r) * lda;
                    a_p[(kk + 0) * mr + r] = src[0];
                    a_p[(kk + 1) * mr + r] = src[1];
                    a_p[(kk + 2) * mr + r] = src[2];
                    a_p[(kk + 3) * mr + r] = src[3];
                }
                for (keel::usize r = cur_mr; r < mr; ++r) {
                    a_p[(kk + 0) * mr + r] = R(0);
                    a_p[(kk + 1) * mr + r] = R(0);
                    a_p[(kk + 2) * mr + r] = R(0);
                    a_p[(kk + 3) * mr + r] = R(0);
                }
            }
            for (; kk < kc; ++kk) {
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    a_p[kk * mr + r] = A[kk + (ii + r) * lda];
                }
                for (keel::usize r = cur_mr; r < mr; ++r) {
                    a_p[kk * mr + r] = R(0);
                }
            }
        }
    }
}

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_INLINE void MicrokernelReal(keel::usize kc, keel::usize cur_mr, keel::usize cur_nr, R alpha,
                                const R* HWY_RESTRICT a_p, const R* HWY_RESTRICT b_p, R eff_beta,
                                R* HWY_RESTRICT c_ptr, keel::usize ldc) noexcept {
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize mr = kMrVec * N;

    for (keel::usize c = 0; c < cur_nr; ++c) {
        hwy::Prefetch(c_ptr + c * ldc);
    }

    hn::Vec<decltype(d)> acc[kMrVec * kNr];
    if constexpr (kMrVec == 2 && kNr == 6) {
        // Pin all 12 accumulators in named vector locals (12 YMMs + 2 A + 2 B <= 16 YMMs)
        // so MSVC x64 avoids spilling accumulator arrays inside the hot kc loop.
        auto c00 = hn::Zero(d);
        auto c10 = hn::Zero(d);
        auto c01 = hn::Zero(d);
        auto c11 = hn::Zero(d);
        auto c02 = hn::Zero(d);
        auto c12 = hn::Zero(d);
        auto c03 = hn::Zero(d);
        auto c13 = hn::Zero(d);
        auto c04 = hn::Zero(d);
        auto c14 = hn::Zero(d);
        auto c05 = hn::Zero(d);
        auto c15 = hn::Zero(d);

        const R* HWY_RESTRICT ap = a_p;
        const R* HWY_RESTRICT bp = b_p;

        auto step2x6 = [&](const R* HWY_RESTRICT ak, const R* HWY_RESTRICT bk) HWY_ATTR {
            const auto a0 = hn::Load(d, ak);
            const auto a1 = hn::Load(d, ak + N);
            const auto b0 = hn::Set(d, bk[0]);
            const auto b1 = hn::Set(d, bk[1]);
            c00 = hn::MulAdd(a0, b0, c00);
            c10 = hn::MulAdd(a1, b0, c10);
            c01 = hn::MulAdd(a0, b1, c01);
            c11 = hn::MulAdd(a1, b1, c11);
            const auto b2 = hn::Set(d, bk[2]);
            const auto b3 = hn::Set(d, bk[3]);
            c02 = hn::MulAdd(a0, b2, c02);
            c12 = hn::MulAdd(a1, b2, c12);
            c03 = hn::MulAdd(a0, b3, c03);
            c13 = hn::MulAdd(a1, b3, c13);
            const auto b4 = hn::Set(d, bk[4]);
            const auto b5 = hn::Set(d, bk[5]);
            c04 = hn::MulAdd(a0, b4, c04);
            c14 = hn::MulAdd(a1, b4, c14);
            c05 = hn::MulAdd(a0, b5, c05);
            c15 = hn::MulAdd(a1, b5, c15);
        };

        keel::usize kk = 0;
        for (; kk + 4 <= kc; kk += 4) {
            hwy::Prefetch(ap + 12 * mr);
            hwy::Prefetch(bp + 12 * 6);
            step2x6(ap + 0 * mr, bp + 0);
            step2x6(ap + 1 * mr, bp + 6);
            step2x6(ap + 2 * mr, bp + 12);
            step2x6(ap + 3 * mr, bp + 18);
            ap += 4 * mr;
            bp += 24;
        }
        for (; kk < kc; ++kk) {
            step2x6(ap, bp);
            ap += mr;
            bp += 6;
        }

        acc[0] = c00;
        acc[1] = c10;
        acc[2] = c01;
        acc[3] = c11;
        acc[4] = c02;
        acc[5] = c12;
        acc[6] = c03;
        acc[7] = c13;
        acc[8] = c04;
        acc[9] = c14;
        acc[10] = c05;
        acc[11] = c15;
    } else {
        for (keel::usize idx = 0; idx < kMrVec * kNr; ++idx) {
            acc[idx] = hn::Zero(d);
        }

        auto step_k = [&](const R* a_step, const R* b_step) HWY_ATTR {
            hn::Vec<decltype(d)> a_vec[kMrVec];
            for (keel::usize v = 0; v < kMrVec; ++v) {
                a_vec[v] = hn::Load(d, a_step + v * N);
            }
            for (keel::usize j = 0; j < kNr; ++j) {
                const auto b_val = hn::Set(d, b_step[j]);
                for (keel::usize v = 0; v < kMrVec; ++v) {
                    acc[j * kMrVec + v] = hn::MulAdd(a_vec[v], b_val, acc[j * kMrVec + v]);
                }
            }
        };

        keel::usize kk = 0;
        for (; kk + 8 <= kc; kk += 8) {
            hwy::Prefetch(a_p + (kk + 16) * mr);
            hwy::Prefetch(a_p + (kk + 20) * mr);
            hwy::Prefetch(b_p + (kk + 16) * kNr);
            step_k(a_p + (kk + 0) * mr, b_p + (kk + 0) * kNr);
            step_k(a_p + (kk + 1) * mr, b_p + (kk + 1) * kNr);
            step_k(a_p + (kk + 2) * mr, b_p + (kk + 2) * kNr);
            step_k(a_p + (kk + 3) * mr, b_p + (kk + 3) * kNr);
            step_k(a_p + (kk + 4) * mr, b_p + (kk + 4) * kNr);
            step_k(a_p + (kk + 5) * mr, b_p + (kk + 5) * kNr);
            step_k(a_p + (kk + 6) * mr, b_p + (kk + 6) * kNr);
            step_k(a_p + (kk + 7) * mr, b_p + (kk + 7) * kNr);
        }
        for (; kk < kc; ++kk) {
            step_k(a_p + kk * mr, b_p + kk * kNr);
        }
    }

    if (cur_mr == mr) {
        if (eff_beta == R(0)) {
            if (alpha == R(1)) {
                for (keel::usize j = 0; j < cur_nr; ++j) {
                    R* col_c = c_ptr + j * ldc;
                    for (keel::usize v = 0; v < kMrVec; ++v) {
                        hn::StoreU(acc[j * kMrVec + v], d, col_c + v * N);
                    }
                }
            } else {
                const auto v_alpha = hn::Set(d, alpha);
                for (keel::usize j = 0; j < cur_nr; ++j) {
                    R* col_c = c_ptr + j * ldc;
                    for (keel::usize v = 0; v < kMrVec; ++v) {
                        hn::StoreU(hn::Mul(acc[j * kMrVec + v], v_alpha), d, col_c + v * N);
                    }
                }
            }
        } else if (eff_beta == R(1)) {
            if (alpha == R(1)) {
                for (keel::usize j = 0; j < cur_nr; ++j) {
                    R* col_c = c_ptr + j * ldc;
                    for (keel::usize v = 0; v < kMrVec; ++v) {
                        hn::StoreU(hn::Add(hn::LoadU(d, col_c + v * N), acc[j * kMrVec + v]), d, col_c + v * N);
                    }
                }
            } else if (alpha == R(-1)) {
                for (keel::usize j = 0; j < cur_nr; ++j) {
                    R* col_c = c_ptr + j * ldc;
                    for (keel::usize v = 0; v < kMrVec; ++v) {
                        hn::StoreU(hn::Sub(hn::LoadU(d, col_c + v * N), acc[j * kMrVec + v]), d, col_c + v * N);
                    }
                }
            } else {
                const auto v_alpha = hn::Set(d, alpha);
                for (keel::usize j = 0; j < cur_nr; ++j) {
                    R* col_c = c_ptr + j * ldc;
                    for (keel::usize v = 0; v < kMrVec; ++v) {
                        const auto res = hn::MulAdd(acc[j * kMrVec + v], v_alpha, hn::LoadU(d, col_c + v * N));
                        hn::StoreU(res, d, col_c + v * N);
                    }
                }
            }
        } else {
            const auto v_alpha = hn::Set(d, alpha);
            const auto v_beta = hn::Set(d, eff_beta);
            for (keel::usize j = 0; j < cur_nr; ++j) {
                R* col_c = c_ptr + j * ldc;
                for (keel::usize v = 0; v < kMrVec; ++v) {
                    const auto scaled = hn::Mul(acc[j * kMrVec + v], v_alpha);
                    const auto res = hn::MulAdd(hn::LoadU(d, col_c + v * N), v_beta, scaled);
                    hn::StoreU(res, d, col_c + v * N);
                }
            }
        }
    } else if (mr <= 64) {
        alignas(64) R tmp_c[64 * kNr];
        for (keel::usize j = 0; j < kNr; ++j) {
            for (keel::usize v = 0; v < kMrVec; ++v) {
                hn::Store(acc[j * kMrVec + v], d, tmp_c + j * mr + v * N);
            }
        }
        if (eff_beta == R(0)) {
            for (keel::usize c = 0; c < cur_nr; ++c) {
                R* col_c = c_ptr + c * ldc;
                const R* src = tmp_c + c * mr;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    col_c[r] = alpha * src[r];
                }
            }
        } else if (eff_beta == R(1)) {
            for (keel::usize c = 0; c < cur_nr; ++c) {
                R* col_c = c_ptr + c * ldc;
                const R* src = tmp_c + c * mr;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    col_c[r] += alpha * src[r];
                }
            }
        } else {
            for (keel::usize c = 0; c < cur_nr; ++c) {
                R* col_c = c_ptr + c * ldc;
                const R* src = tmp_c + c * mr;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    col_c[r] = eff_beta * col_c[r] + alpha * src[r];
                }
            }
        }
    } else {
        for (keel::usize c = 0; c < cur_nr; ++c) {
            R* col_c = c_ptr + c * ldc;
            const R* b_col = b_p + c;
            for (keel::usize r = 0; r < cur_mr; ++r) {
                R s = R(0);
                for (keel::usize p = 0; p < kc; ++p) {
                    s += a_p[p * mr + r] * b_col[p * kNr];
                }
                if (eff_beta == R(0)) {
                    col_c[r] = alpha * s;
                } else {
                    col_c[r] = eff_beta * col_c[r] + alpha * s;
                }
            }
        }
    }
}

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_NOINLINE void MicrokernelRealIsolated(keel::usize kc, keel::usize cur_mr, keel::usize cur_nr, R alpha,
                                          const R* a_p, const R* b_p, R eff_beta, R* c_ptr,
                                          keel::usize ldc) noexcept {
    MicrokernelReal<kMrVec, kNr, R>(kc, cur_mr, cur_nr, alpha, a_p, b_p, eff_beta, c_ptr, ldc);
}

template <ComplexScalar C>
void PackBComplexStrided(keel::usize kc, keel::usize nc, keel::usize nr, keel::usize kc_stride,
                         MatrixTranspose transb, const C* B, keel::usize ldb, RealOf<C>* B_pack_r) noexcept {
    using R = RealOf<C>;
    const bool notrans = (transb == MatrixTranspose::NoTrans);
    const bool conj_b = (transb == MatrixTranspose::ConjTrans);
    const keel::usize stride = 2 * nr;

    if (notrans) {
        for (keel::usize jr = 0; jr < nc; jr += nr) {
            const keel::usize cur_nr = keel::min(nr, nc - jr);
            R* b_p = B_pack_r + 2 * jr * kc_stride;
            if (cur_nr == Blas3TileConfig::kCplxNr && nr == Blas3TileConfig::kCplxNr) {
                constexpr keel::usize kNr = Blas3TileConfig::kCplxNr;
                constexpr keel::usize kStride = 2 * kNr;
                const C* b_base = B + jr * ldb;
                keel::usize kk = 0;
                for (; kk + 4 <= kc; kk += 4) {
                    if (kk + 16 < kc) {
                        for (keel::usize c = 0; c < kNr; ++c) {
                            hwy::Prefetch(b_base + c * ldb + kk + 16);
                        }
                    }
                    for (keel::usize c = 0; c < kNr; ++c) {
                        const C* bc = b_base + c * ldb + kk;
                        b_p[(kk + 0) * kStride + 2 * c + 0] = bc[0].real();
                        b_p[(kk + 0) * kStride + 2 * c + 1] = bc[0].imag();
                        b_p[(kk + 1) * kStride + 2 * c + 0] = bc[1].real();
                        b_p[(kk + 1) * kStride + 2 * c + 1] = bc[1].imag();
                        b_p[(kk + 2) * kStride + 2 * c + 0] = bc[2].real();
                        b_p[(kk + 2) * kStride + 2 * c + 1] = bc[2].imag();
                        b_p[(kk + 3) * kStride + 2 * c + 0] = bc[3].real();
                        b_p[(kk + 3) * kStride + 2 * c + 1] = bc[3].imag();
                    }
                }
                for (; kk < kc; ++kk) {
                    R* dst = b_p + kk * kStride;
                    for (keel::usize c = 0; c < kNr; ++c) {
                        const C val = b_base[c * ldb + kk];
                        dst[2 * c + 0] = val.real();
                        dst[2 * c + 1] = val.imag();
                    }
                }
            } else if (cur_nr == nr) {
                const C* b_base = B + jr * ldb;
                keel::usize kk = 0;
                for (; kk + 4 <= kc; kk += 4) {
                    for (keel::usize c = 0; c < nr; ++c) {
                        const C* bc = b_base + c * ldb + kk;
                        b_p[(kk + 0) * stride + 2 * c + 0] = bc[0].real();
                        b_p[(kk + 0) * stride + 2 * c + 1] = bc[0].imag();
                        b_p[(kk + 1) * stride + 2 * c + 0] = bc[1].real();
                        b_p[(kk + 1) * stride + 2 * c + 1] = bc[1].imag();
                        b_p[(kk + 2) * stride + 2 * c + 0] = bc[2].real();
                        b_p[(kk + 2) * stride + 2 * c + 1] = bc[2].imag();
                        b_p[(kk + 3) * stride + 2 * c + 0] = bc[3].real();
                        b_p[(kk + 3) * stride + 2 * c + 1] = bc[3].imag();
                    }
                }
                for (; kk < kc; ++kk) {
                    R* dst = b_p + kk * stride;
                    for (keel::usize c = 0; c < nr; ++c) {
                        const C val = b_base[c * ldb + kk];
                        dst[2 * c + 0] = val.real();
                        dst[2 * c + 1] = val.imag();
                    }
                }
            } else {
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    R* dst = b_p + kk * stride;
                    for (keel::usize c = 0; c < cur_nr; ++c) {
                        const C val = B[kk + (jr + c) * ldb];
                        dst[2 * c + 0] = val.real();
                        dst[2 * c + 1] = val.imag();
                    }
                    for (keel::usize c = cur_nr; c < nr; ++c) {
                        dst[2 * c + 0] = R(0);
                        dst[2 * c + 1] = R(0);
                    }
                }
            }
        }
    } else {
        // Tile kk by 6 (<= 8-way L1D associativity) so even 4KB-aliased ldb (e.g. N=256/512 c64)
        // keeps all kk rows hot in L1D across jr strips without set-conflict thrashing.
        constexpr keel::usize kKTile = 6;
        for (keel::usize kk0 = 0; kk0 < kc; kk0 += kKTile) {
            const keel::usize kk_lim = keel::min(kc, kk0 + kKTile);
            for (keel::usize jr = 0; jr < nc; jr += nr) {
                const keel::usize cur_nr = keel::min(nr, nc - jr);
                R* b_p = B_pack_r + 2 * jr * kc_stride;
                if (cur_nr == Blas3TileConfig::kCplxNr && nr == Blas3TileConfig::kCplxNr) {
                    constexpr keel::usize kNr = Blas3TileConfig::kCplxNr;
                    constexpr keel::usize kStride = 2 * kNr;
                    for (keel::usize kk = kk0; kk < kk_lim; ++kk) {
                        const C* b_row = B + jr + kk * ldb;
                        R* dst = b_p + kk * kStride;
                        for (keel::usize c = 0; c < kNr; ++c) {
                            const C val = b_row[c];
                            dst[2 * c + 0] = val.real();
                            dst[2 * c + 1] = conj_b ? -val.imag() : val.imag();
                        }
                    }
                } else {
                    for (keel::usize kk = kk0; kk < kk_lim; ++kk) {
                        const C* b_row = B + jr + kk * ldb;
                        R* dst = b_p + kk * stride;
                        for (keel::usize c = 0; c < cur_nr; ++c) {
                            const C val = b_row[c];
                            dst[2 * c + 0] = val.real();
                            dst[2 * c + 1] = conj_b ? -val.imag() : val.imag();
                        }
                        for (keel::usize c = cur_nr; c < nr; ++c) {
                            dst[2 * c + 0] = R(0);
                            dst[2 * c + 1] = R(0);
                        }
                    }
                }
            }
        }
    }
}

template <ComplexScalar C>
inline void PackBComplex(keel::usize kc, keel::usize nc, keel::usize nr, MatrixTranspose transb, const C* B,
                         keel::usize ldb, RealOf<C>* B_pack_r) noexcept {
    PackBComplexStrided(kc, nc, nr, kc, transb, B, ldb, B_pack_r);
}

template <keel::usize kMrRealVec, ComplexScalar C>
void PackAComplexInterleaved(keel::usize mc, keel::usize kc, MatrixTranspose transa, const C* A, keel::usize lda,
                              RealOf<C>* A_pack_r) noexcept {
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize a_stride = kMrRealVec * N;
    const keel::usize mr_cplx = a_stride / 2;
    const bool notrans = (transa == MatrixTranspose::NoTrans);
    const bool conj_a = (transa == MatrixTranspose::ConjTrans);

    if (notrans) {
        for (keel::usize ii = 0; ii < mc; ii += mr_cplx) {
            const keel::usize cur_mr = keel::min(mr_cplx, mc - ii);
            R* a_p = A_pack_r + 2 * ii * kc;
            if (cur_mr == mr_cplx) {
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    const R* src = reinterpret_cast<const R*>(A + ii + kk * lda);
                    if (kk + 4 < kc) {
                        hwy::Prefetch(A + ii + (kk + 4) * lda);
                    }
                    R* dst = a_p + kk * a_stride;
                    for (keel::usize v = 0; v < kMrRealVec; ++v) {
                        hn::Store(hn::LoadU(d, src + v * N), d, dst + v * N);
                    }
                }
            } else {
                const keel::usize cur_reals = 2 * cur_mr;
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    const R* src = reinterpret_cast<const R*>(A + ii + kk * lda);
                    R* dst = a_p + kk * a_stride;
                    for (keel::usize s = 0; s < cur_reals; ++s) {
                        dst[s] = src[s];
                    }
                    for (keel::usize s = cur_reals; s < a_stride; ++s) {
                        dst[s] = R(0);
                    }
                }
            }
        }
    } else {
        for (keel::usize ii = 0; ii < mc; ii += mr_cplx) {
            const keel::usize cur_mr = keel::min(mr_cplx, mc - ii);
            R* a_p = A_pack_r + 2 * ii * kc;
            keel::usize kk = 0;
            for (; kk + 4 <= kc; kk += 4) {
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    const C* src = A + kk + (ii + r) * lda;
                    for (keel::usize u = 0; u < 4; ++u) {
                        R* dst = a_p + (kk + u) * a_stride;
                        dst[2 * r + 0] = src[u].real();
                        dst[2 * r + 1] = conj_a ? -src[u].imag() : src[u].imag();
                    }
                }
                for (keel::usize r = cur_mr; r < mr_cplx; ++r) {
                    for (keel::usize u = 0; u < 4; ++u) {
                        R* dst = a_p + (kk + u) * a_stride;
                        dst[2 * r + 0] = R(0);
                        dst[2 * r + 1] = R(0);
                    }
                }
            }
            for (; kk < kc; ++kk) {
                R* dst = a_p + kk * a_stride;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    const C val = A[kk + (ii + r) * lda];
                    dst[2 * r + 0] = val.real();
                    dst[2 * r + 1] = conj_a ? -val.imag() : val.imag();
                }
                for (keel::usize r = cur_mr; r < mr_cplx; ++r) {
                    dst[2 * r + 0] = R(0);
                    dst[2 * r + 1] = R(0);
                }
            }
        }
    }
}

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C>
HWY_INLINE void MicrokernelComplexInterleaved(keel::usize kc, keel::usize cur_mr, keel::usize cur_nr,
                                              const C* alpha_ptr, const RealOf<C>* a_p, const RealOf<C>* b_p,
                                              const C* eff_beta_ptr, C* c_ptr, keel::usize ldc) noexcept {
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize a_stride = kMrRealVec * N;
    const keel::usize mr_cplx = a_stride / 2;
    const keel::usize b_stride = 2 * kNr;

    for (keel::usize c = 0; c < cur_nr; ++c) {
        hwy::Prefetch(c_ptr + c * ldc);
    }

    hn::Vec<decltype(d)> u_acc[kMrRealVec * kNr];
    hn::Vec<decltype(d)> v_acc[kMrRealVec * kNr];
    for (keel::usize idx = 0; idx < kMrRealVec * kNr; ++idx) {
        u_acc[idx] = hn::Zero(d);
        v_acc[idx] = hn::Zero(d);
    }

    auto step_k = [&](const R* a_step, const R* b_step) HWY_ATTR {
        hn::Vec<decltype(d)> a_vec[kMrRealVec];
        for (keel::usize v = 0; v < kMrRealVec; ++v) {
            a_vec[v] = hn::Load(d, a_step + v * N);
        }
        for (keel::usize j = 0; j < kNr; ++j) {
            auto b_val = hn::Set(d, b_step[2 * j + 0]);
            for (keel::usize v = 0; v < kMrRealVec; ++v) {
                u_acc[j * kMrRealVec + v] = hn::MulAdd(a_vec[v], b_val, u_acc[j * kMrRealVec + v]);
            }
            b_val = hn::Set(d, b_step[2 * j + 1]);
            for (keel::usize v = 0; v < kMrRealVec; ++v) {
                v_acc[j * kMrRealVec + v] = hn::MulAdd(a_vec[v], b_val, v_acc[j * kMrRealVec + v]);
            }
        }
    };

    keel::usize kk = 0;
    for (; kk + 4 <= kc; kk += 4) {
        if (kk + 16 < kc) {
            hwy::Prefetch(a_p + (kk + 16) * a_stride);
            hwy::Prefetch(b_p + (kk + 16) * b_stride);
        }
        step_k(a_p + (kk + 0) * a_stride, b_p + (kk + 0) * b_stride);
        step_k(a_p + (kk + 1) * a_stride, b_p + (kk + 1) * b_stride);
        step_k(a_p + (kk + 2) * a_stride, b_p + (kk + 2) * b_stride);
        step_k(a_p + (kk + 3) * a_stride, b_p + (kk + 3) * b_stride);
    }
    for (; kk < kc; ++kk) {
        step_k(a_p + kk * a_stride, b_p + kk * b_stride);
    }

    const C alpha = *alpha_ptr;
    const C eff_beta = *eff_beta_ptr;
    const bool alpha_one = (alpha.real() == R(1) && alpha.imag() == R(0));
    const bool alpha_real = (alpha.imag() == R(0));
    const bool beta_zero = (eff_beta.real() == R(0) && eff_beta.imag() == R(0));
    const bool beta_one = (eff_beta.real() == R(1) && eff_beta.imag() == R(0));

    if (N >= 2 && N <= 64) {
        alignas(64) R neg_pos_arr[64];
        for (keel::usize s = 0; s < N; s += 2) {
            neg_pos_arr[s + 0] = R(-1);
            neg_pos_arr[s + 1] = R(1);
        }
        const auto v_neg_pos = hn::Load(d, neg_pos_arr);

        if (cur_mr == mr_cplx) {
            alignas(64) R alpha_i_arr[64];
            alignas(64) R beta_i_arr[64];
            for (keel::usize s = 0; s < N; s += 2) {
                alpha_i_arr[s + 0] = -alpha.imag();
                alpha_i_arr[s + 1] = alpha.imag();
                beta_i_arr[s + 0] = -eff_beta.imag();
                beta_i_arr[s + 1] = eff_beta.imag();
            }
            const auto v_ar = hn::Set(d, alpha.real());
            const auto v_ai = hn::Load(d, alpha_i_arr);
            const auto v_br = hn::Set(d, eff_beta.real());
            const auto v_bi = hn::Load(d, beta_i_arr);

            for (keel::usize j = 0; j < cur_nr; ++j) {
                R* col_r = reinterpret_cast<R*>(c_ptr + j * ldc);
                for (keel::usize v = 0; v < kMrRealVec; ++v) {
                    const keel::usize idx = j * kMrRealVec + v;
                    const auto ab = hn::MulAdd(hn::Reverse2(d, v_acc[idx]), v_neg_pos, u_acc[idx]);
                    const auto sc = alpha_one
                                        ? ab
                                        : (alpha_real
                                               ? hn::Mul(ab, v_ar)
                                               : hn::MulAdd(hn::Reverse2(d, ab), v_ai, hn::Mul(ab, v_ar)));
                    if (beta_zero) {
                        hn::StoreU(sc, d, col_r + v * N);
                    } else if (beta_one) {
                        hn::StoreU(hn::Add(hn::LoadU(d, col_r + v * N), sc), d, col_r + v * N);
                    } else {
                        const auto old_v = hn::LoadU(d, col_r + v * N);
                        const auto b_old = hn::MulAdd(hn::Reverse2(d, old_v), v_bi, hn::Mul(old_v, v_br));
                        hn::StoreU(hn::Add(b_old, sc), d, col_r + v * N);
                    }
                }
            }
            return;
        } else if (mr_cplx <= 64) {
            alignas(64) C tmp_c[64 * kNr];
            for (keel::usize j = 0; j < kNr; ++j) {
                R* dst_r = reinterpret_cast<R*>(tmp_c + j * mr_cplx);
                for (keel::usize v = 0; v < kMrRealVec; ++v) {
                    const keel::usize idx = j * kMrRealVec + v;
                    const auto ab = hn::MulAdd(hn::Reverse2(d, v_acc[idx]), v_neg_pos, u_acc[idx]);
                    hn::StoreU(ab, d, dst_r + v * N);
                }
            }
            if (beta_zero) {
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    C* col_c = c_ptr + c * ldc;
                    const C* src = tmp_c + c * mr_cplx;
                    for (keel::usize r = 0; r < cur_mr; ++r) {
                        col_c[r] = alpha_one ? src[r] : (alpha * src[r]);
                    }
                }
            } else if (beta_one) {
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    C* col_c = c_ptr + c * ldc;
                    const C* src = tmp_c + c * mr_cplx;
                    for (keel::usize r = 0; r < cur_mr; ++r) {
                        col_c[r] += alpha_one ? src[r] : (alpha * src[r]);
                    }
                }
            } else {
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    C* col_c = c_ptr + c * ldc;
                    const C* src = tmp_c + c * mr_cplx;
                    for (keel::usize r = 0; r < cur_mr; ++r) {
                        col_c[r] = eff_beta * col_c[r] + (alpha_one ? src[r] : (alpha * src[r]));
                    }
                }
            }
            return;
        }
    }

    for (keel::usize c = 0; c < cur_nr; ++c) {
        C* col_c = c_ptr + c * ldc;
        const R* b_col = b_p + 2 * c;
        for (keel::usize r = 0; r < cur_mr; ++r) {
            R acc_r = R(0);
            R acc_i = R(0);
            for (keel::usize p = 0; p < kc; ++p) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                const R ar_v = a_p[p * a_stride + 2 * r + 0];
                const R ai_v = a_p[p * a_stride + 2 * r + 1];
                const R br_v = b_col[p * b_stride + 0];
                const R bi_v = b_col[p * b_stride + 1];
                acc_r += ar_v * br_v - ai_v * bi_v;
                acc_i += ar_v * bi_v + ai_v * br_v;
            }
            const C acc(acc_r, acc_i);
            if (beta_zero) {
                col_c[r] = alpha * acc;
            } else {
                col_c[r] = eff_beta * col_c[r] + alpha * acc;
            }
        }
    }
}
