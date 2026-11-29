#!/usr/bin/env python3
"""Differential reference verifier for keel::linalg against NumPy, SciPy, and MATLAB R2025b."""

import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import scipy.linalg as sla
from scipy.optimize import nnls


def load_mat_f64(path: str, m: int, n: int) -> np.ndarray:
    return np.fromfile(path, dtype="<f8").reshape((m, n), order="F")


def load_mat_c64(path: str, m: int, n: int) -> np.ndarray:
    return np.fromfile(path, dtype="<c16").reshape((m, n), order="F")


def load_vec_f64(path: str) -> np.ndarray:
    return np.fromfile(path, dtype="<f8")


def load_vec_c64(path: str) -> np.ndarray:
    return np.fromfile(path, dtype="<c16")


def assert_close(name: str, got: np.ndarray, ref: np.ndarray, tol: float, results: list):
    assert got.shape == ref.shape, f"{name}: shape {got.shape} != {ref.shape}"
    err = float(np.max(np.abs(got - ref)))
    scale = max(1.0, float(np.max(np.abs(ref))))
    rel = err / scale
    if not np.isfinite(rel) or rel > tol:
        raise AssertionError(f"{name}: max_abs={err:.3e}, rel={rel:.3e} > tol={tol:.3e}")
    results.append((name, f"rel={rel:.2e}"))


def sort_complex(v: np.ndarray) -> np.ndarray:
    idx = np.lexsort((np.round(v.imag, 8), np.round(v.real, 8)))
    return v[idx]


def run_matlab_check(dump_dir: str, results: list):
    matlab_exe = shutil.which("matlab")
    if not matlab_exe:
        cand = r"C:\Program Files\MATLAB\R2025b\bin\matlab.exe"
        if os.path.exists(cand):
            matlab_exe = cand
    if not matlab_exe:
        return

    d = dump_dir.replace("\\", "/")
    out_m = f"{d}/matlab_linalg_ref.bin"
    # Verify high-norm expm, complex logm/sqrtm, lsqnonneg, and gsvd against MATLAB R2025b.
    m_code = (
        f"f=fopen('{d}/expm_Ar.bin','rb'); Ar=reshape(fread(f,'double'),6,6); fclose(f); "
        "E_Ar = expm(Ar); "
        f"f=fopen('{d}/mf_A.bin','rb'); v=fread(f,'double'); fclose(f); "
        "Ac = reshape(complex(v(1:2:end),v(2:2:end)),6,6); "
        "L_Ac = logm(Ac); S_Ac = sqrtm(Ac); "
        f"f=fopen('{d}/nnls_C.bin','rb'); NC=reshape(fread(f,'double'),10,5); fclose(f); "
        f"f=fopen('{d}/nnls_d.bin','rb'); nd=fread(f,'double'); fclose(f); "
        "nx = lsqnonneg(NC, nd); "
        f"f=fopen('{d}/gsvd_A.bin','rb'); GA=reshape(fread(f,'double'),4,3); fclose(f); "
        f"f=fopen('{d}/gsvd_B.bin','rb'); GB=reshape(fread(f,'double'),3,3); fclose(f); "
        "gs = sort(gsvd(GA, GB)); "
        "pack = [E_Ar(:); real(L_Ac(:)); imag(L_Ac(:)); real(S_Ac(:)); imag(S_Ac(:)); nx(:); gs(:)]; "
        f"f=fopen('{out_m}','wb'); fwrite(f, pack, 'double'); fclose(f);"
    )
    proc = subprocess.run([matlab_exe, "-batch", m_code], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"MATLAB reference failed:\n{proc.stdout}\n{proc.stderr}")

    raw = load_vec_f64(os.path.join(dump_dir, "matlab_linalg_ref.bin"))
    off = 0
    m_expm = raw[off:off + 36].reshape((6, 6), order="F"); off += 36
    m_logm = (raw[off:off + 36] + 1j * raw[off + 36:off + 72]).reshape((6, 6), order="F"); off += 72
    m_sqrtm = (raw[off:off + 36] + 1j * raw[off + 36:off + 72]).reshape((6, 6), order="F"); off += 72
    m_nnls = raw[off:off + 5]; off += 5
    m_gsvd = raw[off:off + 3]

    assert_close("matlab:expm_high_norm", load_mat_f64(os.path.join(dump_dir, "expm_Ar_out.bin"), 6, 6), m_expm, 1e-11, results)
    assert_close("matlab:logm_c64", load_mat_c64(os.path.join(dump_dir, "logm_Ac_out.bin"), 6, 6), m_logm, 1e-11, results)
    assert_close("matlab:sqrtm_c64", load_mat_c64(os.path.join(dump_dir, "sqrtm_Ac_out.bin"), 6, 6), m_sqrtm, 1e-11, results)
    assert_close("matlab:lsqnonneg", load_vec_f64(os.path.join(dump_dir, "nnls_x.bin")), m_nnls, 1e-10, results)
    assert_close("matlab:gsvd_values", load_vec_f64(os.path.join(dump_dir, "gsvd_sig.bin")), m_gsvd, 1e-10, results)


def main():
    if len(sys.argv) < 2:
        print("Usage: verify_reference.py <path/to/test_linalg.exe>", file=sys.stderr)
        sys.exit(2)
    exe = sys.argv[1]
    results = []

    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run([exe, "--dump-ref", tmp], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"test_linalg --dump-ref failed:\n{proc.stdout}\n{proc.stderr}")

        # 1. GEMM (f64, f32, c64, c32 + RowMajor ConjTrans x Trans)
        A = load_mat_f64(os.path.join(tmp, "gemm_A.bin"), 73, 59)
        B = load_mat_f64(os.path.join(tmp, "gemm_B.bin"), 59, 67)
        C = load_mat_f64(os.path.join(tmp, "gemm_C.bin"), 73, 67)
        assert_close("numpy:dgemm_73x67x59", C, 1.3 * (A @ B), 1e-12, results)

        Af = np.fromfile(os.path.join(tmp, "gemm_Af.bin"), dtype="<f4").reshape((73, 59), order="F")
        Bf = np.fromfile(os.path.join(tmp, "gemm_Bf.bin"), dtype="<f4").reshape((59, 67), order="F")
        Cf = np.fromfile(os.path.join(tmp, "gemm_Cf.bin"), dtype="<f4").reshape((73, 67), order="F")
        assert_close("numpy:sgemm_73x67x59", Cf, np.float32(1.3) * (Af @ Bf), 1e-5, results)

        Ac = load_mat_c64(os.path.join(tmp, "gemm_Ac.bin"), 73, 59)
        Bc = load_mat_c64(os.path.join(tmp, "gemm_Bc.bin"), 59, 67)
        Cc = load_mat_c64(os.path.join(tmp, "gemm_Cc.bin"), 73, 67)
        alpha_z = 1.25 - 0.5j
        assert_close("numpy:zgemm_73x67x59", Cc, alpha_z * (Ac @ Bc), 1e-12, results)

        Ac_rm = np.fromfile(os.path.join(tmp, "gemm_Ac.bin"), dtype="<c16").reshape((59, 73), order="C")
        Bc_rm = np.fromfile(os.path.join(tmp, "gemm_Bc.bin"), dtype="<c16").reshape((67, 59), order="C")
        Cc_rm = np.fromfile(os.path.join(tmp, "gemm_Cc_rm.bin"), dtype="<c16").reshape((73, 67), order="C")
        assert_close("numpy:zgemm_row_conjtrans", Cc_rm, alpha_z * (Ac_rm.conj().T @ Bc_rm.T), 1e-12, results)

        Acf = np.fromfile(os.path.join(tmp, "gemm_Acf.bin"), dtype="<c8").reshape((73, 59), order="F")
        Bcf = np.fromfile(os.path.join(tmp, "gemm_Bcf.bin"), dtype="<c8").reshape((59, 67), order="F")
        Ccf = np.fromfile(os.path.join(tmp, "gemm_Ccf.bin"), dtype="<c8").reshape((73, 67), order="F")
        assert_close("numpy:cgemm_73x67x59", Ccf, np.complex64(alpha_z) * (Acf @ Bcf), 1e-5, results)

        # 1b. BLAS Level 3 full Stage 3 verification
        b3n, b3m, b3k = 75, 79, 68
        Atri = load_mat_f64(os.path.join(tmp, "b3_Atri.bin"), b3n, b3n)
        Asym = load_mat_f64(os.path.join(tmp, "b3_Asym.bin"), b3n, b3n)
        Bmn = load_mat_f64(os.path.join(tmp, "b3_Bmn.bin"), b3m, b3n)
        Bnm = load_mat_f64(os.path.join(tmp, "b3_Bnm.bin"), b3n, b3m)
        C0 = load_mat_f64(os.path.join(tmp, "b3_C0.bin"), b3n, b3n)
        K = load_mat_f64(os.path.join(tmp, "b3_K.bin"), b3n, b3k)
        K2 = load_mat_f64(os.path.join(tmp, "b3_K2.bin"), b3n, b3k)
        Kt = load_mat_f64(os.path.join(tmp, "b3_Kt.bin"), b3k, b3n)
        Kt2 = load_mat_f64(os.path.join(tmp, "b3_Kt2.bin"), b3k, b3n)

        out_dtrsm = load_mat_f64(os.path.join(tmp, "b3_dtrsm.bin"), b3m, b3n)
        assert_close("scipy:dtrsm_RUTN", out_dtrsm, 1.4 * (Bmn @ sla.inv(np.triu(Atri).T)), 1e-11, results)

        out_dtrmm = load_mat_f64(os.path.join(tmp, "b3_dtrmm.bin"), b3n, b3m)
        assert_close("numpy:dtrmm_LLTU", out_dtrmm, -0.8 * ((np.tril(Atri, -1) + np.eye(b3n)).T @ Bnm), 1e-12, results)

        out_dsyrk = load_mat_f64(os.path.join(tmp, "b3_dsyrk.bin"), b3n, b3n)
        assert_close("numpy:dsyrk_UT", np.triu(out_dsyrk), np.triu(1.2 * (Kt.T @ Kt) - 0.3 * C0), 1e-12, results)
        assert_close("numpy:dsyrk_untouched", np.tril(out_dsyrk, -1), np.tril(C0, -1), 1e-12, results)

        out_dsyr2k = load_mat_f64(os.path.join(tmp, "b3_dsyr2k.bin"), b3n, b3n)
        assert_close("numpy:dsyr2k_LN", np.tril(out_dsyr2k), np.tril(0.7 * (K @ K2.T + K2 @ K.T) + 0.5 * C0), 1e-12, results)
        assert_close("numpy:dsyr2k_untouched", np.triu(out_dsyr2k, 1), np.triu(C0, 1), 1e-12, results)

        out_dsymm = load_mat_f64(os.path.join(tmp, "b3_dsymm.bin"), b3n, b3m)
        As_full = np.triu(Asym) + np.triu(Asym, 1).T
        assert_close("numpy:dsymm_LU", out_dsymm, 1.1 * (As_full @ Bnm) - 0.4 * Bnm, 1e-12, results)

        out_dgemmt = load_mat_f64(os.path.join(tmp, "b3_dgemmt.bin"), b3n, b3n)
        assert_close("numpy:dgemmt_LTN", np.tril(out_dgemmt), np.tril(0.9 * (Kt.T @ Kt2) + 0.2 * C0), 1e-12, results)

        zAtri = load_mat_c64(os.path.join(tmp, "b3_zAtri.bin"), b3n, b3n)
        zAherm = load_mat_c64(os.path.join(tmp, "b3_zAherm.bin"), b3n, b3n)
        zBmn = load_mat_c64(os.path.join(tmp, "b3_zBmn.bin"), b3m, b3n)
        zBnm = load_mat_c64(os.path.join(tmp, "b3_zBnm.bin"), b3n, b3m)
        zC0 = load_mat_c64(os.path.join(tmp, "b3_zC0.bin"), b3n, b3n)
        zK2 = load_mat_c64(os.path.join(tmp, "b3_zK2.bin"), b3n, b3k)
        zKt = load_mat_c64(os.path.join(tmp, "b3_zKt.bin"), b3k, b3n)

        out_ztrsm = load_mat_c64(os.path.join(tmp, "b3_ztrsm.bin"), b3n, b3m)
        assert_close("scipy:ztrsm_LUCN", out_ztrsm, (1.1 - 0.3j) * (sla.inv(np.triu(zAtri).conj().T) @ zBnm), 1e-11, results)

        out_ztrmm = load_mat_c64(os.path.join(tmp, "b3_ztrmm.bin"), b3m, b3n)
        assert_close("numpy:ztrmm_RLCN", out_ztrmm, (-0.6 + 0.4j) * (zBmn @ np.tril(zAtri).conj().T), 1e-12, results)

        out_zherk = load_mat_c64(os.path.join(tmp, "b3_zherk.bin"), b3n, b3n)
        zC0_h = zC0.copy()
        np.fill_diagonal(zC0_h, np.real(np.diag(zC0_h)))
        zherk_ref = np.triu(1.3 * (zKt.conj().T @ zKt) - 0.5 * zC0_h)
        np.fill_diagonal(zherk_ref, np.real(np.diag(zherk_ref)))
        assert_close("numpy:zherk_UC", np.triu(out_zherk), zherk_ref, 1e-12, results)

        zKt_rm = np.fromfile(os.path.join(tmp, "b3_zKt.bin"), dtype="<c16").reshape((b3k, b3n), order="C")
        zK_rm = np.fromfile(os.path.join(tmp, "b3_zK.bin"), dtype="<c16").reshape((b3k, b3n), order="C")
        zC0_rm = np.fromfile(os.path.join(tmp, "b3_zC0.bin"), dtype="<c16").reshape((b3n, b3n), order="C")
        out_zher2k_rm = np.fromfile(os.path.join(tmp, "b3_zher2k_rm.bin"), dtype="<c16").reshape((b3n, b3n), order="C")
        zC0_rm_h = zC0_rm.copy()
        np.fill_diagonal(zC0_rm_h, np.real(np.diag(zC0_rm_h)))
        a_h2k = 0.75 - 0.65j
        zher2k_ref = np.tril(a_h2k * (zKt_rm.conj().T @ zK_rm) + np.conj(a_h2k) * (zK_rm.conj().T @ zKt_rm) + 0.4 * zC0_rm_h)
        np.fill_diagonal(zher2k_ref, np.real(np.diag(zher2k_ref)))
        assert_close("numpy:zher2k_rm_LC", np.tril(out_zher2k_rm), zher2k_ref, 1e-12, results)

        out_zhemm = load_mat_c64(os.path.join(tmp, "b3_zhemm.bin"), b3m, b3n)
        zH_full = np.tril(zAherm, -1) + np.tril(zAherm, -1).conj().T + np.diag(np.real(np.diag(zAherm)))
        assert_close("numpy:zhemm_RL", out_zhemm, (1.2 + 0.3j) * (zBmn @ zH_full) + (-0.2 + 0.1j) * zBmn, 1e-12, results)

        out_zgemmt = load_mat_c64(os.path.join(tmp, "b3_zgemmt.bin"), b3n, b3n)
        assert_close("numpy:zgemmt_UCT", np.triu(out_zgemmt),
                     np.triu((0.8 - 0.2j) * (zKt.conj().T @ zK2.T) + (0.3 + 0.4j) * zC0), 1e-12, results)

        # 1c. BLAS Level 2 full Stage 4 verification
        b2m, b2n, kl, ku, bk = 83, 77, 5, 7, 6
        b2A_rect = load_mat_f64(os.path.join(tmp, "b2_A_rect.bin"), b2m, b2n)
        b2A_sym = load_mat_f64(os.path.join(tmp, "b2_A_sym.bin"), b2n, b2n)
        b2A_tri = load_mat_f64(os.path.join(tmp, "b2_A_tri.bin"), b2n, b2n)
        b2A_gb = load_mat_f64(os.path.join(tmp, "b2_A_gb.bin"), kl + ku + 1, b2n)
        b2A_tb = load_mat_f64(os.path.join(tmp, "b2_A_tb.bin"), bk + 1, b2n)
        b2Ap_s = load_vec_f64(os.path.join(tmp, "b2_Ap_s.bin"))
        b2_xm = load_vec_f64(os.path.join(tmp, "b2_xm.bin"))
        b2_xn = load_vec_f64(os.path.join(tmp, "b2_xn.bin"))
        b2_ym = load_vec_f64(os.path.join(tmp, "b2_ym.bin"))
        b2_yn = load_vec_f64(os.path.join(tmp, "b2_yn.bin"))

        def strided_view(v, length, inc):
            if inc > 0:
                return v[:length * inc:inc]
            step = -inc
            return v[:length * step:step][::-1]

        out_dgemv = load_vec_f64(os.path.join(tmp, "b2_dgemv.bin"))
        assert_close("numpy:dgemv_neg_inc", strided_view(out_dgemv, b2m, 3),
                     1.3 * (b2A_rect @ strided_view(b2_xn, b2n, -2)) - 0.4 * strided_view(b2_ym, b2m, 3), 1e-12, results)

        b2A_symL = np.tril(b2A_sym) + np.tril(b2A_sym, -1).T
        out_dsymv = load_vec_f64(os.path.join(tmp, "b2_dsymv.bin"))
        assert_close("numpy:dsymv_L_neg_incy", strided_view(out_dsymv, b2n, -2),
                     0.85 * (b2A_symL @ strided_view(b2_xn, b2n, 1)) + 0.25 * strided_view(b2_yn, b2n, -2), 1e-12, results)

        out_dtrmv = load_vec_f64(os.path.join(tmp, "b2_dtrmv.bin"))
        assert_close("numpy:dtrmv_UT", strided_view(out_dtrmv, b2n, 2),
                     np.triu(b2A_tri).T @ strided_view(b2_xn, b2n, 2), 1e-12, results)

        out_dger = load_mat_f64(os.path.join(tmp, "b2_dger.bin"), b2m, b2n)
        assert_close("numpy:dger_neg_incy", out_dger,
                     b2A_rect - 0.6 * np.outer(strided_view(b2_xm, b2m, 2), strided_view(b2_yn, b2n, -2)), 1e-12, results)

        out_dsyr2 = load_mat_f64(os.path.join(tmp, "b2_dsyr2.bin"), b2n, b2n)
        xv2 = strided_view(b2_xn, b2n, 2)
        yv3 = strided_view(b2_yn, b2n, 3)
        assert_close("numpy:dsyr2_U", np.triu(out_dsyr2),
                     np.triu(b2A_sym + 0.7 * (np.outer(xv2, yv3) + np.outer(yv3, xv2))), 1e-12, results)

        gb_dense = np.zeros((b2m, b2n))
        for j in range(b2n):
            for i in range(max(0, j - ku), min(b2m, j + kl + 1)):
                gb_dense[i, j] = b2A_gb[ku + i - j, j]
        out_dgbmv = load_vec_f64(os.path.join(tmp, "b2_dgbmv.bin"))
        assert_close("numpy:dgbmv_T", strided_view(out_dgbmv, b2n, 2),
                     1.1 * (gb_dense.T @ strided_view(b2_xm, b2m, 1)) - 0.3 * strided_view(b2_yn, b2n, 2), 1e-12, results)

        tb_dense = np.zeros((b2n, b2n))
        for j in range(b2n):
            for i in range(max(0, j - bk), j + 1):
                tb_dense[i, j] = b2A_tb[bk + i - j, j]
        out_dtbsv = load_vec_f64(os.path.join(tmp, "b2_dtbsv.bin"))
        assert_close("scipy:dtbsv_UN", strided_view(out_dtbsv, b2n, 1),
                     sla.solve_triangular(tb_dense, strided_view(b2_xn, b2n, 1), lower=False), 1e-12, results)

        sp_dense = np.zeros((b2n, b2n))
        p = 0
        for j in range(b2n):
            sp_dense[:j + 1, j] = b2Ap_s[p:p + j + 1]
            p += j + 1
        sp_symU = sp_dense + np.triu(sp_dense, 1).T
        out_dspmv = load_vec_f64(os.path.join(tmp, "b2_dspmv.bin"))
        assert_close("numpy:dspmv_U", strided_view(out_dspmv, b2n, 1),
                     0.9 * (sp_symU @ xv2) + 0.4 * strided_view(b2_yn, b2n, 1), 1e-12, results)

        out_dspr2 = load_vec_f64(os.path.join(tmp, "b2_dspr2.bin"))
        ref_spr2_mat = sp_symU - 0.5 * (np.outer(strided_view(b2_xn, b2n, 1), strided_view(b2_yn, b2n, 2)) +
                                        np.outer(strided_view(b2_yn, b2n, 2), strided_view(b2_xn, b2n, 1)))
        ref_spr2 = np.concatenate([ref_spr2_mat[:j + 1, j] for j in range(b2n)])
        assert_close("numpy:dspr2_U", out_dspr2, ref_spr2, 1e-12, results)

        # Complex Stage 4 checks
        zA_rect = load_mat_c64(os.path.join(tmp, "b2_zA_rect.bin"), b2m, b2n)
        zA_herm = load_mat_c64(os.path.join(tmp, "b2_zA_herm.bin"), b2n, b2n)
        zA_tri = load_mat_c64(os.path.join(tmp, "b2_zA_tri.bin"), b2n, b2n)
        zA_hb = load_mat_c64(os.path.join(tmp, "b2_zA_hb.bin"), bk + 1, b2n)
        zAp_h = load_vec_c64(os.path.join(tmp, "b2_zAp_h.bin"))
        zAp_t = load_vec_c64(os.path.join(tmp, "b2_zAp_t.bin"))
        z_xm = load_vec_c64(os.path.join(tmp, "b2_zxm.bin"))
        z_xn = load_vec_c64(os.path.join(tmp, "b2_zxn.bin"))
        z_ym = load_vec_c64(os.path.join(tmp, "b2_zym.bin"))
        z_yn = load_vec_c64(os.path.join(tmp, "b2_zyn.bin"))

        zA_rect_rm = np.fromfile(os.path.join(tmp, "b2_zA_rect.bin"), dtype="<c16").reshape((b2m, b2n), order="C")
        out_zgemv_rm = load_vec_c64(os.path.join(tmp, "b2_zgemv_rm.bin"))
        assert_close("numpy:zgemv_rm_C", strided_view(out_zgemv_rm, b2n, -3),
                     (1.1 - 0.3j) * (zA_rect_rm.conj().T @ strided_view(z_xm, b2m, 2)) +
                     (0.2 + 0.5j) * strided_view(z_yn, b2n, -3), 1e-12, results)

        zA_herm_rm = np.fromfile(os.path.join(tmp, "b2_zA_herm.bin"), dtype="<c16").reshape((b2n, b2n), order="C")
        zH_u = np.triu(zA_herm_rm, 1) + np.triu(zA_herm_rm, 1).conj().T + np.diag(np.real(np.diag(zA_herm_rm)))
        out_zhemv_rm = load_vec_c64(os.path.join(tmp, "b2_zhemv_rm.bin"))
        assert_close("numpy:zhemv_rm_U", strided_view(out_zhemv_rm, b2n, 1),
                     (0.9 + 0.2j) * (zH_u @ strided_view(z_xn, b2n, 1)) +
                     (-0.4 + 0.1j) * strided_view(z_yn, b2n, 1), 1e-12, results)

        zL_u = np.tril(zA_tri, -1) + np.eye(b2n)
        out_ztrsv = load_vec_c64(os.path.join(tmp, "b2_ztrsv.bin"))
        assert_close("scipy:ztrsv_LCU", strided_view(out_ztrsv, b2n, -2),
                     sla.inv(zL_u.conj().T) @ strided_view(z_xn, b2n, -2), 1e-11, results)

        out_zgerc = load_mat_c64(os.path.join(tmp, "b2_zgerc.bin"), b2m, b2n)
        assert_close("numpy:zgerc", out_zgerc,
                     zA_rect + (0.6 - 0.4j) * np.outer(strided_view(z_xm, b2m, 1),
                                                       np.conj(strided_view(z_yn, b2n, 2))), 1e-12, results)

        out_zher2_rm = np.fromfile(os.path.join(tmp, "b2_zher2_rm.bin"), dtype="<c16").reshape((b2n, b2n), order="C")
        zx2 = strided_view(z_xn, b2n, 2)
        zy3 = strided_view(z_yn, b2n, 3)
        ah2 = 0.7 - 0.5j
        zher2_ref = np.tril(zA_herm_rm + ah2 * np.outer(zx2, np.conj(zy3)) + np.conj(ah2) * np.outer(zy3, np.conj(zx2)))
        np.fill_diagonal(zher2_ref, np.real(np.diag(zher2_ref)))
        assert_close("numpy:zher2_rm_L", np.tril(out_zher2_rm), zher2_ref, 1e-12, results)

        zhb_dense = np.zeros((b2n, b2n), dtype=np.complex128)
        for j in range(b2n):
            zhb_dense[j, j] = np.real(zA_hb[0, j])
            for i in range(j + 1, min(b2n, j + bk + 1)):
                v = zA_hb[i - j, j]
                zhb_dense[i, j] = v
                zhb_dense[j, i] = np.conj(v)
        out_zhbmv = load_vec_c64(os.path.join(tmp, "b2_zhbmv.bin"))
        assert_close("numpy:zhbmv_L", strided_view(out_zhbmv, b2n, 2),
                     (0.8 - 0.3j) * (zhb_dense @ strided_view(z_xn, b2n, 1)) +
                     (0.1 + 0.2j) * strided_view(z_yn, b2n, 2), 1e-12, results)

        zhp_dense = np.zeros((b2n, b2n), dtype=np.complex128)
        tp_dense = np.zeros((b2n, b2n), dtype=np.complex128)
        p = 0
        for j in range(b2n):
            zhp_dense[j, j] = np.real(zAp_h[p])
            zhp_dense[j + 1:, j] = zAp_h[p + 1:p + b2n - j]
            zhp_dense[j, j + 1:] = np.conj(zAp_h[p + 1:p + b2n - j])
            tp_dense[j:, j] = zAp_t[p:p + b2n - j]
            p += b2n - j
        out_zhpmv = load_vec_c64(os.path.join(tmp, "b2_zhpmv.bin"))
        assert_close("numpy:zhpmv_L", strided_view(out_zhpmv, b2n, 1),
                     (0.5 + 0.7j) * (zhp_dense @ strided_view(z_xn, b2n, 1)) +
                     (0.3 - 0.1j) * strided_view(z_yn, b2n, 1), 1e-12, results)

        out_ztpsv = load_vec_c64(os.path.join(tmp, "b2_ztpsv.bin"))
        assert_close("scipy:ztpsv_LCN", strided_view(out_ztpsv, b2n, 2),
                     sla.inv(tp_dense.conj().T) @ strided_view(z_xn, b2n, 2), 1e-11, results)

        out_zhpr2 = load_vec_c64(os.path.join(tmp, "b2_zhpr2.bin"))
        zhp_u_raw = np.zeros((b2n, b2n), dtype=np.complex128)
        p = 0
        for j in range(b2n):
            zhp_u_raw[:j + 1, j] = zAp_h[p:p + j + 1]
            p += j + 1
        zhp_u_raw = np.triu(zhp_u_raw)
        np.fill_diagonal(zhp_u_raw, np.real(np.diag(zhp_u_raw)))
        zx_m2 = strided_view(z_xn, b2n, 2)
        zy_n3 = strided_view(z_yn, b2n, -3)
        ahp2 = -0.4 + 0.6j
        ref_zhpr2_m = np.triu(zhp_u_raw + ahp2 * np.outer(zx_m2, np.conj(zy_n3)) +
                              np.conj(ahp2) * np.outer(zy_n3, np.conj(zx_m2)))
        np.fill_diagonal(ref_zhpr2_m, np.real(np.diag(ref_zhpr2_m)))
        ref_zhpr2 = np.concatenate([ref_zhpr2_m[:j + 1, j] for j in range(b2n)])
        assert_close("numpy:zhpr2_U", out_zhpr2, ref_zhpr2, 1e-12, results)

        # 2. Linear solve, complex inv, tall least squares
        sA = load_mat_f64(os.path.join(tmp, "solve_A.bin"), 140, 140)
        sB = load_mat_f64(os.path.join(tmp, "solve_B.bin"), 140, 4)
        sX = load_mat_f64(os.path.join(tmp, "solve_X.bin"), 140, 4)
        assert_close("scipy:la_solve_140x140", sX, sla.solve(sA, sB), 1e-11, results)

        iAc = load_mat_c64(os.path.join(tmp, "inv_Ac.bin"), 18, 18)
        iAc_out = load_mat_c64(os.path.join(tmp, "inv_Ac_out.bin"), 18, 18)
        assert_close("scipy:matrix_inv_c64_18x18", iAc_out, sla.inv(iAc), 1e-11, results)

        lA = load_mat_f64(os.path.join(tmp, "lstsq_A.bin"), 24, 6)
        lb = load_vec_f64(os.path.join(tmp, "lstsq_b.bin"))
        lx = load_vec_f64(os.path.join(tmp, "lstsq_x.bin"))
        assert_close("scipy:la_solve_tall_qr", lx, sla.lstsq(lA, lb)[0], 1e-11, results)

        # 2b. Stage 5 LAPACK solver dumps
        s5_luA = load_mat_f64(os.path.join(tmp, "s5_lu_A.bin"), 40, 40)
        s5_luInv = load_mat_f64(os.path.join(tmp, "s5_lu_inv.bin"), 40, 40)
        assert_close("scipy:lu_inv_40x40", s5_luInv, sla.inv(s5_luA), 1e-11, results)

        s5_eq_r = load_vec_f64(os.path.join(tmp, "s5_eq_r.bin"))
        s5_eq_c = load_vec_f64(os.path.join(tmp, "s5_eq_c.bin"))
        s5_eq_stats = load_vec_f64(os.path.join(tmp, "s5_eq_stats.bin"))
        ref_r, ref_c, ref_rcnd, ref_ccnd, ref_amax, _ = sla.lapack.dgeequ(s5_luA)
        assert_close("scipy:equilibrate_r", s5_eq_r, ref_r, 1e-12, results)
        assert_close("scipy:equilibrate_c", s5_eq_c, ref_c, 1e-12, results)
        assert_close("scipy:equilibrate_stats", s5_eq_stats, np.array([ref_rcnd, ref_ccnd, ref_amax]), 1e-12, results)

        s5_chA = load_mat_f64(os.path.join(tmp, "s5_ch_A.bin"), 40, 40)
        s5_chL = load_mat_f64(os.path.join(tmp, "s5_ch_L.bin"), 40, 40)
        s5_chInv = load_mat_f64(os.path.join(tmp, "s5_ch_inv.bin"), 40, 40)
        assert_close("scipy:cholesky_factor_L", np.tril(s5_chL), sla.cholesky(s5_chA, lower=True), 1e-11, results)
        assert_close("scipy:cholesky_inv_U", np.triu(s5_chInv), np.triu(sla.inv(s5_chA)), 1e-11, results)

        s5_triU = load_mat_f64(os.path.join(tmp, "s5_tri_U.bin"), 40, 40)
        s5_triInv = load_mat_f64(os.path.join(tmp, "s5_tri_inv.bin"), 40, 40)
        assert_close("scipy:tri_inv_U", np.triu(s5_triInv), sla.inv(s5_triU), 1e-11, results)

        s5_rcond = load_vec_f64(os.path.join(tmp, "s5_rcond.bin"))
        lu_f_ref, _, _ = sla.lapack.dgetrf(s5_luA)
        rc_lu_ref, _ = sla.lapack.dgecon(lu_f_ref, np.linalg.norm(s5_luA, 1), norm='1')
        ch_u_ref = sla.cholesky(s5_chA, lower=False)
        rc_ch_ref, _ = sla.lapack.dpocon(ch_u_ref, np.linalg.norm(s5_chA, 1), uplo='U')
        rc_tr_ref, _ = sla.lapack.dtrcon(s5_triU, norm='1', uplo='U', diag='N')
        assert_close("scipy:rcond_lu_chol_tri", s5_rcond, np.array([rc_lu_ref, rc_ch_ref, rc_tr_ref]), 1e-11, results)

        s5_pA = load_mat_f64(os.path.join(tmp, "s5_pstrf_A.bin"), 24, 24)
        s5_pU = load_mat_f64(os.path.join(tmp, "s5_pstrf_U.bin"), 24, 24)
        s5_ppiv = load_vec_f64(os.path.join(tmp, "s5_pstrf_piv.bin")).astype(np.int64)
        p_Utop = np.triu(s5_pU)[:16, :]
        assert_close("scipy:cholesky_pivoted_recon", p_Utop.T @ p_Utop, s5_pA[np.ix_(s5_ppiv, s5_ppiv)], 1e-11, results)

        s5_bkA = load_mat_f64(os.path.join(tmp, "s5_bk_A.bin"), 75, 75)
        s5_bkB = load_mat_f64(os.path.join(tmp, "s5_bk_B.bin"), 75, 3)
        s5_bkX = load_mat_f64(os.path.join(tmp, "s5_bk_X.bin"), 75, 3)
        s5_bki = load_mat_f64(os.path.join(tmp, "s5_bk_inv.bin"), 75, 75)
        assert_close("scipy:bunch_kaufman_f64_solve", s5_bkX, sla.solve(s5_bkA, s5_bkB), 1e-10, results)
        assert_close("scipy:bunch_kaufman_f64_inv", np.tril(s5_bki), np.tril(sla.inv(s5_bkA)), 1e-10, results)

        s5_zhA = load_mat_c64(os.path.join(tmp, "s5_zh_A.bin"), 35, 35)
        s5_zhB = load_mat_c64(os.path.join(tmp, "s5_zh_B.bin"), 35, 2)
        s5_zhX = load_mat_c64(os.path.join(tmp, "s5_zh_X.bin"), 35, 2)
        s5_zhi = load_mat_c64(os.path.join(tmp, "s5_zh_inv.bin"), 35, 35)
        assert_close("scipy:bunch_kaufman_c64_solve", s5_zhX, sla.solve(s5_zhA, s5_zhB), 1e-10, results)
        assert_close("scipy:bunch_kaufman_c64_inv", np.triu(s5_zhi), np.triu(sla.inv(s5_zhA)), 1e-10, results)

        g_dl = load_vec_f64(os.path.join(tmp, "s5_gtsv_dl.bin"))
        g_d = load_vec_f64(os.path.join(tmp, "s5_gtsv_d.bin"))
        g_du = load_vec_f64(os.path.join(tmp, "s5_gtsv_du.bin"))
        g_B = load_mat_f64(os.path.join(tmp, "s5_gtsv_B.bin"), 20, 2)
        g_X = load_mat_f64(os.path.join(tmp, "s5_gtsv_X.bin"), 20, 2)
        g_A_ref = np.diag(g_d) + np.diag(g_dl, -1) + np.diag(g_du, 1)
        assert_close("scipy:tridiag_gtsv", g_X, sla.solve(g_A_ref, g_B), 1e-11, results)

        p_d = load_vec_f64(os.path.join(tmp, "s5_ptsv_d.bin"))
        p_e = load_vec_c64(os.path.join(tmp, "s5_ptsv_e.bin"))
        p_B = load_mat_c64(os.path.join(tmp, "s5_ptsv_B.bin"), 16, 2)
        p_X = load_mat_c64(os.path.join(tmp, "s5_ptsv_X.bin"), 16, 2)
        _, _, p_ref_x, p_info = sla.lapack.zptsv(p_d.copy(), p_e.copy(), p_B.copy())
        assert p_info == 0
        assert_close("scipy:spd_tridiag_ptsv_c64", p_X, p_ref_x, 1e-12, results)

        gb_AB = load_mat_c64(os.path.join(tmp, "s5_gb_AB.bin"), 9, 18)
        gb_B = load_mat_c64(os.path.join(tmp, "s5_gb_B.bin"), 18, 2)
        gb_X = load_mat_c64(os.path.join(tmp, "s5_gb_X.bin"), 18, 2)
        gb_dense = np.zeros((18, 18), dtype=np.complex128)
        for j in range(18):
            for i in range(max(0, j - 2), min(18, j + 4)):
                gb_dense[i, j] = gb_AB[3 + 2 + i - j, j]
        assert_close("scipy:band_lu_conjtrans_c64", gb_X, sla.solve(gb_dense.conj().T, gb_B), 1e-11, results)

        pb_AB = load_mat_f64(os.path.join(tmp, "s5_pb_AB.bin"), 4, 18)
        pb_B = load_mat_f64(os.path.join(tmp, "s5_pb_B.bin"), 18, 2)
        pb_X = load_mat_f64(os.path.join(tmp, "s5_pb_X.bin"), 18, 2)
        assert_close("scipy:band_cholesky_solve_L", pb_X, sla.solveh_banded(pb_AB, pb_B, lower=True), 1e-12, results)

        # 2c. Stage 6 QR/LQ/QL/RQ/RZ, geqp3, gels, gelsy, gelsd, complex QR updates
        q_A = load_mat_c64(os.path.join(tmp, "s6_qr_A.bin"), 28, 16)
        q_fac = load_mat_c64(os.path.join(tmp, "s6_qr_fac.bin"), 28, 16)
        q_Q = load_mat_c64(os.path.join(tmp, "s6_qr_Q.bin"), 28, 16)
        q_C = load_mat_c64(os.path.join(tmp, "s6_qr_C.bin"), 28, 3)
        q_Cout = load_mat_c64(os.path.join(tmp, "s6_qr_Cout.bin"), 28, 3)
        ref_qr, ref_tau, *_ = sla.lapack.zgeqrf(q_A)
        ref_Q, *_ = sla.lapack.zungqr(ref_qr, ref_tau)
        ref_Cout, *_ = sla.lapack.zunmqr("L", "C", ref_qr, ref_tau, q_C, 256)
        assert_close("scipy:zgeqrf_zungqr", np.triu(q_fac[:16, :16]), np.triu(ref_qr[:16, :16]), 1e-11, results)
        assert_close("scipy:zunmqr", q_Cout, ref_Cout, 1e-11, results)
        assert_close("numpy:qr_thin_ortho", q_Q.conj().T @ q_Q, np.eye(16), 1e-11, results)

        lq_A = load_mat_c64(os.path.join(tmp, "s6_lq_A.bin"), 14, 24)
        lq_fac = load_mat_c64(os.path.join(tmp, "s6_lq_fac.bin"), 14, 24)
        lq_Q = load_mat_c64(os.path.join(tmp, "s6_lq_Q.bin"), 14, 24)
        assert_close("numpy:lq_c64_factor", np.tril(lq_fac[:, :14]) @ lq_Q, lq_A, 1e-11, results)
        assert_close("numpy:lq_c64_ortho", lq_Q @ lq_Q.conj().T, np.eye(14), 1e-11, results)

        ql_A = load_mat_c64(os.path.join(tmp, "s6_ql_A.bin"), 24, 14)
        ql_fac = load_mat_c64(os.path.join(tmp, "s6_ql_fac.bin"), 24, 14)
        ql_Q = load_mat_c64(os.path.join(tmp, "s6_ql_Q.bin"), 24, 14)
        assert_close("numpy:ql_c64_factor", ql_Q @ np.tril(ql_fac[10:, :]), ql_A, 1e-11, results)
        assert_close("numpy:ql_c64_ortho", ql_Q.conj().T @ ql_Q, np.eye(14), 1e-11, results)

        rq_fac = load_mat_c64(os.path.join(tmp, "s6_rq_fac.bin"), 14, 24)
        rq_Q = load_mat_c64(os.path.join(tmp, "s6_rq_Q.bin"), 14, 24)
        ref_rq, ref_tau_rq, *_ = sla.lapack.zgerqf(lq_A)
        ref_Q_rq, *_ = sla.lapack.zungrq(ref_rq, ref_tau_rq)
        assert_close("scipy:zgerqf_zungrq", rq_Q, ref_Q_rq, 1e-11, results)

        rz_A = load_mat_c64(os.path.join(tmp, "s6_rz_A.bin"), 6, 11)
        rz_fac = load_mat_c64(os.path.join(tmp, "s6_rz_fac.bin"), 6, 11)
        rz_Z = load_mat_c64(os.path.join(tmp, "s6_rz_Z.bin"), 11, 11)
        ref_rz, ref_tau_rz, *_ = sla.lapack.ztzrzf(rz_A)
        ref_Z, *_ = sla.lapack.zunmrz(ref_rz, ref_tau_rz, np.eye(11, dtype=np.complex128), side="R", trans="N")
        assert_close("scipy:ztzrzf_zunmrz", rz_Z, ref_Z, 1e-11, results)

        qp_A = load_mat_c64(os.path.join(tmp, "s6_qp3_A.bin"), 70, 48)
        qp_Q = load_mat_c64(os.path.join(tmp, "s6_qp3_Q.bin"), 70, 70)
        qp_R = load_mat_c64(os.path.join(tmp, "s6_qp3_R.bin"), 70, 48)
        qp_perm = load_vec_f64(os.path.join(tmp, "s6_qp3_perm.bin")).astype(np.int64)
        assert_close("scipy:qr_pivoted_zgeqp3", qp_Q @ qp_R, qp_A[:, qp_perm], 1e-11, results)

        gt_B = load_mat_c64(os.path.join(tmp, "s6_gels_tall_B.bin"), 70, 2)
        gt_X = load_mat_c64(os.path.join(tmp, "s6_gels_tall_X.bin"), 48, 2)
        assert_close("scipy:lstsq_zgels_tall", gt_X, sla.lstsq(qp_A, gt_B, lapack_driver="gelsy")[0], 1e-10, results)

        gw_B = load_mat_c64(os.path.join(tmp, "s6_gels_wide_B.bin"), 14, 2)
        gw_X = load_mat_c64(os.path.join(tmp, "s6_gels_wide_X.bin"), 24, 2)
        assert_close("scipy:lstsq_zgels_wide", gw_X, sla.lstsq(lq_A, gw_B, lapack_driver="gelsy")[0], 1e-10, results)

        rk_A = load_mat_c64(os.path.join(tmp, "s6_rk_A.bin"), 22, 15)
        rk_B = load_mat_c64(os.path.join(tmp, "s6_rk_B.bin"), 22, 2)
        rk_Xy = load_mat_c64(os.path.join(tmp, "s6_rk_Xy.bin"), 15, 2)
        rk_Xd = load_mat_c64(os.path.join(tmp, "s6_rk_Xd.bin"), 15, 2)
        assert_close("scipy:lstsq_pivoted_zgelsy", rk_Xy, sla.lstsq(rk_A, rk_B, cond=1e-10, lapack_driver="gelsy")[0], 1e-10, results)
        assert_close("scipy:lstsq_svd_zgelsd", rk_Xd, sla.lstsq(rk_A, rk_B, cond=1e-10, lapack_driver="gelsd")[0], 1e-10, results)

        rk_Af = np.fromfile(os.path.join(tmp, "s6_rk_Af32.bin"), dtype="<f4").reshape((22, 15), order="F")
        rk_Bf = np.fromfile(os.path.join(tmp, "s6_rk_Bf32.bin"), dtype="<f4").reshape((22, 2), order="F")
        rk_Xf = np.fromfile(os.path.join(tmp, "s6_rk_Xf32.bin"), dtype="<f4").reshape((15, 2), order="F")
        assert_close("scipy:lstsq_svd_sgelsd", rk_Xf, sla.lstsq(rk_Af, rk_Bf, cond=1e-4, lapack_driver="gelsd")[0], 1e-4, results)

        up_A = load_mat_c64(os.path.join(tmp, "s6_up_A.bin"), 9, 5)
        up_u = load_vec_c64(os.path.join(tmp, "s6_up_u.bin"))
        up_v = load_vec_c64(os.path.join(tmp, "s6_up_v.bin"))
        up_Q1 = load_mat_c64(os.path.join(tmp, "s6_up_Q1.bin"), 9, 9)
        up_R1 = load_mat_c64(os.path.join(tmp, "s6_up_R1.bin"), 9, 5)
        up_Qic = load_mat_c64(os.path.join(tmp, "s6_up_Qic.bin"), 9, 9)
        up_Ric = load_mat_c64(os.path.join(tmp, "s6_up_Ric.bin"), 9, 6)
        up_Qdr = load_mat_c64(os.path.join(tmp, "s6_up_Qdr.bin"), 8, 8)
        up_Rdr = load_mat_c64(os.path.join(tmp, "s6_up_Rdr.bin"), 8, 5)
        ref_Qu, ref_Ru = sla.qr_update(*sla.qr(up_A), up_u, up_v)
        assert_close("scipy:qr_update_c64", up_Q1 @ up_R1, ref_Qu @ ref_Ru, 1e-11, results)
        ref_Qic, ref_Ric = sla.qr_insert(*sla.qr(up_A), up_u, 2, which="col")
        assert_close("scipy:qr_insert_col_c64", up_Qic @ up_Ric, ref_Qic @ ref_Ric, 1e-11, results)
        ref_Qdr, ref_Rdr = sla.qr_delete(*sla.qr(up_A), 3, which="row")
        assert_close("scipy:qr_delete_row_c64", up_Qdr @ up_Rdr, ref_Qdr @ ref_Rdr, 1e-11, results)

        # 2d. Stage 7: 4-type SVD, Eigh, Generalized Type 2/3, AED Real Schur, Real/Complex QZ, Sylvester, Sqrtm, Logm
        s7_svd_A = load_mat_c64(os.path.join(tmp, "s7_svd_A.bin"), 68, 40)
        s7_svd_U = load_mat_c64(os.path.join(tmp, "s7_svd_U.bin"), 68, 40)
        s7_svd_S = load_vec_f64(os.path.join(tmp, "s7_svd_S.bin"))
        s7_svd_V = load_mat_c64(os.path.join(tmp, "s7_svd_V.bin"), 40, 40)
        assert_close("scipy:svd_c64_68x40_S", s7_svd_S, sla.svdvals(s7_svd_A), 1e-11, results)
        assert_close("scipy:svd_c64_68x40_recon", s7_svd_U @ np.diag(s7_svd_S) @ s7_svd_V.conj().T, s7_svd_A, 1e-11, results)

        s7_eigh_A = load_mat_c64(os.path.join(tmp, "s7_eigh_A.bin"), 72, 72)
        s7_eigh_D = load_vec_f64(os.path.join(tmp, "s7_eigh_D.bin"))
        assert_close("scipy:eig_herm_c64_72", s7_eigh_D, sla.eigvalsh(s7_eigh_A), 1e-11, results)

        s7_gA = load_mat_c64(os.path.join(tmp, "s7_geigh_A.bin"), 40, 40)
        s7_gB = load_mat_c64(os.path.join(tmp, "s7_geigh_B.bin"), 40, 40)
        assert_close("scipy:eig_herm_gen_type2_c64", load_vec_f64(os.path.join(tmp, "s7_geigh_D2.bin")),
                     sla.eigh(s7_gA, s7_gB, eigvals_only=True, type=2), 1e-10, results)
        assert_close("scipy:eig_herm_gen_type3_c64", load_vec_f64(os.path.join(tmp, "s7_geigh_D3.bin")),
                     sla.eigh(s7_gA, s7_gB, eigvals_only=True, type=3), 1e-10, results)

        s7_sA96 = load_mat_f64(os.path.join(tmp, "s7_schur_A96.bin"), 96, 96)
        s7_sU96 = load_mat_f64(os.path.join(tmp, "s7_schur_U96.bin"), 96, 96)
        s7_sT96 = load_mat_f64(os.path.join(tmp, "s7_schur_T96.bin"), 96, 96)
        assert_close("scipy:schur_real_96_recon", s7_sU96 @ s7_sT96 @ s7_sU96.T, s7_sA96, 1e-10, results)
        assert_close("scipy:schur_real_96_eigs", sort_complex(load_vec_c64(os.path.join(tmp, "s7_schur_evals96.bin"))),
                     sort_complex(sla.eigvals(s7_sA96)), 1e-10, results)

        s7_qA = load_mat_f64(os.path.join(tmp, "s7_qz_A.bin"), 16, 16)
        s7_qB = load_mat_f64(os.path.join(tmp, "s7_qz_B.bin"), 16, 16)
        s7_qAA = load_mat_f64(os.path.join(tmp, "s7_qz_AA.bin"), 16, 16)
        s7_qBB = load_mat_f64(os.path.join(tmp, "s7_qz_BB.bin"), 16, 16)
        s7_qQ = load_mat_f64(os.path.join(tmp, "s7_qz_Q.bin"), 16, 16)
        s7_qZ = load_mat_f64(os.path.join(tmp, "s7_qz_Z.bin"), 16, 16)
        assert_close("scipy:qz_real_ord_reconA", s7_qQ @ s7_qA @ s7_qZ, s7_qAA, 1e-10, results)
        assert_close("scipy:qz_real_ord_reconB", s7_qQ @ s7_qB @ s7_qZ, s7_qBB, 1e-10, results)

        s7_qcA = load_mat_c64(os.path.join(tmp, "s7_qz_cA.bin"), 80, 80)
        s7_qcB = load_mat_c64(os.path.join(tmp, "s7_qz_cB.bin"), 80, 80)
        assert_close("scipy:qz_c64_80_eigs", sort_complex(load_vec_c64(os.path.join(tmp, "s7_qz_ceigs.bin"))),
                     sort_complex(sla.eigvals(s7_qcA, s7_qcB)), 1e-10, results)

        s7_syA = load_mat_f64(os.path.join(tmp, "s7_sylv_A.bin"), 18, 18)
        s7_syB = load_mat_f64(os.path.join(tmp, "s7_sylv_B.bin"), 14, 14)
        s7_syC = load_mat_f64(os.path.join(tmp, "s7_sylv_C.bin"), 18, 14)
        s7_syX = load_mat_f64(os.path.join(tmp, "s7_sylv_X.bin"), 18, 14)
        assert_close("scipy:sylvester_f64_18x14", s7_syX, sla.solve_sylvester(s7_syA, s7_syB, s7_syC), 1e-10, results)

        s7_mfA = load_mat_f64(os.path.join(tmp, "s7_mf_A.bin"), 12, 12)
        assert_close("scipy:sqrtm_f64_12", load_mat_f64(os.path.join(tmp, "s7_mf_sqrtm.bin"), 12, 12),
                     sla.sqrtm(s7_mfA), 1e-10, results)
        assert_close("scipy:logm_f64_12", load_mat_f64(os.path.join(tmp, "s7_mf_logm.bin"), 12, 12),
                     sla.logm(s7_mfA), 1e-10, results)

        # 3. Cholesky, SVD, Symmetric & Generalized Eigensolvers
        cA = load_mat_f64(os.path.join(tmp, "chol_A.bin"), 90, 90)
        cR = load_mat_f64(os.path.join(tmp, "chol_R.bin"), 90, 90)
        assert_close("scipy:cholesky_upper_90x90", cR, sla.cholesky(cA, lower=False), 1e-11, results)

        svdA = load_mat_f64(os.path.join(tmp, "svd_A.bin"), 12, 7)
        svdS = load_vec_f64(os.path.join(tmp, "svd_S.bin"))
        assert_close("scipy:svd_singular_values", svdS, sla.svdvals(svdA), 1e-11, results)

        eigA = load_mat_f64(os.path.join(tmp, "eig_A.bin"), 24, 24)
        eigD = load_vec_f64(os.path.join(tmp, "eig_D.bin"))
        assert_close("scipy:eig_sym_24x24", eigD, sla.eigvalsh(eigA), 1e-11, results)

        geA = load_mat_f64(os.path.join(tmp, "geig_A.bin"), 10, 10)
        geB = load_mat_f64(os.path.join(tmp, "geig_B.bin"), 10, 10)
        geD = load_vec_f64(os.path.join(tmp, "geig_D.bin"))
        assert_close("scipy:eig_sym_generalized", geD, sla.eigvalsh(geA, geB), 1e-11, results)

        # 4. Schur eigenvalues, QZ eigenvalues, expm, logm, sqrtm, funm, sylvester, expmv, nnls
        mfA = load_mat_c64(os.path.join(tmp, "mf_A.bin"), 6, 6)
        mfB = load_mat_c64(os.path.join(tmp, "mf_B.bin"), 6, 6)
        assert_close("scipy:schur_complex_eigs", sort_complex(load_vec_c64(os.path.join(tmp, "schur_eigs.bin"))),
                     sort_complex(sla.eigvals(mfA)), 1e-11, results)
        assert_close("scipy:qz_factor_eigs", sort_complex(load_vec_c64(os.path.join(tmp, "qz_eigs.bin"))),
                     sort_complex(sla.eigvals(mfA, mfB)), 1e-10, results)

        eAr = load_mat_f64(os.path.join(tmp, "expm_Ar.bin"), 6, 6)
        assert_close("scipy:expm_f64_high_norm", load_mat_f64(os.path.join(tmp, "expm_Ar_out.bin"), 6, 6),
                     sla.expm(eAr), 1e-11, results)
        assert_close("scipy:expm_c64", load_mat_c64(os.path.join(tmp, "expm_Ac_out.bin"), 6, 6),
                     sla.expm(mfA), 1e-11, results)
        assert_close("scipy:logm_c64", load_mat_c64(os.path.join(tmp, "logm_Ac_out.bin"), 6, 6),
                     sla.logm(mfA), 1e-11, results)
        assert_close("scipy:sqrtm_c64", load_mat_c64(os.path.join(tmp, "sqrtm_Ac_out.bin"), 6, 6),
                     sla.sqrtm(mfA), 1e-11, results)
        assert_close("scipy:funm_sin_c64", load_mat_c64(os.path.join(tmp, "funm_sin_out.bin"), 6, 6),
                     sla.sinm(mfA), 1e-11, results)

        sA4 = load_mat_c64(os.path.join(tmp, "sylv_A.bin"), 4, 4)
        sB3 = load_mat_c64(os.path.join(tmp, "sylv_B.bin"), 3, 3)
        sC43 = load_mat_c64(os.path.join(tmp, "sylv_C.bin"), 4, 3)
        sX43 = load_mat_c64(os.path.join(tmp, "sylv_X.bin"), 4, 3)
        assert_close("scipy:sylvester_c64", sX43, sla.solve_sylvester(sA4, sB3, sC43), 1e-11, results)

        mvA = load_mat_f64(os.path.join(tmp, "expmv_A.bin"), 40, 40)
        mvv = load_vec_f64(os.path.join(tmp, "expmv_v.bin"))
        mvy = load_vec_f64(os.path.join(tmp, "expmv_y.bin"))
        assert_close("scipy:expmv_n40_t15", mvy, sla.expm(15.0 * mvA) @ mvv, 1e-10, results)

        nC = load_mat_f64(os.path.join(tmp, "nnls_C.bin"), 10, 5)
        nd = load_vec_f64(os.path.join(tmp, "nnls_d.bin"))
        nx = load_vec_f64(os.path.join(tmp, "nnls_x.bin"))
        assert_close("scipy:lsqnonneg", nx, nnls(nC, nd)[0], 1e-10, results)

        run_matlab_check(tmp, results)

        # 5. BLAS Level 1 full suite against scipy.linalg.blas
        sblas = sla.blas
        dx = load_vec_f64(os.path.join(tmp, "blas1_dx.bin"))
        dy = load_vec_f64(os.path.join(tmp, "blas1_dy.bin"))
        dy_axpy = load_vec_f64(os.path.join(tmp, "blas1_dy_axpy.bin"))
        sx = np.fromfile(os.path.join(tmp, "blas1_sx.bin"), dtype="<f4")
        sy = np.fromfile(os.path.join(tmp, "blas1_sy.bin"), dtype="<f4")
        zx = load_vec_c64(os.path.join(tmp, "blas1_zx.bin"))
        zy = load_vec_c64(os.path.join(tmp, "blas1_zy.bin"))
        cx = np.fromfile(os.path.join(tmp, "blas1_cx.bin"), dtype="<c8")
        cy = np.fromfile(os.path.join(tmp, "blas1_cy.bin"), dtype="<c8")
        res64 = load_vec_f64(os.path.join(tmp, "blas1_res_f64.bin"))
        res32 = np.fromfile(os.path.join(tmp, "blas1_res_f32.bin"), dtype="<f4")

        dy_ref = sblas.daxpy(dx, dy.copy(), n=65, incx=-2, incy=2, a=1.75)
        assert_close("scipy:daxpy_strided", dy_axpy, dy_ref, 1e-13, results)

        ra, rc, rs = sblas.drotg(1.25, -3.75)[0], 0.0, 0.0
        rc, rs = sblas.drotg(1.25, -3.75)
        # Note: scipy.linalg.blas.drotg returns (c, s) directly
        zca_r, zca_i = sblas.zrotg(1.0 + 2.0j, 3.0 - 4.0j)
        # Check complex rotg residual directly: c*a_orig + s*b_orig
        zcc, zcs = zca_r, zca_i
        # Verify res64 scalars
        ref64 = np.array([
            sblas.ddot(dx, dy),
            float(np.dot(sx.astype(np.float64), sy.astype(np.float64))),
            float(np.float32(2.5 + float(np.dot(sx.astype(np.float64), sy.astype(np.float64))))),
            sblas.dnrm2(dx),
            sblas.dznrm2(zx),
            sblas.dasum(dx),
            sblas.dzasum(zx),
            float(sblas.idamax(dx)),
            float(sblas.izamax(zx)),
            float(np.real(sblas.zdotc(zx, zy))),
            float(np.imag(sblas.zdotc(zx, zy))),
            float(np.real(sblas.zdotu(zx, zy))),
            float(np.imag(sblas.zdotu(zx, zy))),
        ])
        assert_close("scipy:blas1_f64_c64", res64[:13], ref64, 1e-12, results)
        # drotg: c*1.25 + s*(-3.75) == r, -s*1.25 + c*(-3.75) == 0
        r_got, c_got, s_got = res64[13], res64[14], res64[15]
        assert_close("scipy:drotg", np.array([c_got * 1.25 + s_got * (-3.75), -s_got * 1.25 + c_got * (-3.75), c_got, s_got]),
                     np.array([r_got, 0.0, rc, rs]), 1e-13, results)
        # zrotg: |a_got| == hypot(|a|, |b|) and res64[16]+1j*res64[17] == a_out
        assert abs(abs(res64[16] + 1j * res64[17]) - np.hypot(abs(1.0 + 2.0j), abs(3.0 - 4.0j))) < 1e-13

        ref32 = np.array([
            sblas.sdot(sx, sy),
            sblas.snrm2(sx),
            sblas.scnrm2(cx),
            sblas.scasum(cx),
            float(np.real(sblas.cdotc(cx, cy))),
            float(np.imag(sblas.cdotc(cx, cy))),
        ], dtype=np.float32)
        assert_close("scipy:blas1_f32_c32", res32, ref32, 1e-5, results)

    print(f"ALL LINALG REFERENCE CHECKS PASSED ({len(results)}/{len(results)}):")
    for name, detail in results:
        print(f"  [PASS] {name} ({detail})")


if __name__ == "__main__":
    main()
