#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/core.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "keel/memory.h"

namespace keel::linalg {

Result<usize> svd_sketch(
    MatRef<f64> a,
    MatRef<f64> omega,
    f64 tol,
    MutMatRef<f64> u_out,
    MutArrayRef<f64> s_out,
    MutMatRef<f64> v_out,
    Allocator* alloc
) {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize l = omega.cols();
    const usize min_mn = keel::min(m, n);

    if (omega.rows() != n || l > min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (u_out.rows() != m || u_out.cols() < l || s_out.size() < l || v_out.rows() != n || v_out.cols() < l) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (min_mn == 0 || l == 0) {
        return usize{0};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    // 1. Y (m x l) = A * Omega
    Array<f64> y(m * l, sa);
    blas::gemm(
        MatrixTranspose::NoTrans,
        MatrixTranspose::NoTrans,
        m,
        l,
        n,
        1.0,
        a.data(),
        m,
        omega.data(),
        n,
        0.0,
        y.data(),
        m
    );

    // 2. Thin QR of Y -> Q (m x l) in-place in y
    Array<f64> tau(l, sa);
    lapack::qr_factor(m, l, y.data(), m, tau.data(), sa);
    lapack::qr_generate(m, l, l, y.data(), m, tau.data(), sa);

    // 3. B (l x n) = Q^T * A
    Array<f64> b(l * n, sa);
    blas::gemm(
        MatrixTranspose::Trans,
        MatrixTranspose::NoTrans,
        l,
        n,
        m,
        1.0,
        y.data(),
        m,
        a.data(),
        m,
        0.0,
        b.data(),
        l
    );

    // 4. Thin SVD of B (l x n, l <= n): B = Ub * diag(s) * V^T
    Array<f64> ub(l * l, sa);
    if (!lapack::svd(SvdJob::Thin, l, n, b.data(), l, s_out.data(), ub.data(), l, v_out.data(), n, sa)) {
        return Error{ErrorCode::NotConverged};
    }

    // 5. Truncate rank by relative tolerance
    const f64 cutoff = tol * s_out[0];
    usize rank = 0;
    for (usize i = 0; i < l; ++i) {
        if (s_out[i] >= cutoff) {
            ++rank;
        }
    }
    if (rank == 0) {
        rank = 1;
    }

    // 6. U_r (m x rank) = Q (m x l) * Ub(:, 0:rank)
    blas::gemm(
        MatrixTranspose::NoTrans,
        MatrixTranspose::NoTrans,
        m,
        rank,
        l,
        1.0,
        y.data(),
        m,
        ub.data(),
        l,
        0.0,
        u_out.data(),
        m
    );

    return rank;
}

Error svd_append(
    MatRef<f64> u,
    MatRef<f64> s_mat,
    MatRef<f64> v,
    MatRef<f64> a_new,
    MutMatRef<f64> u_out,
    MutArrayRef<f64> s_out,
    MutMatRef<f64> v_out,
    Allocator* alloc
) {
    const usize m = u.rows();
    const usize k = u.cols();
    const usize n = v.rows();
    const usize p = a_new.cols();
    const usize dim = k + p;
    const usize n_new = n + p;

    if (a_new.rows() != m || s_mat.rows() != k || s_mat.cols() != k || v.cols() != k || m < p) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (u_out.rows() != m || u_out.cols() != dim || s_out.size() < dim || v_out.rows() != n_new || v_out.cols() != dim) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (dim == 0) {
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    // 1. m_k (k x p) = U^T * A_new
    Array<f64> m_k(k * p, 0.0, sa);
    if (m > 0 && k > 0 && p > 0) {
        blas::gemm(
            MatrixTranspose::Trans,
            MatrixTranspose::NoTrans,
            k,
            p,
            m,
            1.0,
            u.data(),
            m,
            a_new.data(),
            m,
            0.0,
            m_k.data(),
            k
        );
    }

    // 2. P (m x p) = A_new - U * m_k
    Array<f64> p_mat(m * p, sa);
    if (m * p > 0) {
        keel::copy_n(a_new.data(), m * p, p_mat.data());
    }
    if (m > 0 && p > 0 && k > 0) {
        blas::gemm(
            MatrixTranspose::NoTrans,
            MatrixTranspose::NoTrans,
            m,
            p,
            k,
            -1.0,
            u.data(),
            m,
            m_k.data(),
            k,
            1.0,
            p_mat.data(),
            m
        );
    }

    // 3. Thin QR of P (m x p, m >= p): Qp (m x p) in p_mat, Rp (p x p)
    Array<f64> r_p(p * p, 0.0, sa);
    if (m > 0 && p > 0) {
        Array<f64> tau(p, sa);
        lapack::qr_factor(m, p, p_mat.data(), m, tau.data(), sa);
        for (usize j = 0; j < p; ++j) {
            for (usize i = 0; i <= j; ++i) {
                r_p[i + j * p] = p_mat[i + j * m];
            }
        }
        lapack::qr_generate(m, p, p, p_mat.data(), m, tau.data(), sa);
    }

    // 4. Block matrix K (dim x dim) = [S, m_k; 0, R_p]
    Array<f64> k_mat(dim * dim, 0.0, sa);
    for (usize j = 0; j < k; ++j) {
        for (usize i = 0; i < k; ++i) {
            k_mat[i + j * dim] = s_mat(i, j);
        }
    }
    for (usize j = 0; j < p; ++j) {
        for (usize i = 0; i < k; ++i) {
            k_mat[i + (k + j) * dim] = m_k[i + j * k];
        }
        for (usize i = 0; i < p; ++i) {
            k_mat[(k + i) + (k + j) * dim] = r_p[i + j * p];
        }
    }

    // 5. Full SVD of K (dim x dim): K = Uk * diag(s_out) * Vk^T
    Array<f64> uk(dim * dim, sa);
    Array<f64> vk(dim * dim, sa);
    if (!lapack::svd(SvdJob::All, dim, dim, k_mat.data(), dim, s_out.data(), uk.data(), dim, vk.data(), dim, sa)) {
        return Error{ErrorCode::NotConverged};
    }

    // 6. U_out (m x dim) = U * Uk(0:k, :) + Qp * Uk(k:dim, :)
    if (m > 0) {
        keel::fill_n(u_out.data(), m * dim, 0.0);
        if (k > 0) {
            blas::gemm(
                MatrixTranspose::NoTrans,
                MatrixTranspose::NoTrans,
                m,
                dim,
                k,
                1.0,
                u.data(),
                m,
                uk.data(),
                dim,
                0.0,
                u_out.data(),
                m
            );
        }
        if (p > 0) {
            blas::gemm(
                MatrixTranspose::NoTrans,
                MatrixTranspose::NoTrans,
                m,
                dim,
                p,
                1.0,
                p_mat.data(),
                m,
                uk.data() + k,
                dim,
                1.0,
                u_out.data(),
                m
            );
        }
    }

    // 7. V_out ((n+p) x dim) = [V, 0; 0, I_p] * Vk
    if (n_new > 0) {
        keel::fill_n(v_out.data(), n_new * dim, 0.0);
        if (n > 0 && k > 0) {
            blas::gemm(
                MatrixTranspose::NoTrans,
                MatrixTranspose::NoTrans,
                n,
                dim,
                k,
                1.0,
                v.data(),
                n,
                vk.data(),
                dim,
                0.0,
                v_out.data(),
                n_new
            );
        }
        for (usize j = 0; j < dim; ++j) {
            for (usize i = 0; i < p; ++i) {
                v_out.data()[(n + i) + j * n_new] = vk[(k + i) + j * dim];
            }
        }
    }

    return Error::ok();
}

Error symrcm_order(MatRef<u8> adj_mask, MutArrayRef<usize> order_out, Allocator* alloc) {
    const usize n = adj_mask.rows();
    if (adj_mask.cols() != n || order_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) {
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    Array<Array<usize>> adj(sa);
    adj.reserve(n);
    for (usize i = 0; i < n; ++i) {
        adj.push_back(Array<usize>(sa));
    }

    for (usize i = 0; i < n; ++i) {
        for (usize j = 0; j < n; ++j) {
            if (i == j) continue;
            if (adj_mask(i, j) != 0u || adj_mask(j, i) != 0u) {
                adj[i].push_back(j);
            }
        }
    }

    for (usize i = 0; i < n; ++i) {
        keel::sort(adj[i].begin(), adj[i].end(), [&](usize u, usize v) {
            if (adj[u].size() != adj[v].size()) {
                return adj[u].size() < adj[v].size();
            }
            return u < v;
        });
    }

    Array<u8> visited(n, 0u, sa);
    Array<usize> comp(sa);
    Array<usize> queue(sa);
    usize out_pos = 0;

    for (usize start_cand = 0; start_cand < n; ++start_cand) {
        if (visited[start_cand] != 0u) continue;

        usize start = start_cand;
        for (usize i = start_cand + 1u; i < n; ++i) {
            if (visited[i] == 0u && adj[i].size() < adj[start].size()) {
                start = i;
            }
        }

        comp.clear();
        queue.clear();
        usize head = 0;

        visited[start] = 1u;
        queue.push_back(start);
        comp.push_back(start);

        while (head < queue.size()) {
            const usize u = queue[head++];
            for (usize v : adj[u]) {
                if (visited[v] == 0u) {
                    visited[v] = 1u;
                    queue.push_back(v);
                    comp.push_back(v);
                }
            }
        }

        keel::reverse(comp.begin(), comp.end());
        for (usize node : comp) {
            order_out[out_pos++] = node;
        }
    }

    return Error::ok();
}

} // namespace keel::linalg
