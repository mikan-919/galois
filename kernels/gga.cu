// kernels/gga.cu — Fast Column-Major Sub-Warp 2-Level Chunked Parallel Scan for GGA (SO(8))
//
// Chunk size C = 16, 8-lane sub-warp per (b, c, g), lane c holds column c of 8x8 matrices:
//   - Left-Householder M <- H(u) M is 100% lane-local (ZERO warp shuffles!).
//   - Pullback U^T x is 100% lane-local (ZERO reduction shuffles!).
//   - Backward reduce eliminates P_loc via E_blk = U_start * sum_t (U_t^T E_t), P_blk = U_end * U_start^T.
//   - Backward local uses exact orthogonal Householder inversion with ZERO shuffles.
#include "common.cuh"

static constexpr int GGA_CHUNK = 32;

// Persistent small scratch buffers for chunk-level scan (sized B * N_c * G * 64)
static float* g_gga_p_chunk = nullptr;  static size_t g_gga_p_cap = 0;
static float* g_gga_e_chunk = nullptr;  static size_t g_gga_e_cap = 0;
static float* g_gga_du_end  = nullptr;  static size_t g_gga_du_cap = 0;

__device__ __forceinline__ float gga_subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

// Load u1[0..7], u2[0..7] into every lane of the 8-lane sub-warp (100% coalesced load)
__device__ __forceinline__ void gga_load_u1_u2_bcast(
    const float* __restrict__ u_raw, size_t u_off, int c, int sw_base, bool active,
    float u1[8], float u2[8], float& u1_c, float& u2_c, float& inv_s1, float& inv_s2)
{
    float a_c = active ? u_raw[u_off + c] : 0.0f;
    float d_c = active ? u_raw[u_off + 8 + c] : 0.0f;
    float v1_c = a_c + ((c == 0) ? 1.0f : 0.0f);
    float v2_c = v1_c + d_c;
    float n1_sq = gga_subwarp8_sum(v1_c * v1_c);
    float n2_sq = gga_subwarp8_sum(v2_c * v2_c);
    inv_s1 = rsqrtf(n1_sq + 1e-8f);
    inv_s2 = rsqrtf(n2_sq + 1e-8f);
    u1_c = v1_c * inv_s1;
    u2_c = v2_c * inv_s2;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        u1[r] = __shfl_sync(0xffffffff, u1_c, sw_base + r);
        u2[r] = __shfl_sync(0xffffffff, u2_c, sw_base + r);
    }
}

// Lane c holds column c of M: M[r] = M[r, c]. Left-Householder M <- H(u) M is 100% lane-local!
__device__ __forceinline__ void gga_apply_hh_col(const float u[8], float M[8]) {
    float w = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) w += u[r] * M[r];
    float tw = 2.0f * w;
    #pragma unroll
    for (int r = 0; r < 8; ++r) M[r] -= tw * u[r];
}

// C = A * B where lane c holds column c of A, B, C
__device__ __forceinline__ void gga_matmul_col_8x8(
    const float A[8], const float B[8], float C[8], int sw_base)
{
    #pragma unroll
    for (int r = 0; r < 8; ++r) C[r] = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float b_kc = B[k];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float a_rk = __shfl_sync(0xffffffff, A[r], sw_base + k);
            C[r] += a_rk * b_kc;
        }
    }
}

// C = A^T * B where lane c holds column c of A, B, C
__device__ __forceinline__ void gga_matmul_at_b_col_8x8(
    const float A[8], const float B[8], float C[8], int sw_base)
{
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float a_kr = __shfl_sync(0xffffffff, A[k], sw_base + r);
            s += a_kr * B[k];
        }
        C[r] = s;
    }
}

// C = A * B^T where lane c holds column c of A, B, C
__device__ __forceinline__ void gga_matmul_a_bt_col_8x8(
    const float A[8], const float B[8], float C[8], int c)
{
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float b_jk = B[j];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float s = gga_subwarp8_sum(A[r] * b_jk);
            if (c == j) C[r] = s;
        }
    }
}

// =============================================================================
// Forward Pass (3 Phases: Chunk Prod -> Inter-Chunk Scan -> Chunk Apply)
// =============================================================================

__global__ void k_gga_chunk_prod_f32(
    const float* __restrict__ u_raw,
    float* __restrict__ p_chunk,
    int B, int T, int G, int N_c)
{
    int sw_id = blockIdx.x * 32 + (threadIdx.x >> 3);
    int c = threadIdx.x & 7;
    int sw_base = (threadIdx.x & 31) & ~7;
    int total_sw = B * N_c * G;
    bool active = (sw_id < total_sw);

    int tmp = active ? sw_id : 0;
    int g = tmp % G; tmp /= G;
    int c_idx = tmp % N_c;
    int b = tmp / N_c;

    int t0 = c_idx * GGA_CHUNK;

    float P[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) P[r] = (r == c) ? 1.0f : 0.0f;

    for (int dt = 0; dt < GGA_CHUNK; ++dt) {
        int t = t0 + dt;
        bool ta = active && (t < T);
        size_t u_off = ta ? (((size_t)(b * T + t) * G + g) * 16) : 0;
        float u1[8], u2[8], u1_c, u2_c, inv_s1, inv_s2;
        gga_load_u1_u2_bcast(u_raw, u_off, c, sw_base, ta, u1, u2, u1_c, u2_c, inv_s1, inv_s2);
        gga_apply_hh_col(u2, P);
        gga_apply_hh_col(u1, P);
    }

    if (active) {
        size_t p_off = ((size_t)(b * N_c + c_idx) * G + g) * 64 + c;
        #pragma unroll
        for (int r = 0; r < 8; ++r) p_chunk[p_off + r * 8] = P[r];
    }
}

// Parallel Hillis-Steele SMEM exclusive prefix scan for N_c <= 64 (1 block per (b, g), N_c*8 threads)
__global__ void k_gga_chunk_scan_par_f32(
    const float* __restrict__ p_chunk,
    float* __restrict__ u_chunk,
    int B, int G, int N_c)
{
    extern __shared__ float smem[]; // [N_c, 64]
    int bg = blockIdx.x;
    int b = bg / G;
    int g = bg % G;
    int c_idx = threadIdx.x >> 3;
    int c = threadIdx.x & 7;

    float M[8];
    if (c_idx == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) M[r] = (r == c) ? 1.0f : 0.0f;
    } else {
        size_t off = ((size_t)(b * N_c + (c_idx - 1)) * G + g) * 64 + c;
        #pragma unroll
        for (int r = 0; r < 8; ++r) M[r] = p_chunk[off + r * 8];
    }

    float* my_s = smem + c_idx * 64;
    #pragma unroll
    for (int r = 0; r < 8; ++r) my_s[r * 8 + c] = M[r];

    for (int stride = 1; stride < N_c; stride <<= 1) {
        __syncthreads();
        float tmp[8];
        if (c_idx >= stride) {
            const float* left_s = smem + (c_idx - stride) * 64;
            #pragma unroll
            for (int r = 0; r < 8; ++r) tmp[r] = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float b_kc = left_s[k * 8 + c];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    tmp[r] += my_s[r * 8 + k] * b_kc;
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) tmp[r] = M[r];
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            M[r] = tmp[r];
            my_s[r * 8 + c] = tmp[r];
        }
    }

    size_t out_off = ((size_t)(b * N_c + c_idx) * G + g) * 64 + c;
    #pragma unroll
    for (int r = 0; r < 8; ++r) u_chunk[out_off + r * 8] = M[r];
}

__global__ void k_gga_chunk_scan_f32(
    const float* __restrict__ p_chunk,
    float* __restrict__ u_chunk,
    int B, int G, int N_c)
{
    int sw_id = blockIdx.x * 32 + (threadIdx.x >> 3);
    int c = threadIdx.x & 7;
    int sw_base = (threadIdx.x & 31) & ~7;
    bool active = (sw_id < B * G);
    int b = active ? (sw_id / G) : 0;
    int g = active ? (sw_id % G) : 0;

    float U[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) U[r] = (r == c) ? 1.0f : 0.0f;

    for (int c_idx = 0; c_idx < N_c; ++c_idx) {
        size_t off = ((size_t)(b * N_c + c_idx) * G + g) * 64 + c;
        if (active) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) u_chunk[off + r * 8] = U[r];
        }
        float P[8], U_next[8];
        if (active) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) P[r] = p_chunk[off + r * 8];
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) P[r] = 0.0f;
        }
        gga_matmul_col_8x8(P, U, U_next, sw_base);
        #pragma unroll
        for (int r = 0; r < 8; ++r) U[r] = U_next[r];
    }
}

__global__ void k_gga_chunk_apply_fwd_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ u_raw,
    const float* __restrict__ u_chunk,
    float* __restrict__ q_tilde,
    float* __restrict__ k_tilde,
    float* __restrict__ v_tilde,
    int B, int T, int G, int N_c)
{
    int sw_id = blockIdx.x * 32 + (threadIdx.x >> 3);
    int c = threadIdx.x & 7;
    int sw_base = (threadIdx.x & 31) & ~7;
    int total_sw = B * N_c * G;
    bool active = (sw_id < total_sw);

    int tmp = active ? sw_id : 0;
    int g = tmp % G; tmp /= G;
    int c_idx = tmp % N_c;
    int b = tmp / N_c;

    float U[8];
    if (active) {
        size_t off = ((size_t)(b * N_c + c_idx) * G + g) * 64 + c;
        #pragma unroll
        for (int r = 0; r < 8; ++r) U[r] = u_chunk[off + r * 8];
    } else {
        #pragma unroll
        for (int r = 0; r < 8; ++r) U[r] = 0.0f;
    }

    int t0 = c_idx * GGA_CHUNK;
    for (int dt = 0; dt < GGA_CHUNK; ++dt) {
        int t = t0 + dt;
        bool ta = active && (t < T);
        size_t btg = ta ? ((size_t)(b * T + t) * G + g) : 0;
        size_t vec_off = btg * 8;
        size_t u_off = btg * 16;

        float u1[8], u2[8], u1_c, u2_c, inv_s1, inv_s2;
        gga_load_u1_u2_bcast(u_raw, u_off, c, sw_base, ta, u1, u2, u1_c, u2_c, inv_s1, inv_s2);
        gga_apply_hh_col(u2, U);
        gga_apply_hh_col(u1, U);

        float q_c = ta ? q[vec_off + c] : 0.0f;
        float k_c = ta ? k[vec_off + c] : 0.0f;
        float v_c = ta ? v[vec_off + c] : 0.0f;
        float qt_c = 0.0f, kt_c = 0.0f, vt_c = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float qr = __shfl_sync(0xffffffff, q_c, sw_base + r);
            float kr = __shfl_sync(0xffffffff, k_c, sw_base + r);
            float vr = __shfl_sync(0xffffffff, v_c, sw_base + r);
            qt_c += U[r] * qr;
            kt_c += U[r] * kr;
            vt_c += U[r] * vr;
        }
        if (ta) {
            q_tilde[vec_off + c] = qt_c;
            k_tilde[vec_off + c] = kt_c;
            v_tilde[vec_off + c] = vt_c;
        }
    }
}

// =============================================================================
// Chunk-Parallel Pushforward (o = U * o_tilde) and Push Bwd (do_tilde = U^T * do)
// =============================================================================

__global__ void k_gga_chunk_push_fwd_f32(
    const float* __restrict__ u_raw,
    const float* __restrict__ u_chunk,
    const float* __restrict__ o_tilde,
    float* __restrict__ o,
    int B, int T, int G, int N_c)
{
    int sw_id = blockIdx.x * 32 + (threadIdx.x >> 3);
    int c = threadIdx.x & 7;
    int sw_base = (threadIdx.x & 31) & ~7;
    int total_sw = B * N_c * G;
    bool active = (sw_id < total_sw);

    int tmp = active ? sw_id : 0;
    int g = tmp % G; tmp /= G;
    int c_idx = tmp % N_c;
    int b = tmp / N_c;

    float U[8];
    if (active) {
        size_t off = ((size_t)(b * N_c + c_idx) * G + g) * 64 + c;
        #pragma unroll
        for (int r = 0; r < 8; ++r) U[r] = u_chunk[off + r * 8];
    } else {
        #pragma unroll
        for (int r = 0; r < 8; ++r) U[r] = 0.0f;
    }

    int t0 = c_idx * GGA_CHUNK;
    for (int dt = 0; dt < GGA_CHUNK; ++dt) {
        int t = t0 + dt;
        bool ta = active && (t < T);
        size_t btg = ta ? ((size_t)(b * T + t) * G + g) : 0;
        float u1[8], u2[8], u1_c, u2_c, inv_s1, inv_s2;
        gga_load_u1_u2_bcast(u_raw, btg * 16, c, sw_base, ta, u1, u2, u1_c, u2_c, inv_s1, inv_s2);
        gga_apply_hh_col(u2, U);
        gga_apply_hh_col(u1, U);

        float ot_c = ta ? o_tilde[btg * 8 + c] : 0.0f;
        float out_c = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float s = gga_subwarp8_sum(U[r] * ot_c);
            if (c == r) out_c = s;
        }
        if (ta) o[btg * 8 + c] = out_c;
    }
}

__global__ void k_gga_chunk_push_bwd_f32(
    const float* __restrict__ u_raw,
    const float* __restrict__ u_chunk,
    const float* __restrict__ d_o,
    float* __restrict__ d_o_tilde,
    int B, int T, int G, int N_c)
{
    int sw_id = blockIdx.x * 32 + (threadIdx.x >> 3);
    int c = threadIdx.x & 7;
    int sw_base = (threadIdx.x & 31) & ~7;
    int total_sw = B * N_c * G;
    bool active = (sw_id < total_sw);

    int tmp = active ? sw_id : 0;
    int g = tmp % G; tmp /= G;
    int c_idx = tmp % N_c;
    int b = tmp / N_c;

    float U[8];
    if (active) {
        size_t off = ((size_t)(b * N_c + c_idx) * G + g) * 64 + c;
        #pragma unroll
        for (int r = 0; r < 8; ++r) U[r] = u_chunk[off + r * 8];
    } else {
        #pragma unroll
        for (int r = 0; r < 8; ++r) U[r] = 0.0f;
    }

    int t0 = c_idx * GGA_CHUNK;
    for (int dt = 0; dt < GGA_CHUNK; ++dt) {
        int t = t0 + dt;
        bool ta = active && (t < T);
        size_t btg = ta ? ((size_t)(b * T + t) * G + g) : 0;
        float u1[8], u2[8], u1_c, u2_c, inv_s1, inv_s2;
        gga_load_u1_u2_bcast(u_raw, btg * 16, c, sw_base, ta, u1, u2, u1_c, u2_c, inv_s1, inv_s2);
        gga_apply_hh_col(u2, U);
        gga_apply_hh_col(u1, U);

        float do_c = ta ? d_o[btg * 8 + c] : 0.0f;
        float dot_c = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float dor = __shfl_sync(0xffffffff, do_c, sw_base + r);
            dot_c += U[r] * dor;
        }
        if (ta) d_o_tilde[btg * 8 + c] = dot_c;
    }
}

// =============================================================================
// Backward Pass (3 Phases: Chunk Reduce + dq/dk/dv -> Inter-Chunk Adjoint Scan -> Local Exact Reverse)
// =============================================================================

__global__ void k_gga_chunk_bwd_reduce_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ o_tilde,
    const float* __restrict__ u_raw,
    const float* __restrict__ u_chunk,
    const float* __restrict__ d_o,
    const float* __restrict__ d_q_tilde,
    const float* __restrict__ d_k_tilde,
    const float* __restrict__ d_v_tilde,
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    float* __restrict__ p_chunk,
    float* __restrict__ e_chunk,
    int B, int T, int G, int N_c)
{
    int sw_id = blockIdx.x * 32 + (threadIdx.x >> 3);
    int c = threadIdx.x & 7;
    int sw_base = (threadIdx.x & 31) & ~7;
    int total_sw = B * N_c * G;
    bool active = (sw_id < total_sw);

    int tmp = active ? sw_id : 0;
    int g = tmp % G; tmp /= G;
    int c_idx = tmp % N_c;
    int b = tmp / N_c;

    float U_start[8], U[8], S_blk[8];
    if (active) {
        size_t off = ((size_t)(b * N_c + c_idx) * G + g) * 64 + c;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float v_u = u_chunk[off + r * 8];
            U_start[r] = v_u;
            U[r] = v_u;
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 8; ++r) { U_start[r] = 0.0f; U[r] = 0.0f; }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) S_blk[r] = 0.0f;

    int t0 = c_idx * GGA_CHUNK;
    for (int dt = 0; dt < GGA_CHUNK; ++dt) {
        int t = t0 + dt;
        bool ta = active && (t < T);
        size_t btg = ta ? ((size_t)(b * T + t) * G + g) : 0;
        size_t vec_off = btg * 8;
        float u1[8], u2[8], u1_c, u2_c, inv_s1, inv_s2;
        gga_load_u1_u2_bcast(u_raw, btg * 16, c, sw_base, ta, u1, u2, u1_c, u2_c, inv_s1, inv_s2);
        gga_apply_hh_col(u2, U);
        gga_apply_hh_col(u1, U);

        float q_c   = ta ? q[vec_off + c] : 0.0f;
        float k_c   = ta ? k[vec_off + c] : 0.0f;
        float v_c   = ta ? v[vec_off + c] : 0.0f;
        float ot_c  = ta ? o_tilde[vec_off + c] : 0.0f;
        float do_c  = ta ? d_o[vec_off + c] : 0.0f;
        float dqt_c = ta ? d_q_tilde[vec_off + c] : 0.0f;
        float dkt_c = ta ? d_k_tilde[vec_off + c] : 0.0f;
        float dvt_c = ta ? d_v_tilde[vec_off + c] : 0.0f;

        // Compute dq, dk, dv = U * d_tilde
        float dq_c = 0.0f, dk_c = 0.0f, dv_c = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float sq = gga_subwarp8_sum(U[r] * dqt_c);
            float sk = gga_subwarp8_sum(U[r] * dkt_c);
            float sv = gga_subwarp8_sum(U[r] * dvt_c);
            if (c == r) { dq_c = sq; dk_c = sk; dv_c = sv; }
        }
        if (ta) {
            d_q[vec_off + c] = dq_c;
            d_k[vec_off + c] = dk_c;
            d_v[vec_off + c] = dv_c;
        }

        // Compute qu = U^T q, ku = U^T k, vu = U^T v, dou = U^T do (0 reduction shuffles!)
        float qu_c = 0.0f, ku_c = 0.0f, vu_c = 0.0f, dou_c = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float qr  = __shfl_sync(0xffffffff, q_c,  sw_base + r);
            float kr  = __shfl_sync(0xffffffff, k_c,  sw_base + r);
            float vr  = __shfl_sync(0xffffffff, v_c,  sw_base + r);
            float dor = __shfl_sync(0xffffffff, do_c, sw_base + r);
            qu_c  += U[r] * qr;
            ku_c  += U[r] * kr;
            vu_c  += U[r] * vr;
            dou_c += U[r] * dor;
        }
        // Accumulate S_blk += U_t^T * E_t
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float qur  = __shfl_sync(0xffffffff, qu_c,  sw_base + r);
            float kur  = __shfl_sync(0xffffffff, ku_c,  sw_base + r);
            float vur  = __shfl_sync(0xffffffff, vu_c,  sw_base + r);
            float dour = __shfl_sync(0xffffffff, dou_c, sw_base + r);
            S_blk[r] += qur * dqt_c + kur * dkt_c + vur * dvt_c + dour * ot_c;
        }
    }

    // E_blk = U_start * S_blk, P_blk = U_end * U_start^T
    float E_blk[8], P_blk[8];
    gga_matmul_col_8x8(U_start, S_blk, E_blk, sw_base);
    gga_matmul_a_bt_col_8x8(U, U_start, P_blk, c);

    if (active) {
        size_t off = ((size_t)(b * N_c + c_idx) * G + g) * 64 + c;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            p_chunk[off + r * 8] = P_blk[r];
            e_chunk[off + r * 8] = E_blk[r];
        }
    }
}

// Parallel Hillis-Steele SMEM reverse affine scan for N_c <= 64 (1 block per (b, g), N_c*8 threads)
__global__ void k_gga_chunk_bwd_scan_par_f32(
    const float* __restrict__ p_chunk,
    const float* __restrict__ e_chunk,
    float* __restrict__ du_end_chunk,
    int B, int G, int N_c)
{
    extern __shared__ float smem[]; // A: [N_c, 64], B: [N_c, 64]
    float* smem_A = smem;
    float* smem_B = smem + N_c * 64;

    int bg = blockIdx.x;
    int b = bg / G;
    int g = bg % G;
    int c_idx = threadIdx.x >> 3;
    int c = threadIdx.x & 7;

    float A[8], Bv[8];
    if (c_idx == N_c - 1) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            A[r]  = (r == c) ? 1.0f : 0.0f;
            Bv[r] = 0.0f;
        }
    } else {
        size_t off_p = ((size_t)(b * N_c + (c_idx + 1)) * G + g) * 64;
        // A = P[c_idx + 1]^T -> A[r, c] = P[c, r]
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            A[r]  = p_chunk[off_p + c * 8 + r];
            Bv[r] = e_chunk[off_p + r * 8 + c];
        }
    }

    float* my_A = smem_A + c_idx * 64;
    float* my_B = smem_B + c_idx * 64;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        my_A[r * 8 + c] = A[r];
        my_B[r * 8 + c] = Bv[r];
    }

    for (int stride = 1; stride < N_c; stride <<= 1) {
        __syncthreads();
        float nA[8], nB[8];
        if (c_idx + stride < N_c) {
            const float* rA = smem_A + (c_idx + stride) * 64;
            const float* rB = smem_B + (c_idx + stride) * 64;
            #pragma unroll
            for (int r = 0; r < 8; ++r) { nA[r] = 0.0f; nB[r] = Bv[r]; }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float ra_kc = rA[k * 8 + c];
                float rb_kc = rB[k * 8 + c];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float a_rk = my_A[r * 8 + k];
                    nA[r] += a_rk * ra_kc;
                    nB[r] += a_rk * rb_kc;
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) { nA[r] = A[r]; nB[r] = Bv[r]; }
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            A[r]  = nA[r];
            Bv[r] = nB[r];
            my_A[r * 8 + c] = nA[r];
            my_B[r * 8 + c] = nB[r];
        }
    }

    size_t out_off = ((size_t)(b * N_c + c_idx) * G + g) * 64 + c;
    #pragma unroll
    for (int r = 0; r < 8; ++r) du_end_chunk[out_off + r * 8] = Bv[r];
}

__global__ void k_gga_chunk_bwd_scan_f32(
    const float* __restrict__ p_chunk,
    const float* __restrict__ e_chunk,
    float* __restrict__ du_end_chunk,
    int B, int G, int N_c)
{
    int sw_id = blockIdx.x * 32 + (threadIdx.x >> 3);
    int c = threadIdx.x & 7;
    int sw_base = (threadIdx.x & 31) & ~7;
    bool active = (sw_id < B * G);
    int b = active ? (sw_id / G) : 0;
    int g = active ? (sw_id % G) : 0;

    float dU_carry[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) dU_carry[r] = 0.0f;

    for (int c_idx = N_c - 1; c_idx >= 0; --c_idx) {
        size_t off = ((size_t)(b * N_c + c_idx) * G + g) * 64 + c;
        if (active) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) du_end_chunk[off + r * 8] = dU_carry[r];
        }
        float P[8], E[8], Pt_dU[8];
        if (active) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                P[r] = p_chunk[off + r * 8];
                E[r] = e_chunk[off + r * 8];
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) { P[r] = 0.0f; E[r] = 0.0f; }
        }
        gga_matmul_at_b_col_8x8(P, dU_carry, Pt_dU, sw_base);
        #pragma unroll
        for (int r = 0; r < 8; ++r) dU_carry[r] = Pt_dU[r] + E[r];
    }
}

__global__ void k_gga_chunk_bwd_local_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ o_tilde,
    const float* __restrict__ u_raw,
    const float* __restrict__ u_chunk,
    const float* __restrict__ p_chunk,
    const float* __restrict__ du_end_chunk,
    const float* __restrict__ d_o,
    const float* __restrict__ d_q_tilde,
    const float* __restrict__ d_k_tilde,
    const float* __restrict__ d_v_tilde,
    float* __restrict__ d_u_raw,
    int B, int T, int G, int N_c)
{
    int sw_id = blockIdx.x * 32 + (threadIdx.x >> 3);
    int c = threadIdx.x & 7;
    int sw_base = (threadIdx.x & 31) & ~7;
    int total_sw = B * N_c * G;
    bool active = (sw_id < total_sw);

    int tmp = active ? sw_id : 0;
    int g = tmp % G; tmp /= G;
    int c_idx = tmp % N_c;
    int b = tmp / N_c;

    float U_start[8], P_blk[8], U_cur[8], dU[8];
    if (active) {
        size_t off = ((size_t)(b * N_c + c_idx) * G + g) * 64 + c;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            U_start[r] = u_chunk[off + r * 8];
            P_blk[r]   = p_chunk[off + r * 8];
            dU[r]      = du_end_chunk[off + r * 8];
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            U_start[r] = 0.0f; P_blk[r] = 0.0f; dU[r] = 0.0f;
        }
    }
    // U_cur at end of chunk = P_blk * U_start
    gga_matmul_col_8x8(P_blk, U_start, U_cur, sw_base);

    int t0 = c_idx * GGA_CHUNK;
    for (int dt = GGA_CHUNK - 1; dt >= 0; --dt) {
        int t = t0 + dt;
        bool ta = active && (t < T);
        size_t btg = ta ? ((size_t)(b * T + t) * G + g) : 0;
        size_t vec_off = btg * 8;
        size_t u_off = btg * 16;

        float q_c   = ta ? q[vec_off + c] : 0.0f;
        float k_c   = ta ? k[vec_off + c] : 0.0f;
        float v_c   = ta ? v[vec_off + c] : 0.0f;
        float ot_c  = ta ? o_tilde[vec_off + c] : 0.0f;
        float do_c  = ta ? d_o[vec_off + c] : 0.0f;
        float dqt_c = ta ? d_q_tilde[vec_off + c] : 0.0f;
        float dkt_c = ta ? d_k_tilde[vec_off + c] : 0.0f;
        float dvt_c = ta ? d_v_tilde[vec_off + c] : 0.0f;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float qr  = __shfl_sync(0xffffffff, q_c,  sw_base + r);
            float kr  = __shfl_sync(0xffffffff, k_c,  sw_base + r);
            float vr  = __shfl_sync(0xffffffff, v_c,  sw_base + r);
            float dor = __shfl_sync(0xffffffff, do_c, sw_base + r);
            dU[r] += qr * dqt_c + kr * dkt_c + vr * dvt_c + dor * ot_c;
        }

        float u1[8], u2[8], u1_c, u2_c, inv_s1, inv_s2;
        gga_load_u1_u2_bcast(u_raw, u_off, c, sw_base, ta, u1, u2, u1_c, u2_c, inv_s1, inv_s2);

        // Exact Householder inversion: W = H(u1) U_cur, U_prev = H(u2) W (0 shuffles!)
        float W[8], U_prev[8];
        float w1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) w1 += u1[r] * U_cur[r];
        float tw1 = 2.0f * w1;
        #pragma unroll
        for (int r = 0; r < 8; ++r) W[r] = U_cur[r] - tw1 * u1[r];

        float w2 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) w2 += u2[r] * W[r];
        float tw2 = 2.0f * w2;
        #pragma unroll
        for (int r = 0; r < 8; ++r) U_prev[r] = W[r] - tw2 * u2[r];

        // Backprop through U_cur = H(u1) W (lane-local dot products!)
        float p1_c = 0.0f, r1_c = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            p1_c += u1[r] * W[r];
            r1_c += u1[r] * dU[r];
        }
        float dW[8];
        float tr1 = 2.0f * r1_c;
        float du1_c = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float contrib = dU[r] * p1_c + W[r] * r1_c;
            float s = gga_subwarp8_sum(contrib);
            if (c == r) du1_c = -2.0f * s;
            dW[r] = dU[r] - tr1 * u1[r];
        }

        // Backprop through W = H(u2) U_prev
        float p2_c = 0.0f, r2_c = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            p2_c += u2[r] * U_prev[r];
            r2_c += u2[r] * dW[r];
        }
        float tr2 = 2.0f * r2_c;
        float du2_c = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float contrib = dW[r] * p2_c + U_prev[r] * r2_c;
            float s = gga_subwarp8_sum(contrib);
            if (c == r) du2_c = -2.0f * s;
            dU[r] = dW[r] - tr2 * u2[r];
        }

        float dot1 = gga_subwarp8_sum(u1_c * du1_c);
        float dot2 = gga_subwarp8_sum(u2_c * du2_c);
        float dv1_c = (du1_c - u1_c * dot1) * inv_s1;
        float dv2_c = (du2_c - u2_c * dot2) * inv_s2;

        if (ta) {
            d_u_raw[u_off + c]     = dv1_c + dv2_c;
            d_u_raw[u_off + 8 + c] = dv2_c;
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) U_cur[r] = U_prev[r];
    }
}

extern "C" {

void galois_cuda_gga_fwd_f32(
    const float* q, const float* k, const float* v, const float* u_raw,
    float* q_tilde, float* k_tilde, float* v_tilde, float* u_chunk,
    int B, int T, int G)
{
    int N_c = (T + GGA_CHUNK - 1) / GGA_CHUNK;
    size_t chunk_elems = (size_t)B * N_c * G * 64;
    float* p_chunk = ensure_buf(g_gga_p_chunk, g_gga_p_cap, chunk_elems);

    int blocks_c = (B * N_c * G + 31) / 32;
    int blocks_s = (B * G + 31) / 32;

    k_gga_chunk_prod_f32<<<blocks_c, 256>>>(u_raw, p_chunk, B, T, G, N_c);
    if (N_c <= 64) {
        size_t smem_bytes = (size_t)N_c * 64 * sizeof(float);
        k_gga_chunk_scan_par_f32<<<B * G, N_c * 8, smem_bytes>>>(p_chunk, u_chunk, B, G, N_c);
    } else {
        k_gga_chunk_scan_f32<<<blocks_s, 256>>>(p_chunk, u_chunk, B, G, N_c);
    }
    k_gga_chunk_apply_fwd_f32<<<blocks_c, 256>>>(q, k, v, u_raw, u_chunk, q_tilde, k_tilde, v_tilde, B, T, G, N_c);
}

void galois_cuda_gga_push_fwd_f32(
    const float* u_raw, const float* u_chunk, const float* o_tilde, float* o,
    int B, int T, int G)
{
    int N_c = (T + GGA_CHUNK - 1) / GGA_CHUNK;
    int blocks_c = (B * N_c * G + 31) / 32;
    k_gga_chunk_push_fwd_f32<<<blocks_c, 256>>>(u_raw, u_chunk, o_tilde, o, B, T, G, N_c);
}

void galois_cuda_gga_push_bwd_f32(
    const float* u_raw, const float* u_chunk, const float* d_o, float* d_o_tilde,
    int B, int T, int G)
{
    int N_c = (T + GGA_CHUNK - 1) / GGA_CHUNK;
    int blocks_c = (B * N_c * G + 31) / 32;
    k_gga_chunk_push_bwd_f32<<<blocks_c, 256>>>(u_raw, u_chunk, d_o, d_o_tilde, B, T, G, N_c);
}

void galois_cuda_gga_bwd_f32(
    const float* q, const float* k, const float* v, const float* o_tilde,
    const float* u_raw, const float* u_chunk,
    const float* d_o, const float* d_q_tilde, const float* d_k_tilde, const float* d_v_tilde,
    float* d_q, float* d_k, float* d_v, float* d_u_raw,
    int B, int T, int G)
{
    int N_c = (T + GGA_CHUNK - 1) / GGA_CHUNK;
    size_t chunk_elems = (size_t)B * N_c * G * 64;
    float* p_chunk  = ensure_buf(g_gga_p_chunk, g_gga_p_cap, chunk_elems);
    float* e_chunk  = ensure_buf(g_gga_e_chunk, g_gga_e_cap, chunk_elems);
    float* du_end   = ensure_buf(g_gga_du_end,  g_gga_du_cap, chunk_elems);

    int blocks_c = (B * N_c * G + 31) / 32;
    int blocks_s = (B * G + 31) / 32;

    k_gga_chunk_bwd_reduce_f32<<<blocks_c, 256>>>(
        q, k, v, o_tilde, u_raw, u_chunk,
        d_o, d_q_tilde, d_k_tilde, d_v_tilde,
        d_q, d_k, d_v, p_chunk, e_chunk, B, T, G, N_c);
    if (N_c <= 64) {
        size_t smem_bytes = (size_t)N_c * 128 * sizeof(float);
        k_gga_chunk_bwd_scan_par_f32<<<B * G, N_c * 8, smem_bytes>>>(p_chunk, e_chunk, du_end, B, G, N_c);
    } else {
        k_gga_chunk_bwd_scan_f32<<<blocks_s, 256>>>(p_chunk, e_chunk, du_end, B, G, N_c);
    }
    k_gga_chunk_bwd_local_f32<<<blocks_c, 256>>>(
        q, k, v, o_tilde, u_raw, u_chunk, p_chunk, du_end,
        d_o, d_q_tilde, d_k_tilde, d_v_tilde, d_u_raw, B, T, G, N_c);
}

} // extern "C"
