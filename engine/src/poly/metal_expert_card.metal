// src/poly/metal_expert_card.metal - Wave64-safe Metal compute kernels for Tier 2 discrete GPU MoE experts.
// Concatenated at build time after strata-quant-common.h (Metal mode) and dequant.metal.

constant int kSpecGuType [[function_constant(0)]];
constant int kSpecUType  [[function_constant(1)]];
constant int kSpecDType  [[function_constant(2)]];

struct MetalJobDesc {
    uint32_t slab;
    uint32_t pad0;
    uint64_t gate_off;
    uint64_t up_off;
    uint64_t down_off;
    uint64_t gate_row_bytes;
    uint64_t up_row_bytes;
    uint64_t down_row_bytes;
    int32_t  row;
    int32_t  gu_type;
    int32_t  u_type;
    int32_t  d_type;
    float    w;
    float    gate_scale;
    float    up_scale;
    uint32_t pad1;
};

struct MetalRunParams {
    int32_t n_embd;
    int32_t n_ff;
    int32_t m;
    int32_t n_jobs;
    float   limit;
    int32_t gelu;
    float   situ_beta;
    float   situ_lb;
};

inline device const uchar* metal_card_slab(
    uint idx,
    device const uchar* s0, device const uchar* s1,
    device const uchar* s2, device const uchar* s3,
    device const uchar* s4, device const uchar* s5,
    device const uchar* s6, device const uchar* s7) {
    switch (idx) {
        case 0: return s0;
        case 1: return s1;
        case 2: return s2;
        case 3: return s3;
        case 4: return s4;
        case 5: return s5;
        case 6: return s6;
        default: return s7;
    }
}

inline void load_x16(device const float* xr, int chunk, int ni,
                     thread float4& x0, thread float4& x1,
                     thread float4& x2, thread float4& x3) {
    if (chunk + 16 <= ni) {
        device const float4* xp = reinterpret_cast<device const float4*>(xr + chunk);
        x0 = xp[0];
        x1 = xp[1];
        x2 = xp[2];
        x3 = xp[3];
    } else {
        x0 = float4(0.0f);
        x1 = float4(0.0f);
        x2 = float4(0.0f);
        x3 = float4(0.0f);
        for (int k = 0; k < 16 && chunk + k < ni; ++k) {
            float v = xr[chunk + k];
            if (k < 4) x0[k] = v;
            else if (k < 8) x1[k - 4] = v;
            else if (k < 12) x2[k - 8] = v;
            else x3[k - 12] = v;
        }
    }
}

#define METAL_DOT_BLK(TYPE_ID, QK_VAL, BLOCK_T, DEQ_FN)                                          \
    case TYPE_ID: {                                                                              \
        for (int chunk = int(tid) * 16; chunk < ni; chunk += int(tg_size) * 16) {               \
            float4 x0, x1, x2, x3;                                                               \
            load_x16(xr, chunk, ni, x0, x1, x2, x3);                                             \
            const int ib = chunk / (QK_VAL);                                                     \
            const short il = short((chunk % (QK_VAL)) / 16);                                     \
            for (int r = 0; r < nr; ++r) {                                                       \
                device const BLOCK_T* bp =                                                       \
                    reinterpret_cast<device const BLOCK_T*>(mat + ulong(o0 + r) * row_bytes) + ib;\
                float4x4 w;                                                                      \
                DEQ_FN(bp, il, w);                                                               \
                acc[r] += dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3);        \
            }                                                                                    \
        }                                                                                        \
        break;                                                                                   \
    }

inline float4 metal_dot_nr4(
    int type,
    device const uchar* mat,
    ulong row_bytes,
    int ni,
    int o0,
    int nr,
    device const float* xr,
    uint tid,
    uint tg_size) {
    float4 acc = float4(0.0f);
    switch (type) {
        case 0: { // F32
            for (int chunk = int(tid) * 16; chunk < ni; chunk += int(tg_size) * 16) {
                float4 x0, x1, x2, x3;
                load_x16(xr, chunk, ni, x0, x1, x2, x3);
                for (int r = 0; r < nr; ++r) {
                    device const float4* wp =
                        reinterpret_cast<device const float4*>(mat + ulong(o0 + r) * row_bytes + ulong(chunk) * 4ul);
                    acc[r] += dot(wp[0], x0) + dot(wp[1], x1) + dot(wp[2], x2) + dot(wp[3], x3);
                }
            }
            break;
        }
        case 1: { // F16
            for (int chunk = int(tid) * 16; chunk < ni; chunk += int(tg_size) * 16) {
                float4 x0, x1, x2, x3;
                load_x16(xr, chunk, ni, x0, x1, x2, x3);
                for (int r = 0; r < nr; ++r) {
                    device const half4* wp =
                        reinterpret_cast<device const half4*>(mat + ulong(o0 + r) * row_bytes + ulong(chunk) * 2ul);
                    acc[r] += dot(float4(wp[0]), x0) + dot(float4(wp[1]), x1) +
                              dot(float4(wp[2]), x2) + dot(float4(wp[3]), x3);
                }
            }
            break;
        }
        case 30: { // BF16
            for (int chunk = int(tid) * 16; chunk < ni; chunk += int(tg_size) * 16) {
                float4 x0, x1, x2, x3;
                load_x16(xr, chunk, ni, x0, x1, x2, x3);
                for (int r = 0; r < nr; ++r) {
                    device const uint16_t* bp =
                        reinterpret_cast<device const uint16_t*>(mat + ulong(o0 + r) * row_bytes + ulong(chunk) * 2ul);
                    float4 w0(as_type<float>(uint(bp[0]) << 16), as_type<float>(uint(bp[1]) << 16),
                              as_type<float>(uint(bp[2]) << 16), as_type<float>(uint(bp[3]) << 16));
                    float4 w1(as_type<float>(uint(bp[4]) << 16), as_type<float>(uint(bp[5]) << 16),
                              as_type<float>(uint(bp[6]) << 16), as_type<float>(uint(bp[7]) << 16));
                    float4 w2(as_type<float>(uint(bp[8]) << 16), as_type<float>(uint(bp[9]) << 16),
                              as_type<float>(uint(bp[10]) << 16), as_type<float>(uint(bp[11]) << 16));
                    float4 w3(as_type<float>(uint(bp[12]) << 16), as_type<float>(uint(bp[13]) << 16),
                              as_type<float>(uint(bp[14]) << 16), as_type<float>(uint(bp[15]) << 16));
                    acc[r] += dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3);
                }
            }
            break;
        }
        METAL_DOT_BLK(2,  QK4_0,   block_q4_0,    dequantize_q4_0)
        METAL_DOT_BLK(3,  QK4_1,   block_q4_1,    dequantize_q4_1)
        METAL_DOT_BLK(6,  QK5_0,   block_q5_0,    dequantize_q5_0)
        METAL_DOT_BLK(7,  QK5_1,   block_q5_1,    dequantize_q5_1)
        METAL_DOT_BLK(8,  QK8_0,   block_q8_0,    dequantize_q8_0)
        METAL_DOT_BLK(10, QK_K,    block_q2_K,    dequantize_q2_K)
        METAL_DOT_BLK(11, QK_K,    block_q3_K,    dequantize_q3_K)
        METAL_DOT_BLK(12, QK_K,    block_q4_K,    dequantize_q4_K)
        METAL_DOT_BLK(13, QK_K,    block_q5_K,    dequantize_q5_K)
        METAL_DOT_BLK(14, QK_K,    block_q6_K,    dequantize_q6_K)
        METAL_DOT_BLK(16, QK_K,    block_iq2_xxs, dequantize_iq2_xxs)
        METAL_DOT_BLK(17, QK_K,    block_iq2_xs,  dequantize_iq2_xs)
        METAL_DOT_BLK(18, QK_K,    block_iq3_xxs, dequantize_iq3_xxs)
        METAL_DOT_BLK(19, QK_K,    block_iq1_s,   dequantize_iq1_s)
        METAL_DOT_BLK(20, QK4_NL,  block_iq4_nl,  dequantize_iq4_nl)
        METAL_DOT_BLK(21, QK_K,    block_iq3_s,   dequantize_iq3_s)
        METAL_DOT_BLK(22, QK_K,    block_iq2_s,   dequantize_iq2_s)
        METAL_DOT_BLK(23, QK_K,    block_iq4_xs,  dequantize_iq4_xs)
        METAL_DOT_BLK(29, QK_K,    block_iq1_m,   dequantize_iq1_m)
        METAL_DOT_BLK(39, QK_MXFP4, block_mxfp4,  dequantize_mxfp4)
        METAL_DOT_BLK(40, QK_NVFP4, block_nvfp4,  dequantize_nvfp4)
        METAL_DOT_BLK(42, QK2_0,   block_q2_0,    dequantize_q2_0)
        default:
            break;
    }
    return acc;
}

inline float4 tg_reduce_nr4(
    float4 acc,
    int nr,
    uint tid,
    uint tg_size,
    uint lane_in_sg,
    uint sg_id,
    uint sg_width,
    threadgroup float (*scratch)[8]) {
    float4 out = float4(0.0f);
    for (int r = 0; r < nr; ++r) {
        const float s = simd_sum(acc[r]);
        if (sg_width < tg_size) {
            if (lane_in_sg == 0) scratch[r][sg_id] = s;
        } else {
            out[r] = s;
        }
    }
    if (sg_width < tg_size) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            const uint n_sg = (tg_size + sg_width - 1) / sg_width;
            for (int r = 0; r < nr; ++r) {
                float sum = 0.0f;
                for (uint k = 0; k < n_sg; ++k) sum += scratch[r][k];
                out[r] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return out;
}

kernel void metal_expert_gate_up(
    constant MetalRunParams& p [[buffer(0)]],
    device const uchar* slab0 [[buffer(1)]],
    device const uchar* slab1 [[buffer(2)]],
    device const uchar* slab2 [[buffer(3)]],
    device const uchar* slab3 [[buffer(4)]],
    device const uchar* slab4 [[buffer(5)]],
    device const uchar* slab5 [[buffer(6)]],
    device const uchar* slab6 [[buffer(7)]],
    device const uchar* slab7 [[buffer(8)]],
    device const MetalJobDesc* jobs [[buffer(9)]],
    device const float* x_in [[buffer(10)]],
    device float* act_out [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_dim [[threads_per_threadgroup]],
    uint lane_in_sg [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_width [[threads_per_simdgroup]]) {
    const int o0 = int(group.x) * 4;
    const int j = int(group.y);
    if (j >= p.n_jobs || o0 >= p.n_ff) return;

    const int nr = min(4, p.n_ff - o0);
    const uint tg_size = tg_dim.x;
    device const MetalJobDesc& job = jobs[j];
    device const uchar* slab = metal_card_slab(job.slab, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7);
    device const float* xr = x_in + ulong(job.row) * ulong(p.n_embd);

    const int gu_t = kSpecGuType >= 0 ? kSpecGuType : job.gu_type;
    const int u_t  = kSpecUType >= 0 ? kSpecUType : job.u_type;
    const float4 raw_g = metal_dot_nr4(
        gu_t, slab + job.gate_off, job.gate_row_bytes, p.n_embd, o0, nr, xr, tid, tg_size);
    const float4 raw_u = metal_dot_nr4(
        u_t, slab + job.up_off, job.up_row_bytes, p.n_embd, o0, nr, xr, tid, tg_size);

    threadgroup float scratch_g[4][8];
    threadgroup float scratch_u[4][8];
    const float4 g_vec = tg_reduce_nr4(raw_g, nr, tid, tg_size, lane_in_sg, sg_id, sg_width, scratch_g);
    const float4 u_vec = tg_reduce_nr4(raw_u, nr, tid, tg_size, lane_in_sg, sg_id, sg_width, scratch_u);

    if (tid == 0) {
        for (int r = 0; r < nr; ++r) {
            float g = g_vec[r] * job.gate_scale;
            float uv = u_vec[r] * job.up_scale;
            float v;
            if (p.situ_beta > 0.0f) {
                if (p.situ_lb > 0.0f) uv = p.situ_lb * tanh(clamp(uv / p.situ_lb, -20.0f, 20.0f));
                v = p.situ_beta * tanh(clamp(g / p.situ_beta, -20.0f, 20.0f)) /
                    (1.0f + exp(clamp(-g, -80.0f, 80.0f))) * uv;
            } else if (p.gelu != 0) {
                const float t = 0.7978845608f * g * (1.0f + 0.044715f * g * g);
                v = 0.5f * g * (1.0f + tanh(clamp(t, -20.0f, 20.0f))) * uv;
            } else {
                g = min(g, p.limit);
                uv = clamp(uv, -p.limit, p.limit);
                v = g / (1.0f + exp(clamp(-g, -80.0f, 80.0f))) * uv;
            }
            act_out[ulong(j) * ulong(p.n_ff) + ulong(o0 + r)] = v;
        }
    }
}

kernel void metal_expert_down(
    constant MetalRunParams& p [[buffer(0)]],
    device const uchar* slab0 [[buffer(1)]],
    device const uchar* slab1 [[buffer(2)]],
    device const uchar* slab2 [[buffer(3)]],
    device const uchar* slab3 [[buffer(4)]],
    device const uchar* slab4 [[buffer(5)]],
    device const uchar* slab5 [[buffer(6)]],
    device const uchar* slab6 [[buffer(7)]],
    device const uchar* slab7 [[buffer(8)]],
    device const MetalJobDesc* jobs [[buffer(9)]],
    device const float* act_in [[buffer(10)]],
    device float* down_tmp [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_dim [[threads_per_threadgroup]],
    uint lane_in_sg [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_width [[threads_per_simdgroup]]) {
    const int o0 = int(group.x) * 4;
    const int j = int(group.y);
    if (j >= p.n_jobs || o0 >= p.n_embd) return;

    const int nr = min(4, p.n_embd - o0);
    const uint tg_size = tg_dim.x;
    device const MetalJobDesc& job = jobs[j];
    device const uchar* slab = metal_card_slab(job.slab, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7);
    device const float* xr = act_in + ulong(j) * ulong(p.n_ff);

    const int d_t = kSpecDType >= 0 ? kSpecDType : job.d_type;
    const float4 raw_d = metal_dot_nr4(
        d_t, slab + job.down_off, job.down_row_bytes, p.n_ff, o0, nr, xr, tid, tg_size);

    threadgroup float scratch_d[4][8];
    const float4 d_vec = tg_reduce_nr4(raw_d, nr, tid, tg_size, lane_in_sg, sg_id, sg_width, scratch_d);

    if (tid == 0) {
        for (int r = 0; r < nr; ++r) {
            down_tmp[ulong(j) * ulong(p.n_embd) + ulong(o0 + r)] = d_vec[r];
        }
    }
}

kernel void metal_expert_reduce(
    constant MetalRunParams& p [[buffer(0)]],
    device const MetalJobDesc* jobs [[buffer(1)]],
    device const float* down_tmp [[buffer(2)]],
    device float* out_rows [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const ulong total = ulong(p.m) * ulong(p.n_embd);
    if (ulong(gid) >= total) return;

    const int row = int(gid / uint(p.n_embd));
    const int col = int(gid % uint(p.n_embd));
    float sum = 0.0f;
    for (int j = 0; j < p.n_jobs; ++j) {
        if (jobs[j].row == row) {
            sum += jobs[j].w * down_tmp[ulong(j) * ulong(p.n_embd) + ulong(col)];
        }
    }
    out_rows[gid] = sum;
}
