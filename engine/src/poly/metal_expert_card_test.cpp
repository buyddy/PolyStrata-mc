// src/poly/metal_expert_card_test.cpp - Parity & throughput tests for Tier 2 discrete Metal GPU (Vega 64).
#include "metal_expert_card.hpp"
#include "engine.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using strata::poly::Layer;
using strata::poly::MetalExpertCard;
using strata::quant::Type;

uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

uint16_t f32_to_bf16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    return (uint16_t) (x >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t x = (uint32_t) b << 16;
    float f = 0;
    std::memcpy(&f, &x, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = sign;
    if (exp == 0) {
        if (mant != 0) {
            float v = std::ldexp((float) mant, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits |= 0x7F800000u | (mant << 13);
    } else {
        bits |= ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Fill raw quantized blocks with safe finite scales and random payload bits.
void fill_valid_quant_matrix(Type t, int rows, int cols, std::vector<uint8_t>& out, std::mt19937& rng) {
    const size_t rb = strata::quant::row_bytes((int) t, cols);
    out.assign((size_t) rows * rb, 0);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> fdist(-0.08f, 0.08f);

    if (t == Type::F32) {
        float* p = reinterpret_cast<float*>(out.data());
        for (size_t i = 0; i < (size_t) rows * (size_t) cols; ++i) p[i] = fdist(rng);
        return;
    }
    if (t == Type::F16) {
        uint16_t* p = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < (size_t) rows * (size_t) cols; ++i) p[i] = f32_to_f16(fdist(rng));
        return;
    }
    if (t == Type::BF16) {
        uint16_t* p = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < (size_t) rows * (size_t) cols; ++i) p[i] = f32_to_bf16(fdist(rng));
        return;
    }

    for (size_t i = 0; i < out.size(); ++i) out[i] = (uint8_t) byte_dist(rng);

    const auto* info = strata::quant::type_info(t);
    const size_t nblk = (size_t) rows * (size_t) (cols / info->blck);
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t* bp = out.data() + b * info->bytes;
        uint16_t d = f32_to_f16(0.02f + 0.01f * ((b % 7) + 1) * ((b & 1) ? -1.f : 1.f));
        uint16_t dm = f32_to_f16(0.01f + 0.005f * ((b % 5) + 1));
        switch (t) {
            case Type::Q4_0:
            case Type::Q5_0:
            case Type::Q8_0:
            case Type::IQ4_NL:
            case Type::Q2_0:
            case Type::Q4_K:
            case Type::Q5_K:
                std::memcpy(bp, &d, 2);
                std::memcpy(bp + 2, &dm, 2);
                break;
            case Type::Q2_K:
                // block_q2_K has scales[16], qs[64], then half2 dm at offset 80
                std::memcpy(bp + info->bytes - 4, &d, 2);
                std::memcpy(bp + info->bytes - 2, &dm, 2);
                break;
            case Type::Q4_1:
            case Type::Q5_1:
                std::memcpy(bp, &d, 2);
                std::memcpy(bp + 2, &dm, 2);
                break;
            case Type::Q3_K:
                // block_q3_K has d at end (offset 108)
                std::memcpy(bp + info->bytes - 2, &d, 2);
                break;
            case Type::Q6_K:
                // block_q6_K has d at end (offset 208)
                std::memcpy(bp + info->bytes - 2, &d, 2);
                break;
            case Type::IQ2_XXS:
            case Type::IQ2_XS:
            case Type::IQ3_XXS:
            case Type::IQ1_S:
            case Type::IQ3_S:
            case Type::IQ2_S:
            case Type::IQ4_XS:
                std::memcpy(bp, &d, 2);
                break;
            case Type::IQ1_M: {
                // block_iq1_m has qs[32], qh[16], scales[8] at offset 48..55
                uint16_t* sc = reinterpret_cast<uint16_t*>(bp + info->bytes - 8);
                sc[0] = (sc[0] & 0x0FFFu) | ((d & 0x000Fu) << 12);
                sc[1] = (sc[1] & 0x0FFFu) | ((d & 0x00F0u) << 8);
                sc[2] = (sc[2] & 0x0FFFu) | ((d & 0x0F00u) << 4);
                sc[3] = (sc[3] & 0x0FFFu) | (d & 0xF000u);
                break;
            }
            case Type::MXFP4:
                bp[0] = 124;  // 2^-3
                break;
            case Type::NVFP4:
                // Avoid NaN scale byte 0x7F
                for (int k = 0; k < 4; ++k) bp[32 + k] = (uint8_t) (0x38 + k);
                break;
            default:
                break;
        }
    }
}

void dequant_row_any(Type t, const uint8_t* row, float* dst, int cols) {
    if (t == Type::F32) {
        std::memcpy(dst, row, (size_t) cols * 4);
    } else if (t == Type::F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row);
        for (int i = 0; i < cols; ++i) dst[i] = f16_to_f32(p[i]);
    } else if (t == Type::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row);
        for (int i = 0; i < cols; ++i) dst[i] = bf16_to_f32(p[i]);
    } else {
        strata::quant::dequant_row(t, row, dst, cols);
    }
}

void cpu_moe_reference(
    Type gt, Type ut, Type dt,
    const std::vector<std::vector<uint8_t>>& gates,
    const std::vector<std::vector<uint8_t>>& ups,
    const std::vector<std::vector<uint8_t>>& downs,
    const std::vector<float>& g_scales,
    const std::vector<float>& u_scales,
    int n_embd, int n_ff, int m,
    const float* x, const MetalExpertCard::Job* jobs, int n_jobs,
    float limit, bool gelu, float situ_beta, float situ_lb,
    float* out) {
    std::vector<float> wrow((size_t) std::max(n_embd, n_ff));
    std::vector<float> h((size_t) n_ff);
    const size_t g_rb = strata::quant::row_bytes((int) gt, n_embd);
    const size_t u_rb = strata::quant::row_bytes((int) ut, n_embd);
    const size_t d_rb = strata::quant::row_bytes((int) dt, n_ff);

    for (int j = 0; j < n_jobs; ++j) {
        const int e = jobs[j].e;
        const int row = jobs[j].row;
        const float* xr = x + (size_t) row * (size_t) n_embd;
        for (int k = 0; k < n_ff; ++k) {
            dequant_row_any(gt, gates[(size_t) e].data() + (size_t) k * g_rb, wrow.data(), n_embd);
            double sg = 0;
            for (int i = 0; i < n_embd; ++i) sg += (double) wrow[i] * (double) xr[i];
            dequant_row_any(ut, ups[(size_t) e].data() + (size_t) k * u_rb, wrow.data(), n_embd);
            double su = 0;
            for (int i = 0; i < n_embd; ++i) su += (double) wrow[i] * (double) xr[i];

            float g = (float) sg * g_scales[(size_t) e];
            float uv = (float) su * u_scales[(size_t) e];
            if (situ_beta > 0.f) {
                if (situ_lb > 0.f) uv = situ_lb * std::tanh(uv / situ_lb);
                h[(size_t) k] = situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * uv;
            } else if (gelu) {
                h[(size_t) k] = 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * uv;
            } else {
                g = std::min(g, limit);
                uv = std::clamp(uv, -limit, limit);
                h[(size_t) k] = g / (1.f + std::exp(-g)) * uv;
            }
        }
        float* dst = out + (size_t) row * (size_t) n_embd;
        for (int i = 0; i < n_embd; ++i) {
            dequant_row_any(dt, downs[(size_t) e].data() + (size_t) i * d_rb, wrow.data(), n_ff);
            double sd = 0;
            for (int k = 0; k < n_ff; ++k) sd += (double) wrow[k] * (double) h[(size_t) k];
            dst[i] += jobs[j].w * (float) sd;
        }
    }
}

bool test_case(Type gt, Type ut, Type dt, const char* label,
               bool gelu, float situ_beta, float situ_lb, std::mt19937& rng) {
    const int n_embd = 512;
    const int n_ff = 256;
    const int n_expert = 4;
    const int m = 3;

    std::vector<std::vector<uint8_t>> gates((size_t) n_expert);
    std::vector<std::vector<uint8_t>> ups((size_t) n_expert);
    std::vector<std::vector<uint8_t>> downs((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) {
        fill_valid_quant_matrix(gt, n_ff, n_embd, gates[(size_t) e], rng);
        fill_valid_quant_matrix(ut, n_ff, n_embd, ups[(size_t) e], rng);
        fill_valid_quant_matrix(dt, n_embd, n_ff, downs[(size_t) e], rng);
    }

    const size_t g_bytes = gates[0].size();
    const size_t u_bytes = ups[0].size();
    const size_t d_bytes = downs[0].size();
    std::vector<uint8_t> g_all((size_t) n_expert * g_bytes);
    std::vector<uint8_t> u_all((size_t) n_expert * u_bytes);
    std::vector<uint8_t> d_all((size_t) n_expert * d_bytes);
    for (int e = 0; e < n_expert; ++e) {
        std::memcpy(g_all.data() + (size_t) e * g_bytes, gates[(size_t) e].data(), g_bytes);
        std::memcpy(u_all.data() + (size_t) e * u_bytes, ups[(size_t) e].data(), u_bytes);
        std::memcpy(d_all.data() + (size_t) e * d_bytes, downs[(size_t) e].data(), d_bytes);
    }

    Layer L{};
    L.exp_gate = g_all.data();
    L.exp_up = u_all.data();
    L.exp_down = d_all.data();
    L.gu_type = (uint32_t) gt;
    L.u_type = (uint32_t) ut;
    L.d_type = (uint32_t) dt;
    L.gu_bytes = g_bytes;
    L.u_bytes = u_bytes;
    L.d_bytes = d_bytes;
    L.gu_stride = g_bytes;
    L.u_stride = u_bytes;

    MetalExpertCard card(1, n_expert, n_embd, n_ff);
    card.claim(512, 64ULL << 20);
    for (int e = 0; e < n_expert; ++e) {
        if (!card.put(L, 0, e, g_bytes + u_bytes + d_bytes)) {
            std::fprintf(stderr, "FAIL %s: put(%d) returned false\n", label, e);
            return false;
        }
    }
    std::vector<float> gs = {1.0f, 1.15f, 0.85f, 1.05f};
    std::vector<float> us = {1.0f, 0.9f, 1.2f, 0.75f};
    card.scales(0, gs, us);

    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x((size_t) m * (size_t) n_embd);
    for (float& v : x) v = xdist(rng);

    std::vector<MetalExpertCard::Job> jobs = {
        {card.slot(0, 0), 0.45f, 0, 0},
        {card.slot(0, 2), 0.55f, 0, 2},
        {card.slot(0, 1), 0.70f, 1, 1},
        {card.slot(0, 3), 0.30f, 1, 3},
        {card.slot(0, 2), 0.60f, 2, 2},
        {card.slot(0, 0), 0.40f, 2, 0},
    };

    std::vector<float> base((size_t) m * (size_t) n_embd, 0.25f);
    std::vector<float> gpu = base;
    std::vector<float> ref = base;

    card.start(L, 0, x.data(), m, jobs.data(), (int) jobs.size(), 7.0f, gelu, situ_beta, situ_lb);
    card.finish_into(gpu.data());
    cpu_moe_reference(gt, ut, dt, gates, ups, downs, gs, us, n_embd, n_ff, m, x.data(), jobs.data(),
                      (int) jobs.size(), 7.0f, gelu, situ_beta, situ_lb, ref.data());

    double max_abs = 0.0, max_ref = 0.0, num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(gpu[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "FAIL %s: non-finite value at %zu (gpu=%f ref=%f)\n", label, i, gpu[i], ref[i]);
            return false;
        }
        const double d = std::abs((double) gpu[i] - (double) ref[i]);
        max_abs = std::max(max_abs, d);
        max_ref = std::max(max_ref, std::abs((double) ref[i]));
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
    const double abs_tol = std::max(1e-3, 1e-4 * max_ref);
    const bool ok = std::isfinite(rel_l2) && rel_l2 < 1e-4 && max_abs <= abs_tol;
    std::printf("%-26s max_abs=%.6g rel_l2=%.6g %s\n", label, max_abs, rel_l2, ok ? "PASS" : "FAIL");
    return ok;
}

void bench_throughput(std::mt19937& rng) {
    // Realistic Qwen3.6 / GLM MoE dimensions: n_embd=2048, n_ff=768, 8 active experts per decode token
    const int n_embd = 2048;
    const int n_ff = 768;
    const int n_expert = 8;
    const Type t = Type::Q4_K;

    std::vector<uint8_t> g, u, d;
    fill_valid_quant_matrix(t, n_ff, n_embd, g, rng);
    fill_valid_quant_matrix(t, n_ff, n_embd, u, rng);
    fill_valid_quant_matrix(t, n_embd, n_ff, d, rng);

    const size_t g_bytes = g.size(), u_bytes = u.size(), d_bytes = d.size();
    std::vector<uint8_t> g_all(n_expert * g_bytes), u_all(n_expert * u_bytes), d_all(n_expert * d_bytes);
    for (int e = 0; e < n_expert; ++e) {
        std::memcpy(g_all.data() + (size_t) e * g_bytes, g.data(), g_bytes);
        std::memcpy(u_all.data() + (size_t) e * u_bytes, u.data(), u_bytes);
        std::memcpy(d_all.data() + (size_t) e * d_bytes, d.data(), d_bytes);
    }

    Layer L{};
    L.exp_gate = g_all.data();
    L.exp_up = u_all.data();
    L.exp_down = d_all.data();
    L.gu_type = (uint32_t) t;
    L.u_type = (uint32_t) t;
    L.d_type = (uint32_t) t;
    L.gu_bytes = g_bytes;
    L.u_bytes = u_bytes;
    L.d_bytes = d_bytes;
    L.gu_stride = g_bytes;
    L.u_stride = u_bytes;

    MetalExpertCard card(1, n_expert, n_embd, n_ff);
    const size_t claimed = card.claim(512, 256ULL << 20);
    for (int e = 0; e < n_expert; ++e) card.put(L, 0, e, g_bytes + u_bytes + d_bytes);
    card.sync();

    std::vector<float> x(n_embd, 0.1f), out(n_embd, 0.0f);
    std::vector<MetalExpertCard::Job> jobs;
    for (int e = 0; e < n_expert; ++e) jobs.push_back({card.slot(0, e), 1.0f / n_expert, 0, e});

    for (int w = 0; w < 5; ++w) {
        card.start(L, 0, x.data(), 1, jobs.data(), (int) jobs.size(), 7.0f, false, 0.f, 0.f);
        card.finish_into(out.data());
    }

    const int iters = 40;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        card.start(L, 0, x.data(), 1, jobs.data(), (int) jobs.size(), 7.0f, false, 0.f, 0.f);
        card.finish_into(out.data());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double bytes_per_call = (double) n_expert * (double) (g_bytes + u_bytes + d_bytes);
    const double gbps = (bytes_per_call / (ms * 1e-3)) / 1e9;
    std::printf("Bench (%s, claimed=%zu MiB, %d x Q4_K 2048x768): %.3f ms/call (%.1f GB/s)\n",
                card.device_name().c_str(), claimed >> 20, n_expert, ms, gbps);
}

}  // namespace

int main() {
    if (!MetalExpertCard::available(256)) {
        std::printf("SKIP: no discrete Metal GPU available\n");
        return 77;
    }

    std::mt19937 rng(42);
    struct Spec {
        Type gt, ut, dt;
        const char* name;
        bool gelu;
        float sb, sl;
    };
    const Spec specs[] = {
        {Type::Q4_K,    Type::Q4_K,    Type::Q4_K,    "Q4_K SwiGLU",         false, 0.f, 0.f},
        {Type::Q5_K,    Type::Q5_K,    Type::Q6_K,    "Q5_K/Q6_K GEGLU",     true,  0.f, 0.f},
        {Type::Q4_K,    Type::Q5_K,    Type::Q6_K,    "Mixed Q4_K+Q5_K SiTU",false, 2.0f, 3.0f},
        {Type::Q8_0,    Type::Q8_0,    Type::Q8_0,    "Q8_0 SwiGLU",         false, 0.f, 0.f},
        {Type::Q2_K,    Type::Q2_K,    Type::Q3_K,    "Q2_K/Q3_K SwiGLU",    false, 0.f, 0.f},
        {Type::Q4_0,    Type::Q4_1,    Type::Q5_0,    "Q4_0/Q4_1/Q5_0",      false, 0.f, 0.f},
        {Type::Q5_1,    Type::Q5_1,    Type::Q4_0,    "Q5_1/Q4_0",           false, 0.f, 0.f},
        {Type::IQ2_XXS, Type::IQ2_XS,  Type::IQ3_XXS, "IQ2_XXS/IQ2_XS/IQ3",  false, 0.f, 0.f},
        {Type::IQ3_S,   Type::IQ2_S,   Type::IQ4_XS,  "IQ3_S/IQ2_S/IQ4_XS",  false, 0.f, 0.f},
        {Type::IQ4_NL,  Type::IQ1_S,   Type::IQ1_M,   "IQ4_NL/IQ1_S/IQ1_M",  false, 0.f, 0.f},
        {Type::MXFP4,   Type::NVFP4,   Type::Q2_0,    "MXFP4/NVFP4/Q2_0",    false, 0.f, 0.f},
        {Type::F16,     Type::BF16,    Type::F32,     "F16/BF16/F32",        false, 0.f, 0.f},
    };

    bool all_ok = true;
    for (const auto& s : specs) {
        all_ok &= test_case(s.gt, s.ut, s.dt, s.name, s.gelu, s.sb, s.sl, rng);
    }
    bench_throughput(rng);
    return all_ok ? 0 : 1;
}
