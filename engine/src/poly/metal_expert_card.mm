// src/poly/metal_expert_card.mm - Discrete Metal GPU (AMD Vega 64) Tier 2 expert card implementation.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_expert_card.hpp"
#include "engine.hpp"
#include "strata/quant/types.hpp"
#include "metal_expert_card_src.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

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
static_assert(sizeof(MetalJobDesc) == 88, "MetalJobDesc ABI must match Metal shader");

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
static_assert(sizeof(MetalRunParams) == 32, "MetalRunParams ABI must match Metal shader");

struct SlotEntry {
    uint32_t slab = 0;
    uint64_t gate_off = 0;
    uint64_t up_off = 0;
    uint64_t down_off = 0;
    uint64_t gate_row_bytes = 0;
    uint64_t up_row_bytes = 0;
    uint64_t down_row_bytes = 0;
    int32_t  gu_type = 0;
    int32_t  u_type = 0;
    int32_t  d_type = 0;
};

constexpr size_t kAlign = 64;
constexpr int kMaxSlabs = 8;

inline size_t align_up(size_t v, size_t a = kAlign) {
    return (v + a - 1) & ~(a - 1);
}

id<MTLDevice> pick_discrete_metal_device(int min_vram_mib) {
    NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
    id<MTLDevice> best = nil;
    uint64_t best_ws = 0;
    const uint64_t min_bytes = (uint64_t) std::max(0, min_vram_mib) * (1024ULL * 1024ULL);
    for (id<MTLDevice> d in devs) {
        if ([d isLowPower] || [d hasUnifiedMemory]) continue;
        const uint64_t ws = [d recommendedMaxWorkingSetSize];
        if (ws < min_bytes) continue;
        if (!best || ws > best_ws) {
            best = d;
            best_ws = ws;
        }
    }
    if (best) [best retain];
    [devs release];
    return best;
}

id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name,
                                     int gu_t, int u_t, int d_t) {
    NSError* err = nil;
    MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
    [cv setConstantValue:&gu_t type:MTLDataTypeInt atIndex:0];
    [cv setConstantValue:&u_t type:MTLDataTypeInt atIndex:1];
    [cv setConstantValue:&d_t type:MTLDataTypeInt atIndex:2];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:cv error:&err];
    [cv release];
    if (!fn) {
        std::string msg = err ? [[err localizedDescription] UTF8String] : "missing function";
        if (err) [err release];
        throw std::runtime_error("MetalExpertCard: missing Metal function " + std::string([name UTF8String]) + ": " + msg);
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    [fn release];
    if (!pso) {
        std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
        if (err) [err release];
        throw std::runtime_error("MetalExpertCard: pipeline creation failed for " +
                                 std::string([name UTF8String]) + ": " + msg);
    }
    return pso;
}

}  // namespace

struct MetalExpertCard::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    std::unordered_map<uint64_t, id<MTLComputePipelineState>> pso_gate_up_cache;
    std::unordered_map<int, id<MTLComputePipelineState>> pso_down_cache;
    id<MTLComputePipelineState> pso_reduce = nil;
    std::string dev_name;

    int n_layer = 0, n_expert = 0, n_embd = 0, n_ff = 0;
    size_t claimed_bytes = 0;
    size_t slab_cap = 2ULL << 30;
    size_t used_bytes = 0;
    int held_count = 0;

    std::vector<const uint8_t*> slots;
    std::vector<SlotEntry> slot_entries;
    std::vector<std::vector<float>> gate_scales;
    std::vector<std::vector<float>> up_scales;

    std::vector<id<MTLBuffer>> slabs;
    std::vector<size_t> slab_used;
    id<MTLBuffer> dummy_slab = nil;

    // Upload batching state during fill_expert_card()
    id<MTLBuffer> stage_buf = nil;
    size_t stage_cap = 0;
    size_t stage_used = 0;
    id<MTLCommandBuffer> upload_cmd = nil;
    id<MTLBlitCommandEncoder> upload_blit = nil;

    // Execution buffers
    id<MTLBuffer> params_buf = nil;
    id<MTLBuffer> x_in_buf = nil;
    id<MTLBuffer> jobs_buf = nil;
    id<MTLBuffer> act_buf = nil;
    id<MTLBuffer> down_tmp_buf = nil;
    id<MTLBuffer> out_buf = nil;
    int cap_rows = 0;
    int cap_jobs = 0;

    id<MTLCommandBuffer> active_cmd = nil;
    int active_m = 0;

    Impl(int nl, int ne, int embd, int ff)
        : n_layer(nl), n_expert(ne), n_embd(embd), n_ff(ff),
          slots((size_t) nl * (size_t) ne, nullptr),
          gate_scales((size_t) nl),
          up_scales((size_t) nl) {
        @autoreleasepool {
            device = pick_discrete_metal_device(1);
            if (!device) {
                throw std::runtime_error("MetalExpertCard: no discrete Metal GPU found");
            }
            dev_name = [[device name] UTF8String];
            queue = [device newCommandQueue];
            if (!queue) {
                throw std::runtime_error("MetalExpertCard: failed to create MTLCommandQueue on " + dev_name);
            }

            const size_t max_buf = (size_t) [device maxBufferLength];
            // Stay well under maxBufferLength (3.5 GiB on Vega 64) and align slab ceiling to 2 GiB
            slab_cap = std::min<size_t>(align_up(max_buf > (16ULL << 20) ? max_buf - (16ULL << 20) : max_buf, 4096),
                                        2ULL << 30);

            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if ([opts respondsToSelector:@selector(setMathMode:)]) {
                [opts setMathMode:MTLMathModeSafe];
            } else {
                #pragma clang diagnostic push
                #pragma clang diagnostic ignored "-Wdeprecated-declarations"
                [opts setFastMathEnabled:NO];
                #pragma clang diagnostic pop
            }
            NSString* src = [NSString stringWithUTF8String:metal_expert_card_shader_source()];
            lib = [device newLibraryWithSource:src options:opts error:&err];
            [opts release];
            if (!lib) {
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
                if (err) [err release];
                throw std::runtime_error("MetalExpertCard: Metal shader compile failed on " + dev_name + ": " + msg);
            }
            pso_reduce = make_pso(device, lib, @"metal_expert_reduce", -1, -1, -1);

            dummy_slab = [device newBufferWithLength:64 options:MTLResourceStorageModePrivate];
            params_buf = [device newBufferWithLength:sizeof(MetalRunParams) options:MTLResourceStorageModeShared];
            ensure_exec_capacity(32, 256);
        }
    }

    ~Impl() {
        @autoreleasepool {
            sync_compute();
            flush_uploads();
            for (id<MTLBuffer> b : slabs) [b release];
            slabs.clear();
            if (dummy_slab) [dummy_slab release];
            if (stage_buf) [stage_buf release];
            if (params_buf) [params_buf release];
            if (x_in_buf) [x_in_buf release];
            if (jobs_buf) [jobs_buf release];
            if (act_buf) [act_buf release];
            if (down_tmp_buf) [down_tmp_buf release];
            if (out_buf) [out_buf release];
            if (pso_reduce) [pso_reduce release];
            for (auto& kv : pso_gate_up_cache) [kv.second release];
            for (auto& kv : pso_down_cache) [kv.second release];
            if (lib) [lib release];
            if (queue) [queue release];
            if (device) [device release];
        }
    }

    id<MTLComputePipelineState> gate_up_pso(int gu_t, int u_t) {
        const uint64_t key = (uint64_t(uint32_t(gu_t)) << 32) | uint32_t(u_t);
        auto it = pso_gate_up_cache.find(key);
        if (it != pso_gate_up_cache.end()) return it->second;
        id<MTLComputePipelineState> p = make_pso(device, lib, @"metal_expert_gate_up", gu_t, u_t, -1);
        pso_gate_up_cache[key] = p;
        return p;
    }

    id<MTLComputePipelineState> down_pso(int d_t) {
        auto it = pso_down_cache.find(d_t);
        if (it != pso_down_cache.end()) return it->second;
        id<MTLComputePipelineState> p = make_pso(device, lib, @"metal_expert_down", -1, -1, d_t);
        pso_down_cache[d_t] = p;
        return p;
    }

    void ensure_exec_capacity(int rows, int jobs) {
        if (rows <= cap_rows && jobs <= cap_jobs) return;
        const int new_rows = std::max(cap_rows, std::max(rows, 32));
        const int new_jobs = std::max(cap_jobs, std::max(jobs, 256));
        if (new_rows != cap_rows) {
            if (x_in_buf) [x_in_buf release];
            if (out_buf) [out_buf release];
            x_in_buf = [device newBufferWithLength:(size_t) new_rows * (size_t) n_embd * sizeof(float)
                                           options:MTLResourceStorageModeShared];
            out_buf = [device newBufferWithLength:(size_t) new_rows * (size_t) n_embd * sizeof(float)
                                          options:MTLResourceStorageModeShared];
            if (!x_in_buf || !out_buf) {
                throw std::runtime_error("MetalExpertCard: failed to allocate row IO buffers");
            }
            cap_rows = new_rows;
        }
        if (new_jobs != cap_jobs) {
            if (jobs_buf) [jobs_buf release];
            if (act_buf) [act_buf release];
            if (down_tmp_buf) [down_tmp_buf release];
            jobs_buf = [device newBufferWithLength:(size_t) new_jobs * sizeof(MetalJobDesc)
                                           options:MTLResourceStorageModeShared];
            act_buf = [device newBufferWithLength:(size_t) new_jobs * (size_t) n_ff * sizeof(float)
                                          options:MTLResourceStorageModePrivate];
            down_tmp_buf = [device newBufferWithLength:(size_t) new_jobs * (size_t) n_embd * sizeof(float)
                                               options:MTLResourceStorageModePrivate];
            if (!jobs_buf || !act_buf || !down_tmp_buf) {
                throw std::runtime_error("MetalExpertCard: failed to allocate job scratch buffers");
            }
            cap_jobs = new_jobs;
        }
    }

    void ensure_stage(size_t need) {
        if (stage_buf && stage_used + need <= stage_cap) return;
        flush_uploads();
        const size_t target = std::max<size_t>(32ULL << 20, need);
        if (!stage_buf || stage_cap < target) {
            if (stage_buf) [stage_buf release];
            stage_buf = [device newBufferWithLength:target options:MTLResourceStorageModeShared];
            if (!stage_buf) {
                throw std::runtime_error("MetalExpertCard: failed to allocate Metal staging buffer");
            }
            stage_cap = target;
            stage_used = 0;
        }
    }

    void begin_upload_batch() {
        if (!upload_cmd) {
            upload_cmd = [[queue commandBuffer] retain];
            upload_blit = [[upload_cmd blitCommandEncoder] retain];
        }
    }

    void flush_uploads() {
        if (!upload_cmd) return;
        @autoreleasepool {
            if (upload_blit) {
                [upload_blit endEncoding];
                [upload_blit release];
                upload_blit = nil;
            }
            [upload_cmd commit];
            [upload_cmd waitUntilCompleted];
            [upload_cmd release];
            upload_cmd = nil;
            stage_used = 0;
        }
    }

    void sync_compute() {
        if (!active_cmd) return;
        @autoreleasepool {
            [active_cmd waitUntilCompleted];
            MTLCommandBufferStatus st = [active_cmd status];
            if (st == MTLCommandBufferStatusError) {
                NSError* err = [active_cmd error];
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown Metal execution error";
                [active_cmd release];
                active_cmd = nil;
                throw std::runtime_error("MetalExpertCard: command buffer failed: " + msg);
            }
            [active_cmd release];
            active_cmd = nil;
        }
    }

    size_t claim(int reserve_mib, size_t most) {
        const size_t working_set = (size_t) [device recommendedMaxWorkingSetSize];
        const size_t reserve = (size_t) std::max(0, reserve_mib) << 20;
        const size_t avail = working_set > reserve ? working_set - reserve : 0;
        // Leave headroom for Metal scratch / command buffers (64 MiB max budget)
        const size_t scratch_room = 64ULL << 20;
        const size_t usable = avail > scratch_room ? avail - scratch_room : 0;
        const size_t max_slabs_bytes = (size_t) kMaxSlabs * slab_cap;
        claimed_bytes = std::min({usable, most, max_slabs_bytes});
        return claimed_bytes;
    }

    bool allocate_in_slabs(size_t need_bytes, uint32_t& out_slab, uint64_t& out_off) {
        if (used_bytes + need_bytes > claimed_bytes) return false;
        if (!slabs.empty()) {
            const size_t last = slabs.size() - 1;
            const size_t off = align_up(slab_used[last]);
            const size_t cap = (size_t) [slabs[last] length];
            if (off + need_bytes <= cap) {
                out_slab = (uint32_t) last;
                out_off = (uint64_t) off;
                slab_used[last] = off + need_bytes;
                return true;
            }
        }
        if ((int) slabs.size() >= kMaxSlabs) return false;
        const size_t rem_budget = claimed_bytes > used_bytes ? claimed_bytes - used_bytes : 0;
        const size_t new_len = std::max(need_bytes, std::min(slab_cap, rem_budget));
        if (new_len < need_bytes) return false;
        @autoreleasepool {
            id<MTLBuffer> buf = [device newBufferWithLength:new_len options:MTLResourceStorageModePrivate];
            if (!buf) return false;
            slabs.push_back(buf);
            slab_used.push_back(need_bytes);
            out_slab = (uint32_t) (slabs.size() - 1);
            out_off = 0;
            return true;
        }
    }

    bool put(const Layer& L, int il, int e, size_t /*slot_bytes*/) {
        if (il < 0 || il >= n_layer || e < 0 || e >= n_expert) return false;
        if (!MetalExpertCard::supports_type((int) L.gu_type) ||
            !MetalExpertCard::supports_type((int) L.u_type) ||
            !MetalExpertCard::supports_type((int) L.d_type)) {
            return false;
        }
        const size_t g_sz = L.gu_bytes;
        const size_t u_sz = L.u_bytes;
        const size_t d_sz = L.d_bytes;
        const size_t g_al = align_up(g_sz);
        const size_t u_al = align_up(u_sz);
        const size_t d_al = align_up(d_sz);
        const size_t total = g_al + u_al + d_al;

        uint32_t slab_idx = 0;
        uint64_t base_off = 0;
        if (!allocate_in_slabs(total, slab_idx, base_off)) return false;

        @autoreleasepool {
            ensure_stage(total);
            begin_upload_batch();

            uint8_t* dst = static_cast<uint8_t*>([stage_buf contents]) + stage_used;
            const size_t s_g = stage_used;
            const size_t s_u = s_g + g_al;
            const size_t s_d = s_u + u_al;
            std::memcpy(dst, L.exp_gate + (size_t) e * L.gu_stride, g_sz);
            std::memcpy(dst + g_al, L.exp_up + (size_t) e * L.u_stride, u_sz);
            std::memcpy(dst + g_al + u_al, L.exp_down + (size_t) e * L.d_bytes, d_sz);
            stage_used += total;

            id<MTLBuffer> dst_buf = slabs[slab_idx];
            [upload_blit copyFromBuffer:stage_buf sourceOffset:s_g toBuffer:dst_buf destinationOffset:base_off size:g_sz];
            [upload_blit copyFromBuffer:stage_buf sourceOffset:s_u toBuffer:dst_buf destinationOffset:base_off + g_al size:u_sz];
            [upload_blit copyFromBuffer:stage_buf sourceOffset:s_d toBuffer:dst_buf destinationOffset:base_off + g_al + u_al size:d_sz];
        }

        SlotEntry se;
        se.slab = slab_idx;
        se.gate_off = base_off;
        se.up_off = base_off + g_al;
        se.down_off = base_off + g_al + u_al;
        se.gate_row_bytes = strata::quant::row_bytes((int) L.gu_type, n_embd);
        se.up_row_bytes = strata::quant::row_bytes((int) L.u_type, n_embd);
        se.down_row_bytes = strata::quant::row_bytes((int) L.d_type, n_ff);
        se.gu_type = (int32_t) L.gu_type;
        se.u_type = (int32_t) L.u_type;
        se.d_type = (int32_t) L.d_type;

        slot_entries.push_back(se);
        const uintptr_t token = (uintptr_t) slot_entries.size();  // 1-based non-null handle
        slots[(size_t) il * (size_t) n_expert + (size_t) e] = reinterpret_cast<const uint8_t*>(token);
        used_bytes += total;
        ++held_count;
        return true;
    }

    void start(const Layer& /*L*/, int il, const float* x, int m, const Job* jobs, int n,
               float limit, bool gelu, float situ_beta, float situ_lb) {
        if (n <= 0 || m <= 0) return;
        flush_uploads();
        sync_compute();

        @autoreleasepool {
            ensure_exec_capacity(m, n);

            std::memcpy([x_in_buf contents], x, (size_t) m * (size_t) n_embd * sizeof(float));

            auto* jdst = static_cast<MetalJobDesc*>([jobs_buf contents]);
            const auto& gs_vec = gate_scales[(size_t) il];
            const auto& us_vec = up_scales[(size_t) il];
            for (int j = 0; j < n; ++j) {
                const uintptr_t idx1 = reinterpret_cast<uintptr_t>(jobs[j].slot);
                if (idx1 == 0 || idx1 > slot_entries.size()) {
                    throw std::runtime_error("MetalExpertCard::start: invalid expert slot handle");
                }
                const SlotEntry& se = slot_entries[idx1 - 1];
                MetalJobDesc d{};
                d.slab = se.slab;
                d.gate_off = se.gate_off;
                d.up_off = se.up_off;
                d.down_off = se.down_off;
                d.gate_row_bytes = se.gate_row_bytes;
                d.up_row_bytes = se.up_row_bytes;
                d.down_row_bytes = se.down_row_bytes;
                d.row = jobs[j].row;
                d.gu_type = se.gu_type;
                d.u_type = se.u_type;
                d.d_type = se.d_type;
                d.w = jobs[j].w;
                d.gate_scale = (!gs_vec.empty() && jobs[j].e >= 0 && (size_t) jobs[j].e < gs_vec.size())
                                   ? gs_vec[(size_t) jobs[j].e]
                                   : 1.0f;
                d.up_scale = (!us_vec.empty() && jobs[j].e >= 0 && (size_t) jobs[j].e < us_vec.size())
                                 ? us_vec[(size_t) jobs[j].e]
                                 : 1.0f;
                jdst[j] = d;
            }

            auto* p = static_cast<MetalRunParams*>([params_buf contents]);
            p->n_embd = n_embd;
            p->n_ff = n_ff;
            p->m = m;
            p->n_jobs = n;
            p->limit = limit;
            p->gelu = gelu ? 1 : 0;
            p->situ_beta = situ_beta;
            p->situ_lb = situ_lb;

            id<MTLCommandBuffer> cmd = [[queue commandBuffer] retain];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            auto bind_slabs = [&](id<MTLComputeCommandEncoder> e) {
                for (int s = 0; s < kMaxSlabs; ++s) {
                    id<MTLBuffer> b = s < (int) slabs.size() ? slabs[(size_t) s] : dummy_slab;
                    [e setBuffer:b offset:0 atIndex:(NSUInteger) (1 + s)];
                }
            };

            const MTLSize tg64 = MTLSizeMake(64, 1, 1);
            int u_gu = jdst[0].gu_type, u_u = jdst[0].u_type, u_d = jdst[0].d_type;
            for (int j = 1; j < n; ++j) {
                if (jdst[j].gu_type != u_gu) u_gu = -1;
                if (jdst[j].u_type != u_u) u_u = -1;
                if (jdst[j].d_type != u_d) u_d = -1;
            }
            id<MTLComputePipelineState> pso_gu = gate_up_pso(u_gu, u_u);
            id<MTLComputePipelineState> pso_dn = down_pso(u_d);

            // Pass 1: gate + up + activation
            [enc setComputePipelineState:pso_gu];
            [enc setBuffer:params_buf offset:0 atIndex:0];
            bind_slabs(enc);
            [enc setBuffer:jobs_buf offset:0 atIndex:9];
            [enc setBuffer:x_in_buf offset:0 atIndex:10];
            [enc setBuffer:act_buf offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((n_ff + 3) / 4), (NSUInteger) n, 1)
                threadsPerThreadgroup:tg64];

            // Pass 2: down projection
            [enc setComputePipelineState:pso_dn];
            [enc setBuffer:params_buf offset:0 atIndex:0];
            bind_slabs(enc);
            [enc setBuffer:jobs_buf offset:0 atIndex:9];
            [enc setBuffer:act_buf offset:0 atIndex:10];
            [enc setBuffer:down_tmp_buf offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((n_embd + 3) / 4), (NSUInteger) n, 1)
                threadsPerThreadgroup:tg64];

            // Pass 3: deterministic weighted reduction into out_buf
            const size_t total_out = (size_t) m * (size_t) n_embd;
            [enc setComputePipelineState:pso_reduce];
            [enc setBuffer:params_buf offset:0 atIndex:0];
            [enc setBuffer:jobs_buf offset:0 atIndex:1];
            [enc setBuffer:down_tmp_buf offset:0 atIndex:2];
            [enc setBuffer:out_buf offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((total_out + 63) / 64), 1, 1)
                threadsPerThreadgroup:tg64];

            [enc endEncoding];
            [cmd commit];
            active_cmd = cmd;
            active_m = m;
        }
    }

    void finish_into(float* rows) {
        if (active_m <= 0) return;
        sync_compute();
        const float* out = static_cast<const float*>([out_buf contents]);
        const size_t count = (size_t) active_m * (size_t) n_embd;
        for (size_t i = 0; i < count; ++i) {
            rows[i] += out[i];
        }
        active_m = 0;
    }
};

bool MetalExpertCard::available(int min_vram_mib) {
    @autoreleasepool {
        id<MTLDevice> dev = pick_discrete_metal_device(min_vram_mib);
        if (!dev) return false;
        [dev release];
        return true;
    }
}

bool MetalExpertCard::supports_type(int type) {
    using strata::quant::Type;
    switch ((Type) type) {
        case Type::F32:
        case Type::F16:
        case Type::BF16:
        case Type::Q4_0:
        case Type::Q4_1:
        case Type::Q5_0:
        case Type::Q5_1:
        case Type::Q8_0:
        case Type::Q2_K:
        case Type::Q3_K:
        case Type::Q4_K:
        case Type::Q5_K:
        case Type::Q6_K:
        case Type::IQ2_XXS:
        case Type::IQ2_XS:
        case Type::IQ3_XXS:
        case Type::IQ1_S:
        case Type::IQ4_NL:
        case Type::IQ3_S:
        case Type::IQ2_S:
        case Type::IQ4_XS:
        case Type::IQ1_M:
        case Type::MXFP4:
        case Type::NVFP4:
        case Type::Q2_0:
            return true;
        default:
            return false;
    }
}

MetalExpertCard::MetalExpertCard(int n_layer, int n_expert, int n_embd, int n_ff)
    : impl_(std::make_unique<Impl>(n_layer, n_expert, n_embd, n_ff)) {}

MetalExpertCard::~MetalExpertCard() = default;

size_t MetalExpertCard::claim(int reserve_mib, size_t most) {
    return impl_->claim(reserve_mib, most);
}

bool MetalExpertCard::put(const Layer& L, int il, int e, size_t slot_bytes) {
    return impl_->put(L, il, e, slot_bytes);
}

void MetalExpertCard::scales(int il, const std::vector<float>& gate, const std::vector<float>& up) {
    if (il < 0 || il >= impl_->n_layer) return;
    impl_->gate_scales[(size_t) il] = gate;
    impl_->up_scales[(size_t) il] = up;
}

const uint8_t* MetalExpertCard::slot(int il, int e) const {
    if (il < 0 || il >= impl_->n_layer || e < 0 || e >= impl_->n_expert) return nullptr;
    return impl_->slots[(size_t) il * (size_t) impl_->n_expert + (size_t) e];
}

int MetalExpertCard::held() const { return impl_->held_count; }
size_t MetalExpertCard::used() const { return impl_->used_bytes; }
size_t MetalExpertCard::claimed() const { return impl_->claimed_bytes; }
size_t MetalExpertCard::slab_count() const { return impl_->slabs.size(); }
const std::string& MetalExpertCard::device_name() const { return impl_->dev_name; }

void MetalExpertCard::start(const Layer& L, int il, const float* x, int m, const Job* jobs, int n,
                            float limit, bool gelu, float situ_beta, float situ_lb) {
    impl_->start(L, il, x, m, jobs, n, limit, gelu, situ_beta, situ_lb);
}

void MetalExpertCard::finish_into(float* rows) {
    impl_->finish_into(rows);
}

void MetalExpertCard::sync() {
    impl_->flush_uploads();
    impl_->sync_compute();
}

}  // namespace strata::poly
