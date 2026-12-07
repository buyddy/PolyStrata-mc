// src/poly/metal_expert_card.hpp - Tier 2 discrete Metal GPU expert card (e.g. AMD Radeon RX Vega 64 on Intel Mac).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::poly {

struct Layer;

class MetalExpertCard {
public:
    struct Job {
        const uint8_t* slot;
        float w;
        int row;
        int e;
    };

    /// Returns true if a non-lowPower, non-unified Metal GPU with at least `min_vram_mib` working set exists.
    static bool available(int min_vram_mib = 1024);

    /// Returns true if MetalExpertCard supports the given GGML/Strata quant type id.
    static bool supports_type(int type);

    MetalExpertCard(int n_layer, int n_expert, int n_embd, int n_ff);
    ~MetalExpertCard();

    MetalExpertCard(const MetalExpertCard&) = delete;
    MetalExpertCard& operator=(const MetalExpertCard&) = delete;

    /// Reserve up to `most` bytes while leaving `reserve_mib` MiB free in the GPU's working set.
    size_t claim(int reserve_mib, size_t most);

    /// Copy one expert (gate, up, down) to a private Metal VRAM slab. Returns false if full or unsupported type.
    bool put(const Layer& L, int il, int e, size_t slot_bytes);

    /// Store per-expert gate/up scaling factors (NVFP4) for layer `il`.
    void scales(int il, const std::vector<float>& gate, const std::vector<float>& up);

    /// Non-null synthetic token if expert (il, e) resides on Metal card; nullptr otherwise.
    const uint8_t* slot(int il, int e) const;

    int held() const;
    size_t used() const;
    size_t claimed() const;
    size_t slab_count() const;
    const std::string& device_name() const;

    /// Dispatch gate/up + activation + down + reduce asynchronously for `n` expert jobs over `m` input rows.
    void start(const Layer& L, int il, const float* x, int m, const Job* jobs, int n, float limit, bool gelu,
               float situ_beta, float situ_lb);

    /// Wait for start() to finish and add its weighted rows onto `rows` (`m * n_embd` floats).
    void finish_into(float* rows);

    /// Wait for any in-flight uploads or compute work to finish.
    void sync();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::poly
