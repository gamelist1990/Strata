#pragma once
#include "strata/core/gemma4_dense_layout.hpp"

namespace strata::core {
struct Gemma4DenseDeviceBudget {
    uint64_t resident_weights, host_ple_table, keys_and_values, logits, attention_workspace;
    uint64_t total_known_device_bytes() const {
        return resident_weights + keys_and_values + logits + attention_workspace;
    }
    static Gemma4DenseDeviceBudget estimate(const GgufModel& model,const Gemma4DenseLayout& layout,
                                           uint32_t slots,uint32_t context,size_t kv_element_bytes) {
        if(!slots || slots>8 || !context || context>layout.context ||
           (kv_element_bytes!=2 && kv_element_bytes!=4))
            throw std::invalid_argument("Gemma4: invalid slot budget");
        const auto* ple=model.find("per_layer_token_embd.weight");
        if(!ple) throw std::invalid_argument("Gemma4: missing PLE table");
        const uint64_t ple_bytes=tensor_payload_bytes(*ple);
        if(ple_bytes>=layout.mapped_weight_bytes) throw std::invalid_argument("Gemma4: invalid weight budget");
        uint64_t kv=0;
        for (size_t i=0;i<layout.layers.size();++i) {
            const auto& l=layout.layers[i];
            if(l.kv_owner!=i) continue;
            const uint64_t positions=l.sliding ? std::min(context,512u) : context;
            kv += positions*l.head_width*2/* heads */*2/* key + value */*kv_element_bytes*slots;
        }
        // Shared workspace for one slot's multipass attention at a time
        // (worst case full width 512). Excludes driver overhead, graph,
        // tokenizer/media, and alignment/allocator overhead.
        const uint64_t scratch=(8ull*context + 8ull*512*((context+63)/64))*sizeof(float);
        return {layout.mapped_weight_bytes-ple_bytes,ple_bytes,kv,slots*262144ull*sizeof(float),scratch};
    }
};
}
