#include "strata/core/gemma4_dense_layout.hpp"
#include <cstdio>
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        const auto g = strata::GgufModel::open(argv[1]);
        const auto l = strata::core::Gemma4DenseLayout::read(g);
        if (l.layers.size()!=42 || l.layers[0].head_width!=256 || l.layers[5].head_width!=512 ||
            l.layers[24].kv_owner!=22 || l.layers[41].kv_owner!=23 || !l.mapped_weight_bytes) return 3;
        std::printf("Gemma4 E4B: %zu layers, %u context, %llu weight bytes\n", l.layers.size(), l.context,
                    (unsigned long long)l.mapped_weight_bytes);
        try {
            const auto bad = strata::GgufModel::open(argv[2]);
            (void) strata::core::Gemma4DenseLayout::read(bad);
            return 4;
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()) != "Gemma4: incompatible architecture") throw;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 5;
    }
    return 0;
}
