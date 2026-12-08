// Run with the pinned Gemma 4 E4B F16 mmproj, optionally followed by a
// different GGUF (e.g. the language model) that must be rejected.
#include "gemma4_vision_stem.h"
#include <fstream>
#include <cmath>
#include <iostream>

int main(int argc, char** argv) {
    using namespace strata_vit;
    if (argc < 2 || argc > 4) return 2;
    Gguf mm;
    Gemma4VisionLayout layout;
    std::string err;
    if (!mm.open(argv[1], err) ||
        !Gemma4VisionLayout::load(mm, 2560, layout, err)) {
        std::cerr << err << '\n';
        return 1;
    }
    const auto* projection = layout.projection;
    if (Gemma4VisionLayout::load(mm, 3072, layout, err) ||
        err.find("language model width") == std::string::npos ||
        layout.projection != projection) {
        std::cerr << "wrong LM width accepted or validation mutated prior layout\n";
        return 1;
    }
    if (argc >= 3) {
        Gguf wrong;
        if (!wrong.open(argv[2], err) ||
            Gemma4VisionLayout::load(wrong, 2560, layout, err) ||
            err.find("clip/gemma4v") == std::string::npos) {
            std::cerr << "wrong projector rejection test failed: " << err << '\n';
            return 1;
        }
    }
    if (!layout.patch_weight || !layout.position || !projection ||
        layout.block.front().q.clip[0] >= layout.block.front().q.clip[1] ||
        layout.block.back().ffn_post == nullptr) {
        std::cerr << "incomplete projector layout\n";
        return 1;
    }
    if (argc == 4) {
        std::vector<float> w(layout.patch_weight->nelem()), pos(layout.position->nelem());
        if (!mm.read_f32(*layout.patch_weight, w.data(), err) ||
            !mm.read_f32(*layout.position, pos.data(), err)) {
            std::cerr << err << '\n';
            return 1;
        }
        std::ofstream out(argv[3], std::ios::binary);
        for (int n = 0; n < 3; ++n) {
            Gemma4PatchRgb pixels;
            for (size_t i = 0; i < pixels.size(); ++i)
                pixels[i] = static_cast<float>((i * 17 + n * 29) % 101) / 100.f;
            const auto width = Gemma4VisionLayout::width;
            auto emb = gemma4_patch_embed(pixels, w.data(), pos.data() + n * width,
                pos.data() + (Gemma4VisionLayout::position_count + 2*n) * width);
            if (!out.write(reinterpret_cast<const char*>(emb.data()), emb.size() * sizeof(float))) return 1;
        }
        out.close();
        if (!out) return 1;
    }
    std::cout << "PASS: E4B native vision layout, 16 layers, 448 clamps, mismatched model rejected\n";
}
