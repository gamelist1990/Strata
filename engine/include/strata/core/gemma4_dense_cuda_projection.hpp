#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <limits>

namespace strata::kernels {
inline constexpr int gemma4_wmma_probe_splits = 8;
void gemma4_q4_wmma_probe(const void* weights,const float* x,float* y,
                          int ni,int no,int cols,bool refine,float* temp,void* stream);
void gemma4_q4_wmma_probe_w1024(const void* weights,const float* x,float* y,
                                int ni,int no,int cols,bool refine,float* temp,void* stream);
void dense_q4_wide_f32(const void* weights,const float* x,float* y,int n_in,int n_out,int ncols,void* stream);
}
namespace strata::core {

// Validated contiguous Q4_0 rows from a mapped Dense weight. The model
// mapping must outlive this view; page-aligned owning device storage belongs
// to the CUDA worker. Subsets let tests exercise real rows with bounded VRAM.
class DenseQ4Projection {
    const uint8_t* weights_;
    int in_, out_;
    DenseQ4Projection(const uint8_t* weights, int in, int out) : weights_(weights), in_(in), out_(out) {}
public:
    static DenseQ4Projection get(const GgufModel& model, const std::string& name,
                                 size_t first=0, size_t count=0) {
        size_t shard=0;
        const auto* t=model.find(name,&shard);
        if (!t || t->type!=2 || t->shape.size()!=2 || !t->shape[0] || t->shape[0]%32 ||
            t->shape[0]>static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
            !model.in_bounds(*t,shard) || first>=t->shape[1])
            throw std::invalid_argument("Strata Dense: invalid Q4_0 projection "+name);
        if (!count) count=t->shape[1]-first;
        if (count>t->shape[1]-first || count>static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::out_of_range("Strata Dense: invalid Q4_0 row range "+name);
        const auto* p=model.shard(shard).tensor_data(*t);
        return {p+first*(t->shape[0]/32)*18,static_cast<int>(t->shape[0]),static_cast<int>(count)};
    }
    int in() const { return in_; }
    int out() const { return out_; }
    size_t row_bytes() const { return (static_cast<size_t>(in_)/32)*18; }
    size_t bytes() const { return row_bytes()*out_; }
    const uint8_t* mapped_rows() const { return weights_; }
    size_t scratch_bytes(int batch) const {
        if (batch<1 || batch>8) throw std::invalid_argument("Strata Dense: invalid MMVQ batch size");
        return kernels::native_q8_1_bytes(in_,batch);
    }
    // All operands are distinct, aligned device pointers. Workspace must
    // contain at least scratch_bytes(batch); outputs are [batch][out].
    void enqueue(const void* device_weights,const float* inputs,void* scratch,
                 float* outputs,int batch,void* stream) const {
        (void)scratch_bytes(batch);
        if (!device_weights || !inputs || !scratch || !outputs || !stream)
            throw std::invalid_argument("Strata Dense: missing CUDA projection buffer");
        kernels::native_q4_0_f32(device_weights,inputs,scratch,outputs,in_,out_,batch,stream);
    }
};
} // namespace strata::core
