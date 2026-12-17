#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace strata::minicpm5 {

// Exact GGML quantization types used by MiniCPM5-15B-A2.5B Q4_K_M & DSpark
enum GgmlType : uint32_t {
    GGML_F32  = 0,
    GGML_F16  = 1,
    GGML_Q4_K = 12,
    GGML_Q6_K = 14,
    GGML_BF16 = 30,
};

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;
    size_t nbytes = 0;
    const uint8_t* data = nullptr;
};

inline size_t ggml_row_bytes(uint32_t type, uint64_t ne0) {
    switch (type) {
        case GGML_F32:  return (size_t) ne0 * 4;
        case GGML_F16:  return (size_t) ne0 * 2;
        case GGML_BF16: return (size_t) ne0 * 2;
        case GGML_Q4_K: return (size_t) (ne0 / 256) * 144;
        case GGML_Q6_K: return (size_t) (ne0 / 256) * 210;
        default: throw std::runtime_error("minicpm5: unsupported ggml type " + std::to_string(type));
    }
}

class GgufFile {
public:
    ~GgufFile() { close(); }

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("minicpm5: cannot open " + path);
        struct stat st{};
        if (fstat(fd_, &st) != 0) { ::close(fd_); fd_ = -1; throw std::runtime_error("minicpm5: fstat failed"); }
        file_size_ = (size_t) st.st_size;
        map_ = (const uint8_t*) mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (map_ == MAP_FAILED) { map_ = nullptr; ::close(fd_); fd_ = -1; throw std::runtime_error("minicpm5: mmap failed"); }

        size_t pos = 0;
        auto read_u32 = [&]() -> uint32_t { uint32_t v; std::memcpy(&v, map_ + pos, 4); pos += 4; return v; };
        auto read_u64 = [&]() -> uint64_t { uint64_t v; std::memcpy(&v, map_ + pos, 8); pos += 8; return v; };
        auto read_f32 = [&]() -> float { float v; std::memcpy(&v, map_ + pos, 4); pos += 4; return v; };
        auto read_str = [&]() -> std::string {
            uint64_t len = read_u64();
            std::string s((const char*) (map_ + pos), (size_t) len);
            pos += (size_t) len;
            return s;
        };

        if (std::memcmp(map_, "GGUF", 4) != 0) throw std::runtime_error("minicpm5: bad GGUF magic");
        pos = 4;
        uint32_t ver = read_u32();
        (void) ver;
        uint64_t n_tensors = read_u64();
        uint64_t n_kv = read_u64();

        auto skip_val = [&](auto& self, uint32_t vt) -> void {
            switch (vt) {
                case 0: case 1: case 7: pos += 1; break;
                case 2: case 3: pos += 2; break;
                case 4: case 5: case 6: pos += 4; break;
                case 8: { uint64_t l = read_u64(); pos += (size_t) l; break; }
                case 9: {
                    uint32_t at = read_u32();
                    uint64_t al = read_u64();
                    for (uint64_t i = 0; i < al; ++i) self(self, at);
                    break;
                }
                case 10: case 11: case 12: pos += 8; break;
                default: throw std::runtime_error("minicpm5: bad kv type " + std::to_string(vt));
            }
        };

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t vt = read_u32();
            if (vt == 4) {
                u64_kv_[k] = read_u32();
            } else if (vt == 5) {
                int32_t v; std::memcpy(&v, map_ + pos, 4); pos += 4;
                u64_kv_[k] = (uint64_t) v;
            } else if (vt == 10) {
                u64_kv_[k] = read_u64();
            } else if (vt == 6) {
                f32_kv_[k] = read_f32();
            } else if (vt == 7) {
                u64_kv_[k] = map_[pos++];
            } else if (vt == 8) {
                str_kv_[k] = read_str();
            } else {
                skip_val(skip_val, vt);
            }
        }

        std::vector<TensorInfo> infos;
        infos.reserve((size_t) n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str();
            ti.n_dims = read_u32();
            for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) ti.dims[d] = read_u64();
            ti.type = read_u32();
            ti.offset = read_u64();
            uint64_t rows = 1;
            for (uint32_t d = 1; d < ti.n_dims; ++d) rows *= ti.dims[d];
            ti.nbytes = ggml_row_bytes(ti.type, ti.dims[0]) * (size_t) rows;
            infos.push_back(std::move(ti));
        }

        uint64_t alignment = u64_kv_.count("general.alignment") ? u64_kv_["general.alignment"] : 32;
        data_off_ = (pos + alignment - 1) & ~(alignment - 1);
        for (auto& ti : infos) {
            ti.data = map_ + data_off_ + ti.offset;
            tensors_[ti.name] = ti;
        }
    }

    void close() {
        if (map_) { munmap((void*) map_, file_size_); map_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        tensors_.clear();
    }

    void advise_dontneed() const {
        if (map_ && file_size_ > 0) madvise((void*) map_, file_size_, MADV_DONTNEED);
    }

    const TensorInfo& req(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("minicpm5: missing tensor " + name);
        return it->second;
    }
    const TensorInfo* opt(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    std::string str(const std::string& k, const std::string& def = "") const {
        auto it = str_kv_.find(k); return it == str_kv_.end() ? def : it->second;
    }
    uint64_t u64(const std::string& k, uint64_t def = 0) const {
        auto it = u64_kv_.find(k); return it == u64_kv_.end() ? def : it->second;
    }
    float f32(const std::string& k, float def = 0.0f) const {
        auto it = f32_kv_.find(k); return it == f32_kv_.end() ? def : it->second;
    }

private:
    int fd_ = -1;
    size_t file_size_ = 0;
    size_t data_off_ = 0;
    const uint8_t* map_ = nullptr;
    std::unordered_map<std::string, uint64_t> u64_kv_;
    std::unordered_map<std::string, float> f32_kv_;
    std::unordered_map<std::string, std::string> str_kv_;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

} // namespace strata::minicpm5
