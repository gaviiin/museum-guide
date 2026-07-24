#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mge {

enum class DType : uint32_t { F32 = 0, Int8 = 1 };

struct SearchResult {
  uint64_t id;
  float score;
};

// Flat exact-search index over L2-normalized embeddings, scored by cosine
// similarity. Galleries are museum-scale (10^3..10^5 vectors), so exact
// search stays well inside the latency budget; see benchmarks/.
//
// File format v1 (little-endian), also produced by python/museum_guide:
//   magic "MGE1" | u32 version | u32 dtype | u32 dim | u64 count |
//   u32 metric (0 = cosine) | 12 reserved bytes |
//   ids u64[count] | (int8 only: scales f32[count]) | data[count*dim]
class Index {
 public:
  static Index build(uint32_t dim, std::vector<uint64_t> ids,
                     const float* vectors, DType dtype);
  static Index load(const std::string& path);
  void save(const std::string& path) const;

  // query holds dim() floats; normalized internally.
  std::vector<SearchResult> search(const float* query, size_t k) const;

  uint32_t dim() const { return dim_; }
  size_t size() const { return ids_.size(); }
  DType dtype() const { return dtype_; }

 private:
  uint32_t dim_ = 0;
  DType dtype_ = DType::F32;
  std::vector<uint64_t> ids_;
  std::vector<float> f32_;     // count*dim, normalized (F32 only)
  std::vector<int8_t> i8_;     // count*dim (Int8 only)
  std::vector<float> scales_;  // per-vector (Int8 only)
};

}  // namespace mge
