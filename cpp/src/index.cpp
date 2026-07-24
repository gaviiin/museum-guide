#include "index.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <queue>
#include <stdexcept>

#include "quantize.hpp"
#include "simd.hpp"

namespace mge {

namespace {

constexpr char kMagic[4] = {'M', 'G', 'E', '1'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kMetricCosine = 0;

#pragma pack(push, 1)
struct Header {
  char magic[4];
  uint32_t version;
  uint32_t dtype;
  uint32_t dim;
  uint64_t count;
  uint32_t metric;
  uint8_t reserved[12];
};
#pragma pack(pop)
static_assert(sizeof(Header) == 40, "header layout");

void normalize(float* v, size_t n) {
  double ss = 0.0;
  for (size_t i = 0; i < n; ++i) ss += double(v[i]) * v[i];
  if (ss == 0.0) return;
  const float inv = float(1.0 / std::sqrt(ss));
  for (size_t i = 0; i < n; ++i) v[i] *= inv;
}

template <typename T>
void read_exact(std::ifstream& in, T* dst, size_t count, const char* what) {
  in.read(reinterpret_cast<char*>(dst), std::streamsize(count * sizeof(T)));
  if (!in || size_t(in.gcount()) != count * sizeof(T))
    throw std::runtime_error(std::string("index file truncated reading ") + what);
}

}  // namespace

Index Index::build(uint32_t dim, std::vector<uint64_t> ids,
                   const float* vectors, DType dtype) {
  if (dim == 0) throw std::invalid_argument("dim must be positive");
  Index idx;
  idx.dim_ = dim;
  idx.dtype_ = dtype;
  const size_t n = ids.size();
  idx.ids_ = std::move(ids);

  std::vector<float> normed(vectors, vectors + n * dim);
  for (size_t r = 0; r < n; ++r) normalize(normed.data() + r * dim, dim);

  if (dtype == DType::F32) {
    idx.f32_ = std::move(normed);
  } else {
    idx.i8_.resize(n * dim);
    idx.scales_.resize(n);
    for (size_t r = 0; r < n; ++r)
      idx.scales_[r] =
          quantize_i8(normed.data() + r * dim, dim, idx.i8_.data() + r * dim);
  }
  return idx;
}

void Index::save(const std::string& path) const {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot open for write: " + path);

  Header h{};
  std::memcpy(h.magic, kMagic, 4);
  h.version = kVersion;
  h.dtype = uint32_t(dtype_);
  h.dim = dim_;
  h.count = ids_.size();
  h.metric = kMetricCosine;
  out.write(reinterpret_cast<const char*>(&h), sizeof(h));
  out.write(reinterpret_cast<const char*>(ids_.data()),
            std::streamsize(ids_.size() * sizeof(uint64_t)));
  if (dtype_ == DType::Int8) {
    out.write(reinterpret_cast<const char*>(scales_.data()),
              std::streamsize(scales_.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(i8_.data()),
              std::streamsize(i8_.size()));
  } else {
    out.write(reinterpret_cast<const char*>(f32_.data()),
              std::streamsize(f32_.size() * sizeof(float)));
  }
  if (!out) throw std::runtime_error("write failed: " + path);
}

Index Index::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open index: " + path);

  Header h{};
  read_exact(in, &h, 1, "header");
  if (std::memcmp(h.magic, kMagic, 4) != 0)
    throw std::runtime_error("bad magic, not an MGE index: " + path);
  if (h.version != kVersion)
    throw std::runtime_error("unsupported index version");
  if (h.metric != kMetricCosine)
    throw std::runtime_error("unsupported metric");
  if (h.dim == 0) throw std::runtime_error("corrupt header: dim == 0");
  if (h.dtype != uint32_t(DType::F32) && h.dtype != uint32_t(DType::Int8))
    throw std::runtime_error("corrupt header: unknown dtype");

  Index idx;
  idx.dim_ = h.dim;
  idx.dtype_ = DType(h.dtype);
  const size_t n = size_t(h.count);
  idx.ids_.resize(n);
  read_exact(in, idx.ids_.data(), n, "ids");
  if (idx.dtype_ == DType::Int8) {
    idx.scales_.resize(n);
    idx.i8_.resize(n * h.dim);
    read_exact(in, idx.scales_.data(), n, "scales");
    read_exact(in, idx.i8_.data(), n * h.dim, "vectors");
  } else {
    idx.f32_.resize(n * h.dim);
    read_exact(in, idx.f32_.data(), n * h.dim, "vectors");
  }
  if (in.peek() != std::ifstream::traits_type::eof())
    throw std::runtime_error("trailing bytes after index data");
  return idx;
}

std::vector<SearchResult> Index::search(const float* query, size_t k) const {
  const size_t n = ids_.size();
  k = std::min(k, n);
  if (k == 0) return {};

  std::vector<float> q(query, query + dim_);
  normalize(q.data(), dim_);

  // min-heap of the current top-k, keyed by score
  using Entry = std::pair<float, size_t>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;

  if (dtype_ == DType::F32) {
    for (size_t r = 0; r < n; ++r) {
      const float s = dot_f32(q.data(), f32_.data() + r * dim_, dim_);
      if (heap.size() < k) {
        heap.emplace(s, r);
      } else if (s > heap.top().first) {
        heap.pop();
        heap.emplace(s, r);
      }
    }
  } else {
    std::vector<int8_t> q8(dim_);
    const float qscale = quantize_i8(q.data(), dim_, q8.data());
    for (size_t r = 0; r < n; ++r) {
      const int32_t d = dot_i8(q8.data(), i8_.data() + r * dim_, dim_);
      const float s = float(d) * qscale * scales_[r];
      if (heap.size() < k) {
        heap.emplace(s, r);
      } else if (s > heap.top().first) {
        heap.pop();
        heap.emplace(s, r);
      }
    }
  }

  std::vector<SearchResult> out(heap.size());
  for (size_t i = heap.size(); i-- > 0;) {
    out[i] = {ids_[heap.top().second], heap.top().first};
    heap.pop();
  }
  return out;
}

}  // namespace mge
