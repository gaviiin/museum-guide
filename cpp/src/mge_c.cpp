#include <cstring>
#include <new>

#include "index.hpp"
#include "mge/mge.h"

struct mge_index {
  mge::Index impl;
};

namespace {

void set_err(char* errbuf, size_t errlen, const char* msg) {
  if (!errbuf || errlen == 0) return;
  std::strncpy(errbuf, msg, errlen - 1);
  errbuf[errlen - 1] = '\0';
}

}  // namespace

extern "C" {

mge_index* mge_index_create(uint32_t dim, uint64_t count, const uint64_t* ids,
                            const float* vectors, uint32_t dtype, char* errbuf,
                            size_t errlen) {
  try {
    if (dtype != MGE_DTYPE_F32 && dtype != MGE_DTYPE_INT8) {
      set_err(errbuf, errlen, "unknown dtype");
      return nullptr;
    }
    std::vector<uint64_t> id_vec(ids, ids + count);
    auto* h = new mge_index{mge::Index::build(dim, std::move(id_vec), vectors,
                                              mge::DType(dtype))};
    return h;
  } catch (const std::exception& e) {
    set_err(errbuf, errlen, e.what());
    return nullptr;
  }
}

mge_index* mge_index_open(const char* path, char* errbuf, size_t errlen) {
  try {
    return new mge_index{mge::Index::load(path)};
  } catch (const std::exception& e) {
    set_err(errbuf, errlen, e.what());
    return nullptr;
  }
}

int mge_index_save(const mge_index* idx, const char* path, char* errbuf,
                   size_t errlen) {
  try {
    idx->impl.save(path);
    return 0;
  } catch (const std::exception& e) {
    set_err(errbuf, errlen, e.what());
    return -1;
  }
}

void mge_index_close(mge_index* idx) { delete idx; }

uint32_t mge_index_dim(const mge_index* idx) { return idx->impl.dim(); }

uint64_t mge_index_count(const mge_index* idx) { return idx->impl.size(); }

uint32_t mge_index_dtype(const mge_index* idx) {
  return uint32_t(idx->impl.dtype());
}

int64_t mge_index_search(const mge_index* idx, const float* query, uint32_t k,
                         uint64_t* out_ids, float* out_scores) {
  try {
    auto results = idx->impl.search(query, k);
    for (size_t i = 0; i < results.size(); ++i) {
      out_ids[i] = results[i].id;
      out_scores[i] = results[i].score;
    }
    return int64_t(results.size());
  } catch (const std::exception&) {
    return -1;
  }
}

}  // extern "C"
