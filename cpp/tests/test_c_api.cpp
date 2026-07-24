#include <cstdio>
#include <random>
#include <vector>

#include "mge/mge.h"
#include "mini_test.h"

int main() {
  const uint32_t dim = 32;
  const uint64_t n = 200;
  std::mt19937 rng(3);
  std::normal_distribution<float> dist(0.f, 1.f);
  std::vector<float> data(n * dim);
  for (auto& x : data) x = dist(rng);
  std::vector<uint64_t> ids(n);
  for (uint64_t i = 0; i < n; ++i) ids[i] = i + 500;

  char err[256] = {0};

  mge_index* idx = mge_index_create(dim, n, ids.data(), data.data(),
                                    MGE_DTYPE_INT8, err, sizeof(err));
  CHECK(idx != nullptr);
  CHECK(mge_index_dim(idx) == dim);
  CHECK(mge_index_count(idx) == n);
  CHECK(mge_index_dtype(idx) == MGE_DTYPE_INT8);

  // self-retrieval through the C surface
  uint64_t out_ids[5];
  float out_scores[5];
  int64_t got = mge_index_search(idx, data.data() + 42 * dim, 5, out_ids,
                                 out_scores);
  CHECK(got == 5);
  CHECK(out_ids[0] == ids[42]);
  CHECK(out_scores[0] > 0.98f);

  // save, reopen, same top result
  const char* path = "mge_test_capi.bin";
  CHECK(mge_index_save(idx, path, err, sizeof(err)) == 0);
  mge_index* re = mge_index_open(path, err, sizeof(err));
  CHECK(re != nullptr);
  uint64_t out_ids2[5];
  float out_scores2[5];
  got = mge_index_search(re, data.data() + 42 * dim, 5, out_ids2, out_scores2);
  CHECK(got == 5);
  CHECK(out_ids2[0] == ids[42]);

  mge_index_close(re);
  mge_index_close(idx);
  std::remove(path);

  // failure paths report an error message
  err[0] = '\0';
  CHECK(mge_index_open("no_such_index.bin", err, sizeof(err)) == nullptr);
  CHECK(err[0] != '\0');

  err[0] = '\0';
  CHECK(mge_index_create(dim, 1, ids.data(), data.data(), 99, err,
                         sizeof(err)) == nullptr);
  CHECK(err[0] != '\0');

  return test_summary("test_c_api");
}
