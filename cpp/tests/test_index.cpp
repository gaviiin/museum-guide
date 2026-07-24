#include "index.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "mini_test.h"

namespace {

std::vector<float> random_vectors(size_t n, size_t dim, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.f, 1.f);
  std::vector<float> v(n * dim);
  for (auto& x : v) x = dist(rng);
  return v;
}

// brute-force reference ranking in double precision
std::vector<uint64_t> reference_topk(const std::vector<float>& data,
                                     const std::vector<uint64_t>& ids,
                                     const std::vector<float>& query,
                                     size_t dim, size_t k) {
  auto norm_dot = [dim](const float* a, const float* b) {
    double dp = 0, na = 0, nb = 0;
    for (size_t i = 0; i < dim; ++i) {
      dp += double(a[i]) * b[i];
      na += double(a[i]) * a[i];
      nb += double(b[i]) * b[i];
    }
    return dp / (std::sqrt(na) * std::sqrt(nb));
  };
  std::vector<std::pair<double, uint64_t>> scored;
  for (size_t r = 0; r < ids.size(); ++r)
    scored.emplace_back(norm_dot(query.data(), data.data() + r * dim), ids[r]);
  std::sort(scored.begin(), scored.end(),
            [](auto& a, auto& b) { return a.first > b.first; });
  std::vector<uint64_t> out;
  for (size_t i = 0; i < k; ++i) out.push_back(scored[i].second);
  return out;
}

}  // namespace

int main() {
  const size_t n = 400, dim = 64;
  auto data = random_vectors(n, dim, 42);
  std::vector<uint64_t> ids(n);
  for (size_t i = 0; i < n; ++i) ids[i] = 1000 + i * 3;

  auto f32 = mge::Index::build(dim, ids, data.data(), mge::DType::F32);
  auto i8 = mge::Index::build(dim, ids, data.data(), mge::DType::Int8);

  // every stored vector retrieves itself at rank 1 with score ~1
  for (size_t r = 0; r < n; r += 37) {
    std::vector<float> q(data.begin() + r * dim, data.begin() + (r + 1) * dim);
    auto res = f32.search(q.data(), 3);
    CHECK(res.size() == 3);
    CHECK(res[0].id == ids[r]);
    CHECK_NEAR(res[0].score, 1.0, 1e-5);
    CHECK(res[0].score >= res[1].score && res[1].score >= res[2].score);
  }

  // full ranking matches a double-precision brute-force reference
  {
    auto q = random_vectors(1, dim, 99);
    auto expect = reference_topk(data, ids, q, dim, 10);
    auto res = f32.search(q.data(), 10);
    CHECK(res.size() == 10);
    for (size_t i = 0; i < 10; ++i) CHECK(res[i].id == expect[i]);
  }

  // int8 index agrees with f32 on top-1 across many queries
  {
    size_t agree = 0;
    const size_t trials = 50;
    for (size_t t = 0; t < trials; ++t) {
      auto q = random_vectors(1, dim, 500 + uint32_t(t));
      auto a = f32.search(q.data(), 1);
      auto b = i8.search(q.data(), 1);
      if (a[0].id == b[0].id) ++agree;
      CHECK_NEAR(a[0].score, b[0].score, 0.02);
    }
    CHECK(agree >= trials - 2);
  }

  // k larger than the index size is clamped
  {
    auto q = random_vectors(1, dim, 7);
    auto res = f32.search(q.data(), n + 100);
    CHECK(res.size() == n);
  }

  // k == 0 returns nothing
  {
    auto q = random_vectors(1, dim, 8);
    CHECK(f32.search(q.data(), 0).empty());
  }

  // empty index
  {
    auto empty = mge::Index::build(dim, {}, nullptr, mge::DType::F32);
    auto q = random_vectors(1, dim, 9);
    CHECK(empty.search(q.data(), 5).empty());
  }

  return test_summary("test_index");
}
