// Search latency benchmark over random unit vectors.
// Usage: bench_search [count] [dim] [k] [queries]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "index.hpp"

namespace {

std::vector<float> random_vectors(size_t n, size_t dim, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.f, 1.f);
  std::vector<float> v(n * dim);
  for (auto& x : v) x = dist(rng);
  return v;
}

void bench(const char* label, const mge::Index& idx,
           const std::vector<float>& queries, size_t dim, size_t k) {
  using clock = std::chrono::steady_clock;
  const size_t nq = queries.size() / dim;

  // warmup
  for (size_t i = 0; i < std::min<size_t>(nq, 10); ++i)
    idx.search(queries.data() + i * dim, k);

  std::vector<double> us(nq);
  volatile float sink = 0.f;
  for (size_t i = 0; i < nq; ++i) {
    auto t0 = clock::now();
    auto res = idx.search(queries.data() + i * dim, k);
    auto t1 = clock::now();
    sink = sink + res[0].score;
    us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
  }
  (void)sink;
  std::sort(us.begin(), us.end());
  double mean = 0;
  for (double t : us) mean += t;
  mean /= double(nq);
  std::printf("%-6s mean %8.1f us   p50 %8.1f us   p99 %8.1f us\n", label,
              mean, us[nq / 2], us[size_t(double(nq - 1) * 0.99)]);
}

}  // namespace

int main(int argc, char** argv) {
  const size_t n = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 10000;
  const size_t dim = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 512;
  const size_t k = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 5;
  const size_t nq = argc > 4 ? std::strtoul(argv[4], nullptr, 10) : 200;

  std::printf("count=%zu dim=%zu k=%zu queries=%zu\n", n, dim, k, nq);

  auto data = random_vectors(n, dim, 1);
  std::vector<uint64_t> ids(n);
  for (size_t i = 0; i < n; ++i) ids[i] = i;
  auto queries = random_vectors(nq, dim, 2);

  auto f32 = mge::Index::build(uint32_t(dim), ids, data.data(),
                               mge::DType::F32);
  auto i8 = mge::Index::build(uint32_t(dim), ids, data.data(),
                              mge::DType::Int8);

  bench("f32", f32, queries, dim, k);
  bench("int8", i8, queries, dim, k);
  return 0;
}
