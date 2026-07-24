#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "index.hpp"
#include "mini_test.h"

namespace {

std::string tmp_path(const char* name) {
  return std::string("mge_test_") + name + ".bin";
}

std::vector<float> random_vectors(size_t n, size_t dim, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.f, 1.f);
  std::vector<float> v(n * dim);
  for (auto& x : v) x = dist(rng);
  return v;
}

}  // namespace

int main() {
  const size_t n = 128, dim = 96;
  auto data = random_vectors(n, dim, 11);
  std::vector<uint64_t> ids(n);
  for (size_t i = 0; i < n; ++i) ids[i] = i * 7 + 1;

  for (auto dtype : {mge::DType::F32, mge::DType::Int8}) {
    auto built = mge::Index::build(dim, ids, data.data(), dtype);
    auto path = tmp_path(dtype == mge::DType::F32 ? "f32" : "i8");
    built.save(path);

    auto loaded = mge::Index::load(path);
    CHECK(loaded.dim() == dim);
    CHECK(loaded.size() == n);
    CHECK(loaded.dtype() == dtype);

    // identical results before and after the round trip
    auto q = random_vectors(1, dim, 77);
    auto a = built.search(q.data(), 10);
    auto b = loaded.search(q.data(), 10);
    CHECK(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
      CHECK(a[i].id == b[i].id);
      CHECK_NEAR(a[i].score, b[i].score, 1e-7);
    }
    std::remove(path.c_str());
  }

  // corrupt magic rejected
  {
    auto path = tmp_path("badmagic");
    std::ofstream out(path, std::ios::binary);
    out.write("NOPE", 4);
    std::vector<char> zeros(64, 0);
    out.write(zeros.data(), zeros.size());
    out.close();
    CHECK_THROWS(mge::Index::load(path));
    std::remove(path.c_str());
  }

  // truncated file rejected
  {
    auto built = mge::Index::build(dim, ids, data.data(), mge::DType::F32);
    auto path = tmp_path("trunc");
    built.save(path);
    std::ifstream in(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    in.close();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), std::streamsize(bytes.size() / 2));
    out.close();
    CHECK_THROWS(mge::Index::load(path));
    std::remove(path.c_str());
  }

  // trailing garbage rejected
  {
    auto built = mge::Index::build(dim, ids, data.data(), mge::DType::F32);
    auto path = tmp_path("trail");
    built.save(path);
    std::ofstream out(path, std::ios::binary | std::ios::app);
    out.write("xx", 2);
    out.close();
    CHECK_THROWS(mge::Index::load(path));
    std::remove(path.c_str());
  }

  // missing file rejected
  CHECK_THROWS(mge::Index::load("does_not_exist.bin"));

  return test_summary("test_store");
}
