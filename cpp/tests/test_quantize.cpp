#include "quantize.hpp"

#include <random>
#include <vector>

#include "mini_test.h"
#include "simd.hpp"

int main() {
  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.f, 1.f);

  // round-trip error stays within half a quantization step
  {
    const size_t n = 512;
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    std::vector<int8_t> q(n);
    float scale = mge::quantize_i8(v.data(), n, q.data());
    CHECK(scale > 0.f);
    for (size_t i = 0; i < n; ++i)
      CHECK_NEAR(float(q[i]) * scale, v[i], scale * 0.5f + 1e-6f);
  }

  // max magnitude maps to +/-127
  {
    float v[4] = {0.5f, -2.0f, 1.0f, 0.f};
    int8_t q[4];
    float scale = mge::quantize_i8(v, 4, q);
    CHECK(q[1] == -127);
    CHECK_NEAR(scale, 2.0f / 127.f, 1e-7);
  }

  // zero vector: scale 0, all-zero codes
  {
    float v[8] = {0};
    int8_t q[8];
    float scale = mge::quantize_i8(v, 8, q);
    CHECK(scale == 0.f);
    for (int i = 0; i < 8; ++i) CHECK(q[i] == 0);
  }

  // quantized dot approximates float dot for unit vectors
  {
    const size_t n = 512;
    std::vector<float> a(n), b(n);
    for (auto& x : a) x = dist(rng);
    for (auto& x : b) x = dist(rng);
    auto norm = [n](std::vector<float>& v) {
      double ss = 0;
      for (float x : v) ss += double(x) * x;
      float inv = float(1.0 / std::sqrt(ss));
      for (auto& x : v) x *= inv;
    };
    norm(a);
    norm(b);
    std::vector<int8_t> qa(n), qb(n);
    float sa = mge::quantize_i8(a.data(), n, qa.data());
    float sb = mge::quantize_i8(b.data(), n, qb.data());
    float approx = float(mge::dot_i8(qa.data(), qb.data(), n)) * sa * sb;
    float exact = mge::dot_f32(a.data(), b.data(), n);
    CHECK_NEAR(approx, exact, 0.01);
  }

  return test_summary("test_quantize");
}
