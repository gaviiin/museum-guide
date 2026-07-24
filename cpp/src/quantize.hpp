// Per-vector symmetric int8 quantization.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace mge {

// Quantizes n floats into out, returning the scale such that
// v[i] ~= out[i] * scale. A zero vector gets scale 0.
inline float quantize_i8(const float* v, size_t n, int8_t* out) {
  float amax = 0.f;
  for (size_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(v[i]));
  if (amax == 0.f) {
    std::memset(out, 0, n);
    return 0.f;
  }
  const float scale = amax / 127.f;
  const float inv = 127.f / amax;
  for (size_t i = 0; i < n; ++i) {
    float q = std::nearbyint(v[i] * inv);
    out[i] = static_cast<int8_t>(std::clamp(q, -127.f, 127.f));
  }
  return scale;
}

}  // namespace mge
