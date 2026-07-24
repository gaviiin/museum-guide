// Minimal assertion helpers; each test file is its own executable.
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>

inline int g_failures = 0;

#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                    \
    }                                                                  \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                              \
  do {                                                                     \
    double _a = (a), _b = (b);                                             \
    if (std::fabs(_a - _b) > (tol)) {                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s (%g) != %s (%g) within %g\n",   \
                   __FILE__, __LINE__, #a, _a, #b, _b, double(tol));       \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

#define CHECK_THROWS(expr)                                                \
  do {                                                                    \
    bool _threw = false;                                                  \
    try {                                                                 \
      (void)(expr);                                                       \
    } catch (const std::exception&) {                                     \
      _threw = true;                                                      \
    }                                                                     \
    if (!_threw) {                                                        \
      std::fprintf(stderr, "FAIL %s:%d: expected %s to throw\n", __FILE__, \
                   __LINE__, #expr);                                      \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

inline int test_summary(const char* name) {
  if (g_failures == 0) {
    std::printf("%s: OK\n", name);
    return 0;
  }
  std::fprintf(stderr, "%s: %d failure(s)\n", name, g_failures);
  return 1;
}
