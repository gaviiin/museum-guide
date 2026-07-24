// Small CLI over the index: format inspection and one-shot search.
// Used by the Python integration tests for cross-language checks.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "index.hpp"

namespace {

int usage() {
  std::fprintf(stderr,
               "usage:\n"
               "  mge_cli info <index.bin>\n"
               "  mge_cli search <index.bin> <query.f32> <k>\n");
  return 2;
}

int cmd_info(const char* path) {
  auto idx = mge::Index::load(path);
  std::printf("dim %u\ncount %zu\ndtype %s\n", idx.dim(), idx.size(),
              idx.dtype() == mge::DType::F32 ? "f32" : "int8");
  return 0;
}

int cmd_search(const char* path, const char* query_path, size_t k) {
  auto idx = mge::Index::load(path);
  std::ifstream in(query_path, std::ios::binary | std::ios::ate);
  if (!in) {
    std::fprintf(stderr, "cannot open query file: %s\n", query_path);
    return 1;
  }
  const auto bytes = size_t(in.tellg());
  if (bytes != idx.dim() * sizeof(float)) {
    std::fprintf(stderr, "query file holds %zu bytes, expected %zu\n", bytes,
                 idx.dim() * sizeof(float));
    return 1;
  }
  std::vector<float> q(idx.dim());
  in.seekg(0);
  in.read(reinterpret_cast<char*>(q.data()), std::streamsize(bytes));

  for (const auto& r : idx.search(q.data(), k))
    std::printf("%llu %.6f\n", static_cast<unsigned long long>(r.id), r.score);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc >= 3 && std::strcmp(argv[1], "info") == 0)
      return cmd_info(argv[2]);
    if (argc >= 5 && std::strcmp(argv[1], "search") == 0)
      return cmd_search(argv[2], argv[3], std::strtoul(argv[4], nullptr, 10));
    return usage();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
