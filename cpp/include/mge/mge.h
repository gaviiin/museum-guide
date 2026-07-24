/* mge — museum guide engine. C API for the on-device retrieval index. */
#ifndef MGE_H
#define MGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mge_index mge_index;

/* dtype values for mge_index_create */
#define MGE_DTYPE_F32 0
#define MGE_DTYPE_INT8 1

/* Build an index from `count` vectors of dimension `dim`. Vectors are
 * L2-normalized internally; with MGE_DTYPE_INT8 they are additionally
 * quantized per-vector. Returns NULL on failure and writes a message
 * into errbuf. */
mge_index* mge_index_create(uint32_t dim, uint64_t count, const uint64_t* ids,
                            const float* vectors, uint32_t dtype, char* errbuf,
                            size_t errlen);

/* Load an index previously written by mge_index_save (or the Python
 * pipeline). Returns NULL on failure. */
mge_index* mge_index_open(const char* path, char* errbuf, size_t errlen);

/* Returns 0 on success, -1 on failure. */
int mge_index_save(const mge_index* idx, const char* path, char* errbuf,
                   size_t errlen);

void mge_index_close(mge_index* idx);

uint32_t mge_index_dim(const mge_index* idx);
uint64_t mge_index_count(const mge_index* idx);
uint32_t mge_index_dtype(const mge_index* idx);

/* Cosine search for the top-k nearest vectors. `query` holds `dim` floats
 * (need not be normalized). Writes up to k entries into out_ids/out_scores,
 * best first. Returns the number of results, or -1 on error. */
int64_t mge_index_search(const mge_index* idx, const float* query, uint32_t k,
                         uint64_t* out_ids, float* out_scores);

#ifdef __cplusplus
}
#endif

#endif /* MGE_H */
