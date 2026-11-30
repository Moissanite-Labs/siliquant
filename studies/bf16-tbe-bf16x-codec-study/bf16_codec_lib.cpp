// SPDX-License-Identifier: Apache-2.0
// C ABI wrapper for bf16x and GeoRefine TBE codecs.
#include "bf16_codecs.hpp"

#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {

struct Bf16xStats {
    uint64_t raw_bytes;
    uint64_t packed_bytes;
    uint32_t num_tiles;
    uint32_t raw_tile_count;
    uint64_t bit_mismatches;
    int32_t ok;
};

struct TbeStats {
    uint64_t raw_bytes;
    uint64_t packed_bytes;
    uint64_t bit_mismatches;
    int32_t ok;
};

int bf16x_eval(const uint16_t* src, uint32_t rows, uint32_t cols, Bf16xStats* out) {
    if (!src || !out || rows == 0u || cols == 0u) return -1;
    bf16_codec::Bf16xPacked packed;
    if (!bf16_codec::bf16x_pack(src, rows, cols, packed)) {
        out->ok = 0;
        return -1;
    }
    std::vector<uint16_t> recon;
    if (!bf16_codec::bf16x_unpack(packed, recon)) {
        out->ok = 0;
        return -1;
    }
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    uint64_t mm = 0;
    for (size_t i = 0; i < n; ++i) {
        if (recon[i] != src[i]) ++mm;
    }
    out->raw_bytes = static_cast<uint64_t>(n) * 2ULL;
    out->packed_bytes = static_cast<uint64_t>(packed.total_bytes());
    out->num_tiles = packed.num_tiles;
    out->raw_tile_count = packed.raw_tile_count;
    out->bit_mismatches = mm;
    out->ok = (mm == 0) ? 1 : 0;
    return 0;
}

int tbe_eval(const uint16_t* src, uint64_t n, TbeStats* out) {
    if (!src || !out || n == 0ULL) return -1;
    std::vector<uint8_t> packed;
    if (!bf16_codec::tbe_pack(src, static_cast<size_t>(n), packed)) {
        out->ok = 0;
        return -1;
    }
    std::vector<uint16_t> recon;
    if (!bf16_codec::tbe_unpack(packed.data(), packed.size(), recon)) {
        out->ok = 0;
        return -1;
    }
    if (recon.size() != static_cast<size_t>(n)) {
        out->ok = 0;
        return -1;
    }
    uint64_t mm = 0;
    for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
        if (recon[i] != src[i]) ++mm;
    }
    out->raw_bytes = n * 2ULL;
    out->packed_bytes = static_cast<uint64_t>(packed.size());
    out->bit_mismatches = mm;
    out->ok = (mm == 0) ? 1 : 0;
    return 0;
}

}  // extern "C"
