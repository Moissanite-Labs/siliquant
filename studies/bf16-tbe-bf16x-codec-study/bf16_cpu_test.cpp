// SPDX-License-Identifier: Apache-2.0
// CPU + ASan + UBSan self-test for bf16x and GeoRefine TBE.
#include "bf16_codecs.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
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
int bf16x_eval(const uint16_t* src, uint32_t rows, uint32_t cols, Bf16xStats* out);
int tbe_eval(const uint16_t* src, uint64_t n, TbeStats* out);
}

namespace {

bool check_roundtrip_both(const std::vector<uint16_t>& src, uint32_t rows, uint32_t cols, const char* label) {
    bf16_codec::Bf16xPacked b_packed;
    if (!bf16_codec::bf16x_pack(src.data(), rows, cols, b_packed)) {
        std::fprintf(stderr, "FAIL bf16x_pack %s\n", label);
        return false;
    }
    std::vector<uint16_t> b_recon;
    if (!bf16_codec::bf16x_unpack(b_packed, b_recon) || b_recon != src) {
        std::fprintf(stderr, "FAIL bf16x_unpack %s\n", label);
        return false;
    }
    std::vector<uint8_t> t_packed;
    if (!bf16_codec::tbe_pack(src.data(), src.size(), t_packed)) {
        std::fprintf(stderr, "FAIL tbe_pack %s\n", label);
        return false;
    }
    std::vector<uint16_t> t_recon;
    if (!bf16_codec::tbe_unpack(t_packed.data(), t_packed.size(), t_recon) || t_recon != src) {
        std::fprintf(stderr, "FAIL tbe_unpack %s\n", label);
        return false;
    }
    return true;
}

bool test_all_65536_patterns() {
    std::vector<uint16_t> all_u16(65536u);
    for (uint32_t i = 0; i < 65536u; ++i) all_u16[i] = static_cast<uint16_t>(i);
    // 256 x 256 grid covers every normal, subnormal, -0.0, +-Inf, and NaN bit pattern.
    return check_roundtrip_both(all_u16, 256u, 256u, "all_65536_bf16");
}

bool test_edge_shapes_and_distributions() {
    // 1. 1x1 -0.0
    if (!check_roundtrip_both({0x8000u}, 1u, 1u, "1x1_neg_zero")) return false;
    // 2. 17x53 mixed subnormals, NaNs, Infs
    std::vector<uint16_t> edge(17u * 53u);
    const uint16_t specials[] = {0x0000u, 0x8000u, 0x0001u, 0x807Fu, 0x3F80u, 0xBF80u, 0x7F80u, 0xFF80u, 0x7FC0u, 0xFFFFu};
    for (size_t i = 0; i < edge.size(); ++i) edge[i] = specials[i % 10u];
    if (!check_roundtrip_both(edge, 17u, 53u, "17x53_specials")) return false;

    // 3. Constant tensor (exercises TBE_CONST)
    std::vector<uint16_t> cnst(64u * 64u, 0x3F80u);
    if (!check_roundtrip_both(cnst, 64u, 64u, "64x64_const")) return false;

    // 4. Realistic concentrated-exponent weight matrix (exp in [120..128], span <= 8)
    std::mt19937 rng(23801u);
    std::vector<uint16_t> w(128u * 256u);
    for (size_t i = 0; i < w.size(); ++i) {
        uint16_t s = static_cast<uint16_t>(rng() & 1u);
        uint16_t e = static_cast<uint16_t>(120u + (rng() % 9u));
        uint16_t m = static_cast<uint16_t>(rng() & 0x7Fu);
        w[i] = static_cast<uint16_t>((s << 15) | (e << 7) | m);
    }
    if (!check_roundtrip_both(w, 128u, 256u, "128x256_realistic")) return false;
    return true;
}

bool test_adversarial_corruption_refusals() {
    std::vector<uint16_t> src(8u * 32u, 0x3F80u);
    src[10] = 0x3F00u;

    // bf16x exponent overflow: base_exp = 250, exp_off = 10 -> 260 > 255 -> must refuse
    bf16_codec::Bf16xPacked bp;
    if (!bf16_codec::bf16x_pack(src.data(), 8u, 32u, bp)) return false;
    bp.tile_meta[0] = 250u;
    bp.payload[256] = 0x0Au;
    std::vector<uint16_t> out;
    if (bf16_codec::bf16x_unpack(bp, out)) {
        std::fprintf(stderr, "FAIL bf16x did not refuse exp > 255\n");
        return false;
    }

    // bf16x truncated payload
    if (!bf16_codec::bf16x_pack(src.data(), 8u, 32u, bp)) return false;
    bp.payload.pop_back();
    if (bf16_codec::bf16x_unpack(bp, out)) {
        std::fprintf(stderr, "FAIL bf16x did not refuse truncated payload\n");
        return false;
    }

    // bf16x payload CRC bit flip -> must refuse
    if (!bf16_codec::bf16x_pack(src.data(), 8u, 32u, bp)) return false;
    bp.payload[0] ^= 0x01u;
    if (bf16_codec::bf16x_unpack(bp, out)) {
        std::fprintf(stderr, "FAIL bf16x did not refuse payload bit flip\n");
        return false;
    }

    // bf16x non-canonical tile_offsets -> must refuse
    if (!bf16_codec::bf16x_pack(src.data(), 8u, 32u, bp)) return false;
    bp.tile_offsets[0] = 16u;
    if (bf16_codec::bf16x_unpack(bp, out)) {
        std::fprintf(stderr, "FAIL bf16x did not refuse non-canonical tile_offsets\n");
        return false;
    }

    // bf16x non-minimal padding -> must refuse
    if (!bf16_codec::bf16x_pack(src.data(), 8u, 32u, bp)) return false;
    bp.padded_rows = 16u;
    if (bf16_codec::bf16x_unpack(bp, out)) {
        std::fprintf(stderr, "FAIL bf16x did not refuse non-minimal padding\n");
        return false;
    }

    // C ABI wrapper roundtrip (covers bf16_codec_lib.cpp under ASan+UBSan)
    Bf16xStats bx_st{};
    if (bf16x_eval(src.data(), 8u, 32u, &bx_st) != 0 || bx_st.ok != 1 || bx_st.bit_mismatches != 0) {
        std::fprintf(stderr, "FAIL C ABI bf16x_eval\n");
        return false;
    }
    TbeStats tb_st{};
    if (tbe_eval(src.data(), src.size(), &tb_st) != 0 || tb_st.ok != 1 || tb_st.bit_mismatches != 0) {
        std::fprintf(stderr, "FAIL C ABI tbe_eval\n");
        return false;
    }
    // C ABI null/zero refusals
    if (bf16x_eval(nullptr, 8u, 32u, &bx_st) == 0 || tbe_eval(src.data(), 0ULL, &tb_st) == 0) {
        std::fprintf(stderr, "FAIL C ABI null/zero refusal\n");
        return false;
    }

    // TBE corrupted byte -> CRC32 mismatch -> must refuse
    std::vector<uint16_t> w(64u * 64u);
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<uint16_t>(0x3F00u + (i % 128u));
    std::vector<uint8_t> tp;
    if (!bf16_codec::tbe_pack(w.data(), w.size(), tp)) return false;
    tp[tp.size() - 1u] ^= 0x01u;
    if (bf16_codec::tbe_unpack(tp.data(), tp.size(), out)) {
        std::fprintf(stderr, "FAIL tbe did not refuse bit flip\n");
        return false;
    }
    // TBE bad magic
    tp[0] ^= 0xFFu;
    if (bf16_codec::tbe_unpack(tp.data(), tp.size(), out)) {
        std::fprintf(stderr, "FAIL tbe did not refuse bad magic\n");
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    if (!test_all_65536_patterns()) return 1;
    if (!test_edge_shapes_and_distributions()) return 1;
    if (!test_adversarial_corruption_refusals()) return 1;
    std::printf("BF16_CPU_SELFTEST_PASS: 65536_patterns=OK edge_shapes=OK corruption_refusals=OK\n");
    return 0;
}
