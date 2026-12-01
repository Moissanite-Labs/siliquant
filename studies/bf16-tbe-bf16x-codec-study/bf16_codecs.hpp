// SPDX-License-Identifier: Apache-2.0
// Bit-exact C++17 implementations of:
//   1. TensorFold 12-bit bf16x (8x32 exponent-offset tiles + raw escape)
//   2. GeoRefine TBE (byte-plane exponent/sign-mantissa canonical Huffman + raw/const)
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace bf16_codec {

// ----------------------------------------------------------------------------
// IEEE CRC-32 (0xEDB88320) for bit-exact stream integrity verification
// ----------------------------------------------------------------------------
inline uint32_t crc32_bytes(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-(static_cast<int32_t>(crc & 1u)));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

// ----------------------------------------------------------------------------
// Operator 1: TensorFold 12-bit bf16x (8x32 exponent-offset tiles)
// ----------------------------------------------------------------------------
// Format:
//   - Rows padded to multiple of 8, Cols padded to multiple of 32.
//   - Each 8x32 tile (256 BF16 elements = 512 raw bytes):
//       * tile_meta[t] = (is_raw << 8) | base_exp   (uint16_t)
//       * tile_offsets[t] = byte offset into payload (uint32_t)
//     - If max_exp - min_exp <= 15 (compressed, 384 B):
//         bytes [0..255]:   sign_mant[i] = ((u_i >> 15) << 7) | (u_i & 0x7F)
//         bytes [256..383]: packed 4-bit exp offsets (even i in low nibble, odd i in high)
//     - Else (raw escape, 512 B):
//         bytes [0..511]:   raw little-endian uint16_t u[0..255]
// ----------------------------------------------------------------------------

struct Bf16xPacked {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t padded_rows = 0;
    uint32_t padded_cols = 0;
    uint32_t num_tiles = 0;
    uint32_t raw_tile_count = 0;
    uint32_t payload_crc32 = 0;
    std::vector<uint16_t> tile_meta;
    std::vector<uint32_t> tile_offsets;
    std::vector<uint8_t> payload;

    size_t total_bytes() const noexcept {
        return sizeof(uint32_t) * 7u +
               tile_meta.size() * sizeof(uint16_t) +
               tile_offsets.size() * sizeof(uint32_t) +
               payload.size();
    }
};

inline bool bf16x_pack(const uint16_t* src, uint32_t rows, uint32_t cols, Bf16xPacked& out) {
    if (rows == 0u || cols == 0u || src == nullptr) return false;
    const uint64_t total_elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    if (total_elems > (1ULL << 30)) return false;

    const uint32_t p_rows = ((rows + 7u) / 8u) * 8u;
    const uint32_t p_cols = ((cols + 31u) / 32u) * 32u;
    const uint32_t tiles_r = p_rows / 8u;
    const uint32_t tiles_c = p_cols / 32u;
    const uint64_t n_tiles64 = static_cast<uint64_t>(tiles_r) * static_cast<uint64_t>(tiles_c);
    if (n_tiles64 > (1ULL << 24)) return false;
    const uint32_t n_tiles = static_cast<uint32_t>(n_tiles64);

    out.rows = rows;
    out.cols = cols;
    out.padded_rows = p_rows;
    out.padded_cols = p_cols;
    out.num_tiles = n_tiles;
    out.raw_tile_count = 0u;
    out.tile_meta.assign(n_tiles, 0u);
    out.tile_offsets.assign(n_tiles, 0u);
    out.payload.clear();
    out.payload.reserve(static_cast<size_t>(n_tiles) * 384u);

    uint16_t tile_buf[256];
    for (uint32_t tr = 0; tr < tiles_r; ++tr) {
        for (uint32_t tc = 0; tc < tiles_c; ++tc) {
            const uint32_t t = tr * tiles_c + tc;
            uint16_t min_e = 255u;
            uint16_t max_e = 0u;
            for (uint32_t lr = 0; lr < 8u; ++lr) {
                const uint32_t r = tr * 8u + lr;
                for (uint32_t lc = 0; lc < 32u; ++lc) {
                    const uint32_t c = tc * 32u + lc;
                    if (r < rows && c < cols) {
                        const uint16_t u = src[static_cast<size_t>(r) * cols + c];
                        tile_buf[lr * 32u + lc] = u;
                        const uint16_t e = (u >> 7) & 0xFFu;
                        if (e < min_e) min_e = e;
                        if (e > max_e) max_e = e;
                    }
                }
            }
            const uint16_t pad_val = static_cast<uint16_t>(min_e << 7);
            for (uint32_t lr = 0; lr < 8u; ++lr) {
                const uint32_t r = tr * 8u + lr;
                for (uint32_t lc = 0; lc < 32u; ++lc) {
                    const uint32_t c = tc * 32u + lc;
                    if (r >= rows || c >= cols) {
                        tile_buf[lr * 32u + lc] = pad_val;
                    }
                }
            }
            if (out.payload.size() > std::numeric_limits<uint32_t>::max() - 512u) {
                return false;
            }
            out.tile_offsets[t] = static_cast<uint32_t>(out.payload.size());
            if (static_cast<uint32_t>(max_e - min_e) <= 15u) {
                out.tile_meta[t] = static_cast<uint16_t>(min_e & 0xFFu);
                const size_t base = out.payload.size();
                out.payload.resize(base + 384u);
                uint8_t* sm_dst = out.payload.data() + base;
                uint8_t* ex_dst = sm_dst + 256u;
                for (uint32_t i = 0; i < 256u; ++i) {
                    const uint16_t u = tile_buf[i];
                    sm_dst[i] = static_cast<uint8_t>(((u >> 15) << 7) | (u & 0x7Fu));
                }
                for (uint32_t j = 0; j < 128u; ++j) {
                    const uint16_t e0 = ((tile_buf[2u * j] >> 7) & 0xFFu) - min_e;
                    const uint16_t e1 = ((tile_buf[2u * j + 1u] >> 7) & 0xFFu) - min_e;
                    ex_dst[j] = static_cast<uint8_t>((e0 & 0xFu) | ((e1 & 0xFu) << 4));
                }
            } else {
                out.tile_meta[t] = static_cast<uint16_t>(0x100u);
                ++out.raw_tile_count;
                const size_t base = out.payload.size();
                out.payload.resize(base + 512u);
                std::memcpy(out.payload.data() + base, tile_buf, 512u);
            }
        }
    }
    out.payload_crc32 = crc32_bytes(out.payload.data(), out.payload.size());
    return true;
}

inline bool bf16x_unpack(const Bf16xPacked& in, std::vector<uint16_t>& dst) {
    if (in.rows == 0u || in.cols == 0u) return false;
    if (in.padded_rows != ((in.rows + 7u) / 8u) * 8u) return false;
    if (in.padded_cols != ((in.cols + 31u) / 32u) * 32u) return false;
    const uint32_t tiles_r = in.padded_rows / 8u;
    const uint32_t tiles_c = in.padded_cols / 32u;
    const uint64_t expected_tiles = static_cast<uint64_t>(tiles_r) * static_cast<uint64_t>(tiles_c);
    if (expected_tiles != in.num_tiles) return false;
    if (in.tile_meta.size() != in.num_tiles || in.tile_offsets.size() != in.num_tiles) return false;
    if (crc32_bytes(in.payload.data(), in.payload.size()) != in.payload_crc32) return false;

    uint64_t expected_off = 0ULL;
    for (uint32_t t = 0; t < in.num_tiles; ++t) {
        const uint16_t flag = in.tile_meta[t] >> 8;
        if (flag > 1u) return false;
        if (static_cast<uint64_t>(in.tile_offsets[t]) != expected_off) return false;
        expected_off += (flag == 1u) ? 512ULL : 384ULL;
    }
    if (expected_off != in.payload.size()) return false;

    dst.assign(static_cast<size_t>(in.rows) * in.cols, 0u);
    uint16_t tile_buf[256];

    for (uint32_t tr = 0; tr < tiles_r; ++tr) {
        for (uint32_t tc = 0; tc < tiles_c; ++tc) {
            const uint32_t t = tr * tiles_c + tc;
            const uint16_t meta = in.tile_meta[t];
            const uint16_t flag = meta >> 8;
            if (flag > 1u) return false;
            const uint32_t off = in.tile_offsets[t];
            if (flag == 1u) {
                if (static_cast<uint64_t>(off) + 512ULL > in.payload.size()) return false;
                std::memcpy(tile_buf, in.payload.data() + off, 512u);
            } else {
                if (static_cast<uint64_t>(off) + 384ULL > in.payload.size()) return false;
                const uint32_t base_exp = static_cast<uint32_t>(meta & 0xFFu);
                const uint8_t* sm_src = in.payload.data() + off;
                const uint8_t* ex_src = sm_src + 256u;
                for (uint32_t j = 0; j < 128u; ++j) {
                    const uint8_t nib = ex_src[j];
                    const uint32_t e0 = base_exp + static_cast<uint32_t>(nib & 0xFu);
                    const uint32_t e1 = base_exp + static_cast<uint32_t>(nib >> 4);
                    if (e0 > 255u || e1 > 255u) return false;
                    const uint8_t sm0 = sm_src[2u * j];
                    const uint8_t sm1 = sm_src[2u * j + 1u];
                    tile_buf[2u * j] = static_cast<uint16_t>(
                        ((sm0 & 0x80u) << 8) | (e0 << 7) | (sm0 & 0x7Fu));
                    tile_buf[2u * j + 1u] = static_cast<uint16_t>(
                        ((sm1 & 0x80u) << 8) | (e1 << 7) | (sm1 & 0x7Fu));
                }
            }
            for (uint32_t lr = 0; lr < 8u; ++lr) {
                const uint32_t r = tr * 8u + lr;
                if (r >= in.rows) continue;
                for (uint32_t lc = 0; lc < 32u; ++lc) {
                    const uint32_t c = tc * 32u + lc;
                    if (c >= in.cols) continue;
                    dst[static_cast<size_t>(r) * in.cols + c] = tile_buf[lr * 32u + lc];
                }
            }
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Operator 2: GeoRefine TBE (Bit-Exact Byte-Plane Canonical Huffman Codec)
// ----------------------------------------------------------------------------
// Stream format (little-endian):
//   [0..3]   magic = 0x31454254 ("TBE1")
//   [4..11]  uint64_t n_elems
//   [12..15] uint32_t raw_crc32
//   Plane 0 (exp), Plane 1 (sign+mantissa):
//     uint8_t mode: 0 = RAW (n bytes), 1 = CONST (1 byte), 2 = CANON_HUFF
//     For CANON_HUFF:
//       uint8_t present_mask[32] (bit s = 1 iff code_len[s] > 0)
//       uint8_t code_len[popcount(present_mask)] (each in 1..24)
//       uint32_t payload_bytes
//       uint8_t payload[payload_bytes] (LSB-first canonical bitstream)
// ----------------------------------------------------------------------------

namespace detail {

enum TbePlaneMode : uint8_t {
    TBE_RAW = 0,
    TBE_CONST = 1,
    TBE_HUFF = 2
};

struct HuffNode {
    uint64_t freq;
    int32_t sym;
    int32_t left;
    int32_t right;
};

inline bool build_huff_lengths(const uint64_t freq[256], uint8_t lengths[256]) {
    std::memset(lengths, 0, 256);
    std::vector<HuffNode> nodes;
    nodes.reserve(512);
    struct QItem {
        uint64_t freq;
        int32_t idx;
        bool operator>(const QItem& o) const noexcept {
            if (freq != o.freq) return freq > o.freq;
            return idx > o.idx;
        }
    };
    std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
    int active = 0;
    int only_sym = -1;
    for (int s = 0; s < 256; ++s) {
        if (freq[s] > 0) {
            int idx = static_cast<int>(nodes.size());
            nodes.push_back({freq[s], s, -1, -1});
            pq.push({freq[s], idx});
            ++active;
            only_sym = s;
        }
    }
    if (active == 0) return false;
    if (active == 1) {
        lengths[only_sym] = 1;
        return true;
    }
    while (pq.size() > 1) {
        QItem a = pq.top();
        pq.pop();
        QItem b = pq.top();
        pq.pop();
        int idx = static_cast<int>(nodes.size());
        nodes.push_back({a.freq + b.freq, -1, a.idx, b.idx});
        pq.push({a.freq + b.freq, idx});
    }
    int root = pq.top().idx;
    std::vector<std::pair<int32_t, uint8_t>> stk;
    stk.push_back({root, 0});
    while (!stk.empty()) {
        auto [idx, d] = stk.back();
        stk.pop_back();
        const HuffNode& nd = nodes[static_cast<size_t>(idx)];
        if (nd.sym >= 0) {
            if (d > 24) return false;  // Depth limit exceeded -> caller falls back to RAW
            lengths[nd.sym] = d;
        } else {
            stk.push_back({nd.left, static_cast<uint8_t>(d + 1)});
            stk.push_back({nd.right, static_cast<uint8_t>(d + 1)});
        }
    }
    return true;
}

inline uint32_t reverse_bits(uint32_t code, uint8_t len) noexcept {
    uint32_t r = 0;
    for (uint8_t i = 0; i < len; ++i) {
        r = (r << 1) | ((code >> i) & 1u);
    }
    return r;
}

inline void build_canonical_codes(const uint8_t lengths[256], uint32_t codes_lsb[256], uint8_t& max_len) {
    uint32_t bl_count[25] = {};
    max_len = 0;
    for (int s = 0; s < 256; ++s) {
        if (lengths[s] > 0) {
            ++bl_count[lengths[s]];
            if (lengths[s] > max_len) max_len = lengths[s];
        }
    }
    uint32_t next_code[25] = {};
    uint32_t code = 0;
    for (uint8_t bits = 1; bits <= max_len; ++bits) {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    std::memset(codes_lsb, 0, sizeof(uint32_t) * 256);
    for (int s = 0; s < 256; ++s) {
        uint8_t len = lengths[s];
        if (len > 0) {
            uint32_t msb_code = next_code[len]++;
            codes_lsb[s] = reverse_bits(msb_code, len);
        }
    }
}

inline void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

inline bool read_u32(const uint8_t* p, size_t size, size_t& pos, uint32_t& v) noexcept {
    if (pos + 4 > size) return false;
    v = static_cast<uint32_t>(p[pos]) |
        (static_cast<uint32_t>(p[pos + 1]) << 8) |
        (static_cast<uint32_t>(p[pos + 2]) << 16) |
        (static_cast<uint32_t>(p[pos + 3]) << 24);
    pos += 4;
    return true;
}

inline bool read_u64(const uint8_t* p, size_t size, size_t& pos, uint64_t& v) noexcept {
    if (pos + 8 > size) return false;
    v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[pos + i]) << (8 * i);
    }
    pos += 8;
    return true;
}

inline bool encode_plane(const std::vector<uint8_t>& plane, std::vector<uint8_t>& out) {
    const size_t n = plane.size();
    if (n == 0) {
        out.push_back(TBE_RAW);
        return true;
    }
    uint64_t freq[256] = {};
    for (size_t i = 0; i < n; ++i) ++freq[plane[i]];

    int distinct = 0;
    uint8_t single_sym = 0;
    for (int s = 0; s < 256; ++s) {
        if (freq[s] > 0) {
            ++distinct;
            single_sym = static_cast<uint8_t>(s);
        }
    }
    if (distinct == 1) {
        out.push_back(TBE_CONST);
        out.push_back(single_sym);
        return true;
    }

    uint8_t lengths[256];
    if (!build_huff_lengths(freq, lengths)) {
        out.push_back(TBE_RAW);
        out.insert(out.end(), plane.begin(), plane.end());
        return true;
    }

    uint64_t total_bits = 0;
    for (int s = 0; s < 256; ++s) {
        total_bits += freq[s] * static_cast<uint64_t>(lengths[s]);
    }
    const uint64_t huff_payload_bytes = (total_bits + 7ULL) / 8ULL;
    const uint64_t huff_total_bytes = 1ULL + 32ULL + static_cast<uint64_t>(distinct) + 4ULL + huff_payload_bytes;
    if (huff_total_bytes >= 1ULL + static_cast<uint64_t>(n) ||
        huff_payload_bytes > std::numeric_limits<uint32_t>::max()) {
        out.push_back(TBE_RAW);
        out.insert(out.end(), plane.begin(), plane.end());
        return true;
    }

    uint32_t codes_lsb[256];
    uint8_t max_len = 0;
    build_canonical_codes(lengths, codes_lsb, max_len);

    out.push_back(TBE_HUFF);
    uint8_t present[32] = {};
    for (int s = 0; s < 256; ++s) {
        if (lengths[s] > 0) present[s >> 3] |= static_cast<uint8_t>(1u << (s & 7));
    }
    out.insert(out.end(), present, present + 32);
    for (int s = 0; s < 256; ++s) {
        if (lengths[s] > 0) out.push_back(lengths[s]);
    }
    append_u32(out, static_cast<uint32_t>(huff_payload_bytes));

    const size_t payload_start = out.size();
    out.resize(payload_start + static_cast<size_t>(huff_payload_bytes), 0);
    uint8_t* dst = out.data() + payload_start;
    uint64_t bit_buf = 0;
    uint32_t bit_cnt = 0;
    size_t byte_pos = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t sym = plane[i];
        const uint32_t c = codes_lsb[sym];
        const uint8_t l = lengths[sym];
        bit_buf |= static_cast<uint64_t>(c) << bit_cnt;
        bit_cnt += l;
        while (bit_cnt >= 8u) {
            dst[byte_pos++] = static_cast<uint8_t>(bit_buf & 0xFFu);
            bit_buf >>= 8;
            bit_cnt -= 8u;
        }
    }
    if (bit_cnt > 0) {
        dst[byte_pos++] = static_cast<uint8_t>(bit_buf & 0xFFu);
    }
    return byte_pos == static_cast<size_t>(huff_payload_bytes);
}

inline bool decode_plane(const uint8_t* src, size_t size, size_t& pos, size_t n, std::vector<uint8_t>& out) {
    if (pos >= size) return false;
    const uint8_t mode = src[pos++];
    out.resize(n);
    if (n == 0) return mode == TBE_RAW;

    if (mode == TBE_RAW) {
        if (pos + n > size) return false;
        std::memcpy(out.data(), src + pos, n);
        pos += n;
        return true;
    }
    if (mode == TBE_CONST) {
        if (pos >= size) return false;
        const uint8_t val = src[pos++];
        std::fill(out.begin(), out.end(), val);
        return true;
    }
    if (mode != TBE_HUFF) return false;

    if (pos + 32 > size) return false;
    uint8_t present[32];
    std::memcpy(present, src + pos, 32);
    pos += 32;

    uint8_t lengths[256] = {};
    uint64_t kraft_sum = 0;
    for (int s = 0; s < 256; ++s) {
        if (present[s >> 3] & (1u << (s & 7))) {
            if (pos >= size) return false;
            const uint8_t l = src[pos++];
            if (l == 0 || l > 24) return false;
            lengths[s] = l;
            kraft_sum += (1ULL << (24u - l));
        }
    }
    if (kraft_sum != (1ULL << 24u)) return false;  // Must be complete canonical Huffman tree

    uint32_t payload_bytes = 0;
    if (!read_u32(src, size, pos, payload_bytes)) return false;
    if (pos + payload_bytes > size) return false;
    const uint8_t* pay = src + pos;
    pos += payload_bytes;

    // Build canonical decode tables (MSB-aligned first_code[len] + symbol list)
    uint32_t bl_count[25] = {};
    uint8_t max_len = 0;
    for (int s = 0; s < 256; ++s) {
        if (lengths[s] > 0) {
            ++bl_count[lengths[s]];
            if (lengths[s] > max_len) max_len = lengths[s];
        }
    }
    uint32_t first_code[25] = {};
    uint32_t first_idx[25] = {};
    uint32_t code = 0;
    uint32_t idx_acc = 0;
    for (uint8_t len = 1; len <= max_len; ++len) {
        code = (code + bl_count[len - 1]) << 1;
        first_code[len] = code;
        first_idx[len] = idx_acc;
        idx_acc += bl_count[len];
    }
    uint8_t syms[256] = {};
    uint32_t next_idx[25];
    std::memcpy(next_idx, first_idx, sizeof(first_idx));
    for (int s = 0; s < 256; ++s) {
        if (lengths[s] > 0) {
            syms[next_idx[lengths[s]]++] = static_cast<uint8_t>(s);
        }
    }

    // Decode n symbols LSB-first bit-by-bit (canonical MSB code built by shifting in LSB bits)
    size_t byte_pos = 0;
    uint8_t cur_byte = 0;
    uint8_t bits_left = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t cur_code = 0;
        uint8_t len = 0;
        bool found = false;
        while (len < max_len) {
            if (bits_left == 0) {
                if (byte_pos >= payload_bytes) return false;
                cur_byte = pay[byte_pos++];
                bits_left = 8;
            }
            cur_code = (cur_code << 1) | (cur_byte & 1u);
            cur_byte >>= 1;
            --bits_left;
            ++len;
            if (bl_count[len] > 0 && cur_code >= first_code[len] &&
                (cur_code - first_code[len]) < bl_count[len]) {
                out[i] = syms[first_idx[len] + (cur_code - first_code[len])];
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    if (byte_pos != payload_bytes) return false;
    if (cur_byte != 0u) return false;
    return true;
}

}  // namespace detail

constexpr uint32_t TBE_MAGIC = 0x31454254u;  // "TBE1"

inline bool tbe_pack(const uint16_t* src, size_t n, std::vector<uint8_t>& out) {
    if (n > (1ULL << 30)) return false;
    if (n > 0 && src == nullptr) return false;
    std::vector<uint8_t> exp_plane(n);
    std::vector<uint8_t> sm_plane(n);
    for (size_t i = 0; i < n; ++i) {
        const uint16_t u = src[i];
        exp_plane[i] = static_cast<uint8_t>((u >> 7) & 0xFFu);
        sm_plane[i] = static_cast<uint8_t>(((u >> 15) << 7) | (u & 0x7Fu));
    }
    const uint32_t crc = crc32_bytes(reinterpret_cast<const uint8_t*>(src), n * 2u);
    out.clear();
    out.reserve(16u + n + n / 2u);
    detail::append_u32(out, TBE_MAGIC);
    detail::append_u64(out, static_cast<uint64_t>(n));
    detail::append_u32(out, crc);
    if (!detail::encode_plane(exp_plane, out)) return false;
    if (!detail::encode_plane(sm_plane, out)) return false;
    return true;
}

inline bool tbe_unpack(const uint8_t* src, size_t size, std::vector<uint16_t>& dst) {
    if (src == nullptr || size < 16u) return false;
    size_t pos = 0;
    uint32_t magic = 0;
    uint64_t n64 = 0;
    uint32_t expected_crc = 0;
    if (!detail::read_u32(src, size, pos, magic) || magic != TBE_MAGIC) return false;
    if (!detail::read_u64(src, size, pos, n64)) return false;
    if (!detail::read_u32(src, size, pos, expected_crc)) return false;
    if (n64 > (1ULL << 30)) return false;
    const size_t n = static_cast<size_t>(n64);

    std::vector<uint8_t> exp_plane;
    std::vector<uint8_t> sm_plane;
    if (!detail::decode_plane(src, size, pos, n, exp_plane)) return false;
    if (!detail::decode_plane(src, size, pos, n, sm_plane)) return false;
    if (pos != size) return false;

    dst.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const uint16_t e = exp_plane[i];
        const uint16_t sm = sm_plane[i];
        dst[i] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }
    const uint32_t actual_crc = crc32_bytes(reinterpret_cast<const uint8_t*>(dst.data()), n * 2u);
    return actual_crc == expected_crc;
}

}  // namespace bf16_codec
