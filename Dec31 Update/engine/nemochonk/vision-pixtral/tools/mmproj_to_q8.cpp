// Exact GGUF mmproj BF16/F32 -> Q8_0 quantizer using ggml itself.
// Preserves all GGUF metadata verbatim; keeps 1D norms/biases, conv2d patch_embd,
// and token_embd tensors in their original type; quantizes all 2D linear weights
// whose ne[0] % 32 == 0 to GGML_TYPE_Q8_0 (optionally skipping mm.patch_merger if desired).
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void copy_kv(struct gguf_context * dst, const struct gguf_context * src, int64_t i) {
    const char * key = gguf_get_key(src, i);
    const enum gguf_type t = gguf_get_kv_type(src, i);
    switch (t) {
        case GGUF_TYPE_UINT8:   gguf_set_val_u8(dst, key, gguf_get_val_u8(src, i)); break;
        case GGUF_TYPE_INT8:    gguf_set_val_i8(dst, key, gguf_get_val_i8(src, i)); break;
        case GGUF_TYPE_UINT16:  gguf_set_val_u16(dst, key, gguf_get_val_u16(src, i)); break;
        case GGUF_TYPE_INT16:   gguf_set_val_i16(dst, key, gguf_get_val_i16(src, i)); break;
        case GGUF_TYPE_UINT32:  gguf_set_val_u32(dst, key, gguf_get_val_u32(src, i)); break;
        case GGUF_TYPE_INT32:   gguf_set_val_i32(dst, key, gguf_get_val_i32(src, i)); break;
        case GGUF_TYPE_FLOAT32: gguf_set_val_f32(dst, key, gguf_get_val_f32(src, i)); break;
        case GGUF_TYPE_BOOL:    gguf_set_val_bool(dst, key, gguf_get_val_bool(src, i)); break;
        case GGUF_TYPE_STRING:  gguf_set_val_str(dst, key, gguf_get_val_str(src, i)); break;
        case GGUF_TYPE_UINT64:  gguf_set_val_u64(dst, key, gguf_get_val_u64(src, i)); break;
        case GGUF_TYPE_INT64:   gguf_set_val_i64(dst, key, gguf_get_val_i64(src, i)); break;
        case GGUF_TYPE_FLOAT64: gguf_set_val_f64(dst, key, gguf_get_val_f64(src, i)); break;
        case GGUF_TYPE_ARRAY: {
            const enum gguf_type et = gguf_get_arr_type(src, i);
            const size_t n = gguf_get_arr_n(src, i);
            if (et == GGUF_TYPE_STRING) {
                std::vector<const char *> strs(n);
                for (size_t j = 0; j < n; ++j) strs[j] = gguf_get_arr_str(src, i, j);
                gguf_set_arr_str(dst, key, strs.data(), n);
            } else {
                gguf_set_arr_data(dst, key, et, gguf_get_arr_data(src, i), n);
            }
            break;
        }
        default:
            std::fprintf(stderr, "WARN: unsupported kv type %d for %s\n", (int)t, key);
            break;
    }
}

static bool should_quantize(const std::string & name, const struct ggml_tensor * t) {
    if (t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32) return false;
    if (ggml_n_dims(t) != 2) return false;
    if (t->ne[0] % 32 != 0) return false;
    if (name.find("patch_embd") != std::string::npos) return false;
    if (name.find("position_embd") != std::string::npos) return false;
    if (name.find("token_embd") != std::string::npos) return false;
    if (name.find("ln") != std::string::npos || name.find("norm") != std::string::npos) return false;
    if (name.find(".bias") != std::string::npos) return false;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <in-mmproj.gguf> <out-mmproj-q8.gguf>\n", argv[0]);
        return 2;
    }
    const char * in_path = argv[1];
    const char * out_path = argv[2];

    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/false, &meta_ctx };
    struct gguf_context * src = gguf_init_from_file(in_path, gp);
    if (!src) {
        std::fprintf(stderr, "ERROR: failed to open %s\n", in_path);
        return 1;
    }

    struct gguf_context * dst = gguf_init_empty();
    const int64_t n_kv = gguf_get_n_kv(src);
    for (int64_t i = 0; i < n_kv; ++i) copy_kv(dst, src, i);

    const int64_t n_tensors = gguf_get_n_tensors(src);
    struct ggml_init_params mp = {
        /*mem_size=*/ (size_t)n_tensors * ggml_tensor_overhead() + 1024 * 1024,
        /*mem_buffer=*/ nullptr,
        /*no_alloc=*/ true,
    };
    struct ggml_context * out_ctx = ggml_init(mp);
    std::vector<std::vector<uint8_t>> qbufs(n_tensors);

    size_t n_quant = 0, n_kept = 0;
    size_t bytes_in = 0, bytes_out = 0;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(src, i);
        struct ggml_tensor * t = ggml_get_tensor(meta_ctx, name);
        const size_t t_in_bytes = ggml_nbytes(t);
        bytes_in += t_in_bytes;

        const bool q = should_quantize(name, t);
        const enum ggml_type out_type = q ? GGML_TYPE_Q8_0 : t->type;
        struct ggml_tensor * ot = ggml_new_tensor(out_ctx, out_type, ggml_n_dims(t), t->ne);
        ggml_set_name(ot, name);

        if (q) {
            const int64_t n_rows = ggml_nrows(t);
            const int64_t row_elems = t->ne[0];
            const size_t n_el = (size_t)n_rows * (size_t)row_elems;
            std::vector<float> f32(n_el);
            if (t->type == GGML_TYPE_F32) {
                std::memcpy(f32.data(), t->data, n_el * sizeof(float));
            } else if (t->type == GGML_TYPE_BF16) {
                ggml_bf16_to_fp32_row((const ggml_bf16_t *)t->data, f32.data(), (int64_t)n_el);
            } else if (t->type == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row((const ggml_fp16_t *)t->data, f32.data(), (int64_t)n_el);
            }
            const size_t qsz = ggml_row_size(GGML_TYPE_Q8_0, row_elems) * (size_t)n_rows;
            qbufs[i].resize(qsz);
            const size_t written = ggml_quantize_chunk(GGML_TYPE_Q8_0, f32.data(), qbufs[i].data(), 0, n_rows, row_elems, nullptr);
            if (written != qsz) {
                std::fprintf(stderr, "ERROR: quantize size mismatch on %s: %zu != %zu\n", name, written, qsz);
                return 1;
            }
            ot->data = qbufs[i].data();
            bytes_out += qsz;
            ++n_quant;
        } else {
            ot->data = t->data;
            bytes_out += t_in_bytes;
            ++n_kept;
        }
        gguf_add_tensor(dst, ot);
    }

    // Set ftype metadata if present? Leave verbatim; clip loader reads per-tensor types.
    std::fprintf(stderr, "Quantized %zu tensors to Q8_0, kept %zu unchanged (%.2f GiB -> %.2f GiB)\n",
                 n_quant, n_kept, bytes_in / (1024.0*1024.0*1024.0), bytes_out / (1024.0*1024.0*1024.0));
    const bool ok = gguf_write_to_file(dst, out_path, false);
    if (!ok) {
        std::fprintf(stderr, "ERROR: gguf_write_to_file failed\n");
        return 1;
    }
    gguf_free(dst);
    ggml_free(out_ctx);
    gguf_free(src);
    ggml_free(meta_ctx);
    std::fprintf(stderr, "Wrote %s\n", out_path);
    return 0;
}
