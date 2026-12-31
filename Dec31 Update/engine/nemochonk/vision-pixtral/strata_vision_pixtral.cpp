// Pixtral vision sidecar for strata-nemochonk.
//   Normal mode:      READY <n_embd> mtmd        | ENC <img> <out> -> OK <n_tok> <nx> <ny> (NCV1)
//   --pixels-only:    READY <n_embd> pixels-only | PIX <img> <out> -> OKP <n_px> <n_py> <n_tok> (NCP1)
//                     (0 B mmproj weights loaded! Exact mtmd wuffs + bicubic_opencv + normalize -> CHW FP32)
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "wuffs-image.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static void stderr_log_cb(enum ggml_log_level /*level*/, const char * text, void * /*user_data*/) {
    if (text) {
        std::fputs(text, stderr);
        std::fflush(stderr);
    }
}

struct PixtralPreprocMeta {
    int32_t proj_dim = 0;
    int32_t patch_size = 14;
    int32_t n_merge = 2;
    int32_t longest_edge = 1540;
    bool bicubic_opencv = true;
    float mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float stdv[3] = {0.26862955f, 0.26130259f, 0.27577710f};
};

static int32_t gguf_get_int(struct gguf_context * g, const char * key, int32_t def) {
    int64_t idx = gguf_find_key(g, key);
    if (idx < 0) return def;
    enum gguf_type t = gguf_get_kv_type(g, idx);
    if (t == GGUF_TYPE_UINT32) return (int32_t)gguf_get_val_u32(g, idx);
    if (t == GGUF_TYPE_INT32)  return (int32_t)gguf_get_val_i32(g, idx);
    return def;
}

static bool read_pixtral_meta(const char * fname, PixtralPreprocMeta & m) {
    struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/nullptr };
    struct gguf_context * g = gguf_init_from_file(fname, gp);
    if (!g) return false;
    m.proj_dim     = gguf_get_int(g, "clip.vision.projection_dim", 0);
    m.patch_size   = gguf_get_int(g, "clip.vision.patch_size", 14);
    m.n_merge      = gguf_get_int(g, "clip.vision.spatial_merge_size", 2);
    m.longest_edge = gguf_get_int(g, "clip.vision.preproc_image_size", 1540);
    int64_t ai = gguf_find_key(g, "clip.vision.image_resize_algo");
    if (ai >= 0 && gguf_get_kv_type(g, ai) == GGUF_TYPE_STRING) {
        std::string algo = gguf_get_val_str(g, ai);
        m.bicubic_opencv = (algo == "bicubic_opencv");
    }
    auto read_f3 = [&](const char * key, float dst[3]) {
        int64_t idx = gguf_find_key(g, key);
        if (idx >= 0 && gguf_get_kv_type(g, idx) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, idx) == GGUF_TYPE_FLOAT32) {
            if (gguf_get_arr_n(g, idx) >= 3) {
                const float * p = static_cast<const float *>(gguf_get_arr_data(g, idx));
                dst[0] = p[0]; dst[1] = p[1]; dst[2] = p[2];
            }
        }
    };
    read_f3("clip.vision.image_mean", m.mean);
    read_f3("clip.vision.image_std", m.stdv);
    gguf_free(g);
    return m.proj_dim > 0;
}

static bool write_ncv1(const std::string & path, int32_t n_tokens, int32_t nx, int32_t ny,
                       int32_t n_embd, const float * embd) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    int32_t hdr[5];
    std::memcpy(&hdr[0], "NCV1", 4);
    hdr[1] = n_tokens; hdr[2] = nx; hdr[3] = ny; hdr[4] = n_embd;
    bool ok = (std::fwrite(hdr, sizeof(int32_t), 5, f) == 5);
    size_t n_el = (size_t)n_tokens * (size_t)n_embd;
    if (ok && n_el > 0) ok = (std::fwrite(embd, sizeof(float), n_el, f) == n_el);
    if (std::fclose(f) != 0) ok = false;
    return ok;
}

static bool write_ncp1(const std::string & path, int32_t n_px, int32_t n_py,
                       int32_t patch_size, const float * chw) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    int32_t hdr[4];
    std::memcpy(&hdr[0], "NCP1", 4);
    hdr[1] = n_px; hdr[2] = n_py; hdr[3] = 3;
    bool ok = (std::fwrite(hdr, sizeof(int32_t), 4, f) == 4);
    size_t n_el = (size_t)3 * (size_t)(n_px * patch_size) * (size_t)(n_py * patch_size);
    if (ok && n_el > 0) ok = (std::fwrite(chw, sizeof(float), n_el, f) == n_el);
    if (std::fclose(f) != 0) ok = false;
    return ok;
}

// Exact mirror of mtmd_image_preprocessor_longest_edge::get_target_size + calc_size_preserved_ratio
// for Pixtral with bicubic_opencv (image_round_half_even = true).
static void pixtral_target_size(int orig_w, int orig_h, const PixtralPreprocMeta & m, int & out_w, int & out_h) {
    int w = orig_w, h = orig_h;
    const int align = m.patch_size * m.n_merge;
    const int64_t n_side = ((int64_t)m.longest_edge + align - 1) / align;
    const int max_pixels = (int)(n_side * n_side * align * align);
    if (m.longest_edge > 0) {
        const double ratio = (double)std::max(w, h) / (double)m.longest_edge;
        if (ratio > 1.0) {
            w = std::max(1, (int)std::nearbyint((double)w / ratio));
            h = std::max(1, (int)std::nearbyint((double)h / ratio));
        }
    }
    const int le = std::min(m.longest_edge, std::max(w, h));
    auto ceil_by = [&](float x) { return (int)std::ceil(x / (float)align) * align; };
    auto floor_by = [&](float x) { return (int)std::floor(x / (float)align) * align; };
    int wb, hb;
    if (le > 0) {
        const float sc = std::min((float)le / (float)w, (float)le / (float)h);
        wb = ceil_by((float)w * sc);
        hb = ceil_by((float)h * sc);
    } else {
        wb = std::max(align, (int)std::nearbyint((float)w / (float)align) * align);
        hb = std::max(align, (int)std::nearbyint((float)h / (float)align) * align);
    }
    if (max_pixels > 0 && (int64_t)hb * wb > max_pixels) {
        const float beta = std::sqrt((float)h * (float)w / (float)max_pixels);
        hb = std::max(align, floor_by((float)h / beta));
        wb = std::max(align, floor_by((float)w / beta));
    }
    // limit_long_edge guard matching mtmd-image.h:230
    while ((int64_t)wb * hb > max_pixels && std::max(wb, hb) > align) {
        if (wb >= hb) wb -= align; else hb -= align;
    }
    out_w = wb; out_h = hb;
}

// Exact mirror of mtmd_image_f32::resize_bicubic_opencv + normalize + HWC->CHW.
static bool preprocess_image_to_chw(const std::string & img_path, const PixtralPreprocMeta & m,
                                    int & n_px, int & n_py, std::vector<float> & out_chw, std::string & err) {
    FILE * f = std::fopen(img_path.c_str(), "rb");
    if (!f) { err = "cannot open image file"; return false; }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 128L * 1024 * 1024) { std::fclose(f); err = "invalid image file size"; return false; }
    std::vector<unsigned char> raw((size_t)sz);
    bool rok = (std::fread(raw.data(), 1, raw.size(), f) == raw.size());
    std::fclose(f);
    if (!rok) { err = "cannot read image bytes"; return false; }

    int sw = 0, sh = 0;
    unsigned char * rgb = wuffs_image_load_rgb_from_memory(raw.data(), raw.size(), &sw, &sh);
    if (!rgb || sw <= 0 || sh <= 0) {
        if (rgb) wuffs_image_free(rgb);
        err = "wuffs failed to decode image";
        return false;
    }

    int tw = 0, th = 0;
    pixtral_target_size(sw, sh, m, tw, th);
    n_px = tw / m.patch_size;
    n_py = th / m.patch_size;
    const size_t plane = (size_t)tw * (size_t)th;
    out_chw.resize((size_t)3 * plane);
    const float inv_std[3] = {1.0f / m.stdv[0], 1.0f / m.stdv[1], 1.0f / m.stdv[2]};

    if (sw == tw && sh == th) {
        for (size_t i = 0; i < plane; ++i) {
            out_chw[0 * plane + i] = (rgb[i * 3 + 0] / 255.0f - m.mean[0]) * inv_std[0];
            out_chw[1 * plane + i] = (rgb[i * 3 + 1] / 255.0f - m.mean[1]) * inv_std[1];
            out_chw[2 * plane + i] = (rgb[i * 3 + 2] / 255.0f - m.mean[2]) * inv_std[2];
        }
    } else {
        struct Filter { int idx[4]; float w[4]; };
        auto build_filters = [](int in, int out) {
            std::vector<Filter> res((size_t)out);
            const double scale = (double)in / (double)out;
            constexpr float a = -0.75f;
            for (int i = 0; i < out; ++i) {
                const float pos = (float)((i + 0.5) * scale - 0.5);
                const int base = (int)std::floor(pos);
                const float x = pos - (float)base;
                const float y = 1.0f - x;
                Filter & fl = res[(size_t)i];
                for (int j = 0; j < 4; ++j) fl.idx[j] = std::max(0, std::min(base + j - 1, in - 1));
                fl.w[0] = a * x * y * y;
                fl.w[1] = ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
                fl.w[2] = ((a + 2.0f) * y - (a + 3.0f)) * y * y + 1.0f;
                fl.w[3] = 1.0f - fl.w[0] - fl.w[1] - fl.w[2];
            }
            return res;
        };
        const auto cols = build_filters(sw, tw);
        const auto rows = build_filters(sh, th);
        for (int ry = 0; ry < th; ++ry) {
            const Filter & rf = rows[(size_t)ry];
            const size_t roff = (size_t)ry * (size_t)tw;
            for (int cx = 0; cx < tw; ++cx) {
                const Filter & cf = cols[(size_t)cx];
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const unsigned char * sr = rgb + (size_t)rf.idx[j] * (size_t)sw * 3u;
                    const float rw = rf.w[j];
                    for (int i = 0; i < 4; ++i) {
                        const unsigned char * px = sr + (size_t)cf.idx[i] * 3u;
                        const float ww = cf.w[i] * rw;
                        v0 += (float)px[0] * ww;
                        v1 += (float)px[1] * ww;
                        v2 += (float)px[2] * ww;
                    }
                }
                const size_t o = roff + (size_t)cx;
                v0 = std::min(255.0f, std::max(0.0f, v0));
                v1 = std::min(255.0f, std::max(0.0f, v1));
                v2 = std::min(255.0f, std::max(0.0f, v2));
                out_chw[0 * plane + o] = (v0 / 255.0f - m.mean[0]) * inv_std[0];
                out_chw[1 * plane + o] = (v1 / 255.0f - m.mean[1]) * inv_std[1];
                out_chw[2 * plane + o] = (v2 / 255.0f - m.mean[2]) * inv_std[2];
            }
        }
    }
    wuffs_image_free(rgb);
    return true;
}

int main(int argc, char ** argv) {
    std::string mmproj_path;
    std::string model_path;
    int n_threads = (int)std::thread::hardware_concurrency();
    if (n_threads <= 0) n_threads = 4;
    if (n_threads > 14) n_threads = 14;
    int max_tokens = 3025;
    int min_tokens = 0;
    bool use_gpu = false;
    bool pixels_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) n_threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::max(0, std::atoi(argv[++i]));
        else if (a == "--min-tokens" && i + 1 < argc) min_tokens = std::max(0, std::atoi(argv[++i]));
        else if (a == "--gpu") use_gpu = true;
        else if (a == "--pixels-only") pixels_only = true;
    }
    if (mmproj_path.empty()) {
        std::fprintf(stderr, "usage: %s --mmproj PATH [--model PATH] [--threads N] [--max-tokens N] [--min-tokens N] [--pixels-only]\n", argv[0]);
        return 2;
    }

    PixtralPreprocMeta meta;
    if (!read_pixtral_meta(mmproj_path.c_str(), meta)) {
        std::fprintf(stderr, "[strata-vision-pixtral] ERROR: clip.vision.projection_dim missing in %s\n", mmproj_path.c_str());
        return 1;
    }

    mtmd_context * ctx = nullptr;
    if (!pixels_only) {
        if (use_gpu) {
            std::fprintf(stderr, "[strata-vision-pixtral] --gpu ignored in CPU-only build (preserving P100 VRAM)\n");
        }
        llama_log_set(stderr_log_cb, nullptr);
        mtmd_helper_log_set(stderr_log_cb, nullptr);

        mtmd_context_params mparams = mtmd_context_params_default();
        mparams.use_gpu = false;
        mparams.n_threads = n_threads;
        mparams.print_timings = false;
        mparams.warmup = false;
        if (max_tokens > 0) mparams.image_max_tokens = max_tokens;
        if (min_tokens > 0) mparams.image_min_tokens = min_tokens;

        ctx = mtmd_init_from_file(mmproj_path.c_str(), nullptr, mparams);
        if (!ctx) {
            std::fprintf(stderr, "[strata-vision-pixtral] ERROR: failed to init mtmd from %s\n", mmproj_path.c_str());
            return 1;
        }
        if (!mtmd_support_vision(ctx)) {
            std::fprintf(stderr, "[strata-vision-pixtral] ERROR: mmproj does not report vision support\n");
            mtmd_free(ctx);
            return 1;
        }
        std::fprintf(stderr, "[strata-vision-pixtral] ready: mmproj=%s n_embd=%d threads=%d max_tokens=%d\n",
                     mmproj_path.c_str(), meta.proj_dim, n_threads, max_tokens);
        std::printf("READY %d mtmd\n", meta.proj_dim);
    } else {
        std::fprintf(stderr, "[strata-vision-pixtral] ready (pixels-only, 0 B mmproj RAM): patch=%d merge=%d edge=%d\n",
                     meta.patch_size, meta.n_merge, meta.longest_edge);
        std::printf("READY %d pixels-only\n", meta.proj_dim);
    }
    std::fflush(stdout);

    std::string line;
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), stdin)) {
        line = buf;
        while (!line.empty() && (line.back() == 10 || line.back() == 13)) line.pop_back();
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("PIX ", 0) == 0) {
            std::istringstream iss(line.substr(4));
            std::string img_path, out_path;
            if (!(iss >> img_path >> out_path)) {
                std::printf("ERR bad PIX arguments\n");
                std::fflush(stdout);
                continue;
            }
            int n_px = 0, n_py = 0;
            std::vector<float> chw;
            std::string perr;
            if (!preprocess_image_to_chw(img_path, meta, n_px, n_py, chw, perr)) {
                std::printf("ERR %s\n", perr.c_str());
                std::fflush(stdout);
                continue;
            }
            if (!write_ncp1(out_path, n_px, n_py, meta.patch_size, chw.data())) {
                std::printf("ERR write NCP1 failed\n");
                std::fflush(stdout);
                continue;
            }
            int nx = n_px / meta.n_merge;
            int ny = n_py / meta.n_merge;
            int n_tok = nx * ny + std::max(0, ny - 1);
            std::printf("OKP %d %d %d\n", n_px, n_py, n_tok);
            std::fflush(stdout);
        } else if (line.rfind("ENC ", 0) == 0) {
            if (!ctx) {
                std::printf("ERR ENC unavailable in --pixels-only mode\n");
                std::fflush(stdout);
                continue;
            }
            std::istringstream iss(line.substr(4));
            std::string img_path, out_path;
            if (!(iss >> img_path >> out_path)) {
                std::printf("ERR bad ENC arguments\n");
                std::fflush(stdout);
                continue;
            }
            mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
            mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, img_path.c_str(), false, opt);
            if (!bw.bitmap) {
                std::printf("ERR cannot read the image\n");
                std::fflush(stdout);
                continue;
            }
            mtmd_input_part part{};
            part.text = nullptr;
            part.bitmap = bw.bitmap;
            const mtmd_input_part * parts[1] = { &part };
            mtmd_input_chunks * chunks = mtmd_input_chunks_init();
            int32_t tok_rc = mtmd_tokenize_from_parts(ctx, chunks, parts, 1, /*add_special=*/false);
            mtmd_bitmap_free(bw.bitmap);
            if (tok_rc != 0) {
                mtmd_input_chunks_free(chunks);
                std::printf("ERR tokenize failed (rc=%d)\n", tok_rc);
                std::fflush(stdout);
                continue;
            }
            const mtmd_input_chunk * img_chunk = nullptr;
            size_t nc = mtmd_input_chunks_size(chunks);
            for (size_t i = 0; i < nc; ++i) {
                const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
                if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    img_chunk = c;
                    break;
                }
            }
            if (!img_chunk) {
                mtmd_input_chunks_free(chunks);
                std::printf("ERR no image chunk produced\n");
                std::fflush(stdout);
                continue;
            }
            int32_t enc_rc = mtmd_encode_chunk(ctx, img_chunk);
            if (enc_rc != 0) {
                mtmd_input_chunks_free(chunks);
                std::printf("ERR encode failed (rc=%d)\n", enc_rc);
                std::fflush(stdout);
                continue;
            }
            const mtmd_image_tokens * itok = mtmd_input_chunk_get_tokens_image(img_chunk);
            int32_t n_tok = (int32_t)mtmd_image_tokens_get_n_tokens(itok);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
            int32_t nx = (int32_t)mtmd_image_tokens_get_nx(itok);
            int32_t ny = (int32_t)mtmd_image_tokens_get_ny(itok);
#pragma GCC diagnostic pop
            const float * embd = mtmd_get_output_embd(ctx);
            bool wok = embd && n_tok > 0 && write_ncv1(out_path, n_tok, nx, ny, meta.proj_dim, embd);
            mtmd_input_chunks_free(chunks);
            if (!wok) {
                std::printf("ERR write NCV1 failed\n");
                std::fflush(stdout);
                continue;
            }
            std::printf("OK %d %d %d\n", n_tok, nx, ny);
            std::fflush(stdout);
        } else {
            std::printf("ERR unknown command\n");
            std::fflush(stdout);
        }
    }

    if (ctx) mtmd_free(ctx);
    return 0;
}
