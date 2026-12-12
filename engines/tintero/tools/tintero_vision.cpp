#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

void log_to_stderr(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (!text) return;
    if (level >= GGML_LOG_LEVEL_WARN) {
        std::fputs(text, stderr);
        std::fflush(stderr);
    }
}

std::string sanitize_msg(std::string s) {
    for (char & c : s) {
        if (c == '\n' || c == '\r') c = ' ';
    }
    return s;
}

void reply_err(const std::string & msg) {
    std::fprintf(stdout, "ERR %s\n", sanitize_msg(msg).c_str());
    std::fflush(stdout);
}

bool encode_image(mtmd_context * ctx, int32_t n_embd, const std::string & src_path,
                  const std::string & out_path, int32_t & out_tokens, std::string & err) {
    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    mtmd_helper_bitmap_wrapper wrap = mtmd_helper_bitmap_init_from_file(ctx, src_path.c_str(), false, opt);
    if (!wrap.bitmap) {
        err = "failed to decode image file: " + src_path;
        return false;
    }

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    if (!chunks) {
        mtmd_bitmap_free(wrap.bitmap);
        err = "failed to allocate mtmd_input_chunks";
        return false;
    }

    const char * marker = mtmd_default_marker();
    mtmd_input_text text{};
    text.text = marker;
    text.text_len = std::strlen(marker);
    text.add_special = false;
    text.parse_special = true;

    const mtmd_bitmap * bmps[1] = { wrap.bitmap };
    int32_t tok_rc = mtmd_tokenize(ctx, chunks, &text, bmps, 1);
    mtmd_bitmap_free(wrap.bitmap);
    wrap.bitmap = nullptr;

    if (tok_rc != 0) {
        mtmd_input_chunks_free(chunks);
        err = "mtmd_tokenize failed (code " + std::to_string(tok_rc) + ")";
        return false;
    }

    const mtmd_input_chunk * img_chunk = nullptr;
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i < n_chunks; ++i) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            img_chunk = ch;
            break;
        }
    }
    if (!img_chunk) {
        mtmd_input_chunks_free(chunks);
        err = "no image chunk produced by mtmd_tokenize";
        return false;
    }

    if (mtmd_encode_chunk(ctx, img_chunk) != 0) {
        mtmd_input_chunks_free(chunks);
        err = "mtmd_encode_chunk failed";
        return false;
    }

    const float * embd = mtmd_get_output_embd(ctx);
    const mtmd_image_tokens * img_toks = mtmd_input_chunk_get_tokens_image(img_chunk);
    if (!embd || !img_toks) {
        mtmd_input_chunks_free(chunks);
        err = "missing embeddings or image token metadata";
        return false;
    }

    const size_t n_tokens = mtmd_image_tokens_get_n_tokens(img_toks);
    const size_t nx = mtmd_image_tokens_get_nx(img_toks);
    const size_t ny = mtmd_image_tokens_get_ny(img_toks);
    if (n_tokens == 0 || nx == 0 || ny == 0 || nx * ny != n_tokens) {
        mtmd_input_chunks_free(chunks);
        err = "invalid image token grid (" + std::to_string(nx) + "x" + std::to_string(ny) +
              " != " + std::to_string(n_tokens) + ")";
        return false;
    }

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        mtmd_input_chunks_free(chunks);
        err = "failed to open output file: " + out_path;
        return false;
    }

    const int32_t hdr[5] = {
        0x31455653, // 'SVE1'
        static_cast<int32_t>(n_tokens),
        static_cast<int32_t>(nx),
        static_cast<int32_t>(ny),
        n_embd,
    };
    out.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char *>(embd),
              static_cast<std::streamsize>(n_tokens * static_cast<size_t>(n_embd) * sizeof(float)));
    out.flush();
    const bool ok = static_cast<bool>(out);
    out.close();
    mtmd_input_chunks_free(chunks);

    if (!ok) {
        err = "failed writing SVE1 embeddings to: " + out_path;
        return false;
    }
    out_tokens = static_cast<int32_t>(n_tokens);
    return true;
}

int32_t read_mmproj_dim(const std::string & mmproj_path) {
    gguf_init_params gparams{ /*no_alloc=*/true, /*ctx=*/nullptr };
    gguf_context * gctx = gguf_init_from_file(mmproj_path.c_str(), gparams);
    if (!gctx) return 0;
    int32_t dim = 0;
    const int64_t kid = gguf_find_key(gctx, "clip.vision.projection_dim");
    if (kid >= 0) {
        const enum gguf_type t = gguf_get_kv_type(gctx, kid);
        if (t == GGUF_TYPE_UINT32) dim = static_cast<int32_t>(gguf_get_val_u32(gctx, kid));
        else if (t == GGUF_TYPE_INT32) dim = gguf_get_val_i32(gctx, kid);
        else if (t == GGUF_TYPE_UINT64) dim = static_cast<int32_t>(gguf_get_val_u64(gctx, kid));
        else if (t == GGUF_TYPE_INT64) dim = static_cast<int32_t>(gguf_get_val_i64(gctx, kid));
    }
    gguf_free(gctx);
    return dim;
}

} // namespace

int main(int argc, char ** argv) {
    std::string mmproj_path;
    std::string model_path;
    bool use_gpu = false;
    int n_threads = 4;
    int max_tokens = 0;
    bool no_flash_attn = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mmproj" && i + 1 < argc) {
            mmproj_path = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--gpu") {
            use_gpu = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            n_threads = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            max_tokens = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--no-flash-attn") {
            no_flash_attn = true;
        }
    }

    if (mmproj_path.empty() || model_path.empty()) {
        std::fprintf(stderr, "usage: tintero-vision --mmproj <path> --model <path> [--gpu] [--threads N] [--max-tokens N] [--no-flash-attn]\n");
        return 2;
    }

    if (!use_gpu) {
        ::setenv("CUDA_VISIBLE_DEVICES", "", 1);
    }
    llama_log_set(log_to_stderr, nullptr);
    mtmd_helper_log_set(log_to_stderr, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stdout, "ERR failed to load text model metadata: %s\n", model_path.c_str());
        std::fflush(stdout);
        llama_backend_free();
        return 1;
    }

    mtmd_context_params cparams = mtmd_context_params_default();
    cparams.use_gpu = use_gpu;
    cparams.n_threads = n_threads;
    cparams.print_timings = false;
    cparams.warmup = false;
    if (max_tokens > 0) {
        cparams.image_max_tokens = max_tokens;
    }
    if (no_flash_attn) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    mtmd_context * ctx = mtmd_init_from_file(mmproj_path.c_str(), model, cparams);
    if (!ctx) {
        std::fprintf(stdout, "ERR failed to load vision projector: %s\n", mmproj_path.c_str());
        std::fflush(stdout);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    if (!mtmd_support_vision(ctx)) {
        std::fprintf(stdout, "ERR projector does not support vision\n");
        std::fflush(stdout);
        mtmd_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    int32_t n_embd = llama_model_n_embd_inp(model);
    if (n_embd <= 0) {
        n_embd = read_mmproj_dim(mmproj_path);
    }
    if (n_embd <= 0) {
        std::fprintf(stdout, "ERR could not determine vision projection_dim\n");
        std::fflush(stdout);
        mtmd_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    std::fprintf(stdout, "READY %d\n", n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        if (line == "QUIT") break;

        std::istringstream iss(line);
        std::string cmd, src, dst;
        if (!(iss >> cmd)) continue;
        if (cmd == "ENC") {
            if (!(iss >> src >> dst)) {
                reply_err("expected: ENC <image_path> <out_path>");
                continue;
            }
            int32_t n_tokens = 0;
            std::string err;
            if (encode_image(ctx, n_embd, src, dst, n_tokens, err)) {
                std::fprintf(stdout, "OK %d\n", n_tokens);
                std::fflush(stdout);
            } else {
                reply_err(err);
            }
        } else {
            reply_err("unsupported command: " + cmd);
        }
    }

    mtmd_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
