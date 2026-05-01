/**
 * shim.c — thin C wrapper over llama.cpp for Bun FFI
 *
 * All functions use simple pointer/primitive types so Bun FFI can call them
 * without knowing about llama.cpp's internal struct layouts.
 *
 * Targets llama.cpp b4000+ API (2025).
 */

#include "llama.h"
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

// ─── Backend ────────────────────────────────────────────────────────────────

static void shim_silent_log(enum ggml_log_level level, const char* text, void* user_data) {
    (void)level; (void)text; (void)user_data;
}

void shim_backend_init(void) {
    llama_log_set(shim_silent_log, NULL); /* silent by default */
    llama_backend_init();
}

void shim_set_verbose(bool verbose) {
    llama_log_set(verbose ? NULL : shim_silent_log, NULL);
}

void shim_backend_free(void) {
    llama_backend_free();
}

// ─── Model ──────────────────────────────────────────────────────────────────

void* shim_load_model(const char* path, int32_t n_gpu_layers) {
    struct llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = n_gpu_layers;
    return (void*)llama_model_load_from_file(path, params);
}

void shim_free_model(void* model) {
    if (model) llama_model_free((struct llama_model*)model);
}

// ─── Context ────────────────────────────────────────────────────────────────

void* shim_create_context(void* model, uint32_t n_ctx, int32_t n_threads, bool flash_attn) {
    struct llama_context_params params = llama_context_default_params();
    params.n_ctx             = n_ctx;
    params.n_threads         = n_threads;
    params.n_threads_batch   = n_threads;
    params.flash_attn_type   = flash_attn
                                 ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                 : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return (void*)llama_init_from_model((struct llama_model*)model, params);
}

void shim_free_context(void* ctx) {
    if (ctx) llama_free((struct llama_context*)ctx);
}

// ─── Vocab helpers ──────────────────────────────────────────────────────────

static const struct llama_vocab* get_vocab(void* model) {
    return llama_model_get_vocab((const struct llama_model*)model);
}

// ─── Tokenization ───────────────────────────────────────────────────────────

int32_t shim_tokenize(void* model, const char* text, int32_t text_len,
                      int32_t* tokens, int32_t n_tokens_max,
                      bool add_special, bool parse_special) {
    return llama_tokenize(
        get_vocab(model),
        text, text_len,
        (llama_token*)tokens, n_tokens_max,
        add_special, parse_special);
}

int32_t shim_token_to_piece(void* model, int32_t token,
                             char* buf, int32_t length, bool special) {
    return llama_token_to_piece(
        get_vocab(model),
        (llama_token)token,
        buf, length,
        0,       /* lstrip */
        special);
}

bool shim_token_is_eog(void* model, int32_t token) {
    return llama_vocab_is_eog(get_vocab(model), (llama_token)token);
}

// ─── Batch (opaque heap wrapper) ────────────────────────────────────────────

typedef struct {
    struct llama_batch batch;
    int32_t            n_max;
} shim_batch_t;

void* shim_batch_create(int32_t n_tokens_max) {
    shim_batch_t* sb = (shim_batch_t*)malloc(sizeof(shim_batch_t));
    if (!sb) return NULL;
    sb->n_max = n_tokens_max;
    sb->batch = llama_batch_init(n_tokens_max, 0, 1);
    return (void*)sb;
}

void shim_batch_add(void* batch, int32_t token, int32_t pos, bool logits) {
    shim_batch_t* sb = (shim_batch_t*)batch;
    struct llama_batch* b = &sb->batch;
    int32_t i = b->n_tokens;
    b->token   [i] = (llama_token)token;
    b->pos     [i] = (llama_pos)pos;
    b->n_seq_id[i] = 1;
    b->seq_id  [i][0] = 0;
    b->logits  [i] = logits ? 1 : 0;
    b->n_tokens++;
}

void shim_batch_clear(void* batch) {
    ((shim_batch_t*)batch)->batch.n_tokens = 0;
}

void shim_batch_free(void* batch) {
    if (!batch) return;
    shim_batch_t* sb = (shim_batch_t*)batch;
    llama_batch_free(sb->batch);
    free(sb);
}

int32_t shim_batch_decode(void* ctx, void* batch) {
    return llama_decode((struct llama_context*)ctx, ((shim_batch_t*)batch)->batch);
}

int32_t shim_batch_n_tokens(void* batch) {
    return ((shim_batch_t*)batch)->batch.n_tokens;
}

// ─── Sampler chain ──────────────────────────────────────────────────────────

void* shim_sampler_create(float temp, float top_p, uint32_t seed) {
    struct llama_sampler_chain_params params = llama_sampler_chain_default_params();
    struct llama_sampler* chain = llama_sampler_chain_init(params);
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    return (void*)chain;
}

int32_t shim_sampler_sample(void* sampler, void* ctx, int32_t idx) {
    return (int32_t)llama_sampler_sample(
        (struct llama_sampler*)sampler,
        (struct llama_context*)ctx,
        idx);
}

void shim_sampler_accept(void* sampler, int32_t token) {
    llama_sampler_accept((struct llama_sampler*)sampler, (llama_token)token);
}

void shim_sampler_reset(void* sampler) {
    llama_sampler_reset((struct llama_sampler*)sampler);
}

void shim_sampler_free(void* sampler) {
    if (sampler) llama_sampler_free((struct llama_sampler*)sampler);
}

// ─── KV cache / state ───────────────────────────────────────────────────────

size_t shim_state_get_size(void* ctx) {
    return llama_state_get_size((struct llama_context*)ctx);
}

size_t shim_state_get_data(void* ctx, uint8_t* dst, size_t size) {
    return llama_state_get_data((struct llama_context*)ctx, dst, size);
}

size_t shim_state_set_data(void* ctx, const uint8_t* src, size_t size) {
    return llama_state_set_data((struct llama_context*)ctx, src, size);
}

void shim_kv_cache_clear(void* ctx) {
    llama_memory_clear(llama_get_memory((struct llama_context*)ctx), false);
}

// ─── Metadata / misc ────────────────────────────────────────────────────────

int32_t shim_model_meta_val_str(void* model, const char* key,
                                 char* buf, size_t buf_size) {
    return llama_model_meta_val_str(
        (const struct llama_model*)model,
        key, buf, buf_size);
}

int32_t shim_n_vocab(void* model) {
    return llama_vocab_n_tokens(get_vocab(model));
}

int32_t shim_n_ctx(void* ctx) {
    return (int32_t)llama_n_ctx((struct llama_context*)ctx);
}
