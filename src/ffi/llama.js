import { dlopen, FFIType, ptr, CString } from "bun:ffi"
import { existsSync } from "fs"
import { resolve, dirname } from "path"
import { fileURLToPath } from "url"

const { i32, u32, u64, f32, bool: FFIBool, ptr: FFIPtr, void: FFIVoid, cstring } = FFIType

// ─── Locate the shim dylib ──────────────────────────────────────────────────

const __dir = dirname(fileURLToPath(import.meta.url))
const projectRoot = resolve(__dir, "../..")

function findShim() {
  if (process.env.LLAMA_SHIM_PATH) return process.env.LLAMA_SHIM_PATH
  const candidate = resolve(projectRoot, "lib/llama_shim.dylib")
  if (existsSync(candidate)) return candidate
  return null
}

const shimPath = findShim()
if (!shimPath) {
  throw new Error(
    `[llama.js] Cannot find lib/llama_shim.dylib.\n` +
    `Build it first:\n  ./build.sh\n` +
    `Or set the LLAMA_SHIM_PATH env variable to the dylib path.`
  )
}

// ─── dlopen ─────────────────────────────────────────────────────────────────

const { symbols } = dlopen(shimPath, {
  shim_backend_init:       { args: [],                                      returns: FFIVoid },
  shim_backend_free:       { args: [],                                      returns: FFIVoid },

  shim_load_model:         { args: [FFIPtr, i32],                           returns: FFIPtr  },
  shim_free_model:         { args: [FFIPtr],                                returns: FFIVoid },

  shim_create_context:     { args: [FFIPtr, u32, i32, FFIBool],             returns: FFIPtr  },
  shim_free_context:       { args: [FFIPtr],                                returns: FFIVoid },

  shim_tokenize:           { args: [FFIPtr, FFIPtr, i32, FFIPtr, i32, FFIBool, FFIBool], returns: i32 },
  shim_token_to_piece:     { args: [FFIPtr, i32, FFIPtr, i32, FFIBool],    returns: i32     },
  shim_token_is_eog:       { args: [FFIPtr, i32],                           returns: FFIBool },

  shim_batch_create:       { args: [i32],                                   returns: FFIPtr  },
  shim_batch_add:          { args: [FFIPtr, i32, i32, FFIBool],             returns: FFIVoid },
  shim_batch_clear:        { args: [FFIPtr],                                returns: FFIVoid },
  shim_batch_free:         { args: [FFIPtr],                                returns: FFIVoid },
  shim_batch_decode:       { args: [FFIPtr, FFIPtr],                        returns: i32     },
  shim_batch_n_tokens:     { args: [FFIPtr],                                returns: i32     },

  shim_sampler_create:     { args: [f32, f32, u32],                         returns: FFIPtr  },
  shim_sampler_sample:     { args: [FFIPtr, FFIPtr, i32],                   returns: i32     },
  shim_sampler_accept:     { args: [FFIPtr, i32],                           returns: FFIVoid },
  shim_sampler_reset:      { args: [FFIPtr],                                returns: FFIVoid },
  shim_sampler_free:       { args: [FFIPtr],                                returns: FFIVoid },

  shim_state_get_size:     { args: [FFIPtr],                                returns: u64     },
  shim_state_get_data:     { args: [FFIPtr, FFIPtr, u64],                   returns: u64     },
  shim_state_set_data:     { args: [FFIPtr, FFIPtr, u64],                   returns: u64     },
  shim_kv_cache_clear:     { args: [FFIPtr],                                returns: FFIVoid },

  shim_model_meta_val_str: { args: [FFIPtr, FFIPtr, FFIPtr, u64],           returns: i32     },
  shim_n_vocab:            { args: [FFIPtr],                                returns: i32     },
  shim_n_ctx:              { args: [FFIPtr],                                returns: i32     },
  shim_set_verbose:        { args: [FFIBool],                               returns: FFIVoid },
})

// ─── Helpers ─────────────────────────────────────────────────────────────────

const enc = new TextEncoder()

/** JS string → null-terminated Uint8Array whose .ptr is stable */
function strBuf(s) {
  const bytes = enc.encode(s)
  const buf = new Uint8Array(bytes.length + 1)
  buf.set(bytes)
  return buf
}

/** Allocate a char output buffer of `size` bytes */
function outBuf(size) {
  return new Uint8Array(size)
}

/** Read a C string back from a Uint8Array starting at offset 0 */
function readCStr(buf) {
  const end = buf.indexOf(0)
  return new TextDecoder().decode(end === -1 ? buf : buf.subarray(0, end))
}

// ─── LlamaFFI class ─────────────────────────────────────────────────────────

export class LlamaFFI {
  // ── Backend ────────────────────────────────────────────────────────────────
  backendInit()         { symbols.shim_backend_init() }
  backendFree()         { symbols.shim_backend_free() }
  setVerbose(verbose)   { symbols.shim_set_verbose(verbose) }

  // ── Model ──────────────────────────────────────────────────────────────────
  loadModel(path, nGpuLayers = 0) {
    const b = strBuf(path)
    const p = symbols.shim_load_model(ptr(b), nGpuLayers)
    return p === null || p === 0n ? null : p
  }

  freeModel(model) { symbols.shim_free_model(model) }

  // ── Context ────────────────────────────────────────────────────────────────
  createContext(model, nCtx, nThreads, flashAttn = false) {
    const p = symbols.shim_create_context(model, nCtx, nThreads, flashAttn)
    return p === null || p === 0n ? null : p
  }

  freeContext(ctx) { symbols.shim_free_context(ctx) }

  // ── Tokenize ───────────────────────────────────────────────────────────────
  tokenize(model, text, addSpecial = true, parseSpecial = true) {
    const textBuf = strBuf(text)
    const tokensBuf = new Int32Array(8192)
    const n = symbols.shim_tokenize(
      model,
      ptr(textBuf), textBuf.length - 1,
      ptr(tokensBuf), tokensBuf.length,
      addSpecial, parseSpecial
    )
    if (n < 0) throw new Error(`Tokenization failed (code ${n})`)
    return tokensBuf.slice(0, n)
  }

  tokenToPiece(model, token, special = false) {
    const buf = outBuf(256)
    const n = symbols.shim_token_to_piece(model, token, ptr(buf), buf.length, special)
    if (n < 0) return ""
    return new TextDecoder().decode(buf.subarray(0, n))
  }

  tokenIsEog(model, token) {
    return symbols.shim_token_is_eog(model, token)
  }

  // ── Batch ──────────────────────────────────────────────────────────────────
  batchCreate(nMax = 2048) {
    return symbols.shim_batch_create(nMax)
  }

  batchAdd(batch, token, pos, logits = false) {
    symbols.shim_batch_add(batch, token, pos, logits)
  }

  batchClear(batch) { symbols.shim_batch_clear(batch) }
  batchFree(batch)  { symbols.shim_batch_free(batch) }

  batchDecode(ctx, batch) {
    return symbols.shim_batch_decode(ctx, batch)
  }

  batchNTokens(batch) {
    return symbols.shim_batch_n_tokens(batch)
  }

  // ── Sampler ────────────────────────────────────────────────────────────────
  samplerCreate(temp = 0.7, topP = 0.9, seed = 0xDEADBEEF) {
    return symbols.shim_sampler_create(temp, topP, seed >>> 0)
  }

  samplerSample(sampler, ctx, idx) {
    return symbols.shim_sampler_sample(sampler, ctx, idx)
  }

  samplerAccept(sampler, token) { symbols.shim_sampler_accept(sampler, token) }
  samplerReset(sampler)         { symbols.shim_sampler_reset(sampler) }
  samplerFree(sampler)          { symbols.shim_sampler_free(sampler) }

  // ── KV state ──────────────────────────────────────────────────────────────
  stateGetSize(ctx) {
    return Number(symbols.shim_state_get_size(ctx))
  }

  stateGetData(ctx) {
    const size = this.stateGetSize(ctx)
    const buf = new Uint8Array(size)
    const written = Number(symbols.shim_state_get_data(ctx, ptr(buf), BigInt(size)))
    return buf.subarray(0, written)
  }

  stateSetData(ctx, buf) {
    return Number(symbols.shim_state_set_data(ctx, ptr(buf), BigInt(buf.length)))
  }

  kvCacheClear(ctx) { symbols.shim_kv_cache_clear(ctx) }

  // ── Metadata ──────────────────────────────────────────────────────────────
  modelMetaValStr(model, key) {
    const keyBuf = strBuf(key)
    const valBuf = outBuf(2048)
    const n = symbols.shim_model_meta_val_str(
      model, ptr(keyBuf), ptr(valBuf), BigInt(valBuf.length)
    )
    if (n < 0) return null
    return readCStr(valBuf)
  }

  nVocab(model) { return symbols.shim_n_vocab(model) }
  nCtx(ctx)     { return symbols.shim_n_ctx(ctx) }
}

// ─── Singleton ───────────────────────────────────────────────────────────────

let _instance = null

export function getLlama() {
  if (!_instance) _instance = new LlamaFFI()
  return _instance
}
