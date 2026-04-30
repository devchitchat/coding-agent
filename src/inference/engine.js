import { getLlama } from "../ffi/llama.js"

// ─── Chat template formatters ────────────────────────────────────────────────

const templates = {
  chatml(messages) {
    let out = ""
    for (const m of messages) {
      out += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`
    }
    out += "<|im_start|>assistant\n"
    return out
  },

  llama3(messages) {
    let out = "<|begin_of_text|>"
    for (const m of messages) {
      out += `<|start_header_id|>${m.role}<|end_header_id|>\n\n${m.content}<|eot_id|>`
    }
    out += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return out
  },

  mistral(messages) {
    let out = ""
    let first = true
    for (const m of messages) {
      if (m.role === "system") {
        out += `[INST] ${m.content}\n`
        first = false
      } else if (m.role === "user") {
        out += first ? `[INST] ${m.content} [/INST]` : `[INST] ${m.content} [/INST]`
        first = false
      } else if (m.role === "assistant") {
        out += ` ${m.content}</s>`
      }
    }
    return out
  },

  gemma(messages) {
    let out = ""
    for (const m of messages) {
      if (m.role === "system") {
        out += `<start_of_turn>user\n${m.content}<end_of_turn>\n`
      } else {
        const role = m.role === "assistant" ? "model" : "user"
        out += `<start_of_turn>${role}\n${m.content}<end_of_turn>\n`
      }
    }
    out += "<start_of_turn>model\n"
    return out
  },

  deepseek(messages) {
    let out = ""
    for (const m of messages) {
      if (m.role === "system") {
        out += `${m.content}\n\n`
      } else if (m.role === "user") {
        out += `User: ${m.content}\n\nAssistant:`
      } else if (m.role === "assistant") {
        out += ` ${m.content}\n\n`
      }
    }
    return out
  },
}

function detectTemplate(modelPath, metaTemplate) {
  if (metaTemplate) {
    const t = metaTemplate.toLowerCase()
    if (t.includes("llama-3") || t.includes("llama3") || t.includes("begin_of_text")) return "llama3"
    if (t.includes("mistral") || t.includes("[inst]")) return "mistral"
    if (t.includes("gemma") || t.includes("start_of_turn")) return "gemma"
    if (t.includes("deepseek")) return "deepseek"
    if (t.includes("chatml") || t.includes("im_start")) return "chatml"
  }
  const lower = (modelPath || "").toLowerCase()
  if (lower.includes("llama-3") || lower.includes("llama3")) return "llama3"
  if (lower.includes("mistral")) return "mistral"
  if (lower.includes("gemma")) return "gemma"
  if (lower.includes("deepseek")) return "deepseek"
  return "chatml"
}

// ─── InferenceEngine ─────────────────────────────────────────────────────────

export class InferenceEngine {
  constructor({ modelPath, nGpuLayers = 0, nCtx = 4096, nThreads = 4, flashAttn = false } = {}) {
    this.modelPath   = modelPath
    this.nGpuLayers  = nGpuLayers
    this.nCtx        = nCtx
    this.nThreads    = nThreads
    this.flashAttn   = flashAttn

    this._llama      = null
    this._model      = null
    this._ctx        = null
    this._batch      = null
    this._template   = "chatml"
    this.modelName   = modelPath ? modelPath.split("/").pop() : "unknown"
  }

  async load() {
    if (!this.modelPath) throw new Error("modelPath is required")

    this._llama = getLlama()
    this._llama.backendInit()

    process.stdout.write(`[engine] Loading model ${this.modelName} …`)
    this._model = this._llama.loadModel(this.modelPath, this.nGpuLayers)
    if (!this._model) throw new Error(`Failed to load model: ${this.modelPath}`)
    console.log(" done")

    process.stdout.write("[engine] Creating context …")
    this._ctx = this._llama.createContext(this._model, this.nCtx, this.nThreads, this.flashAttn)
    if (!this._ctx) throw new Error("Failed to create llama context")
    console.log(" done")

    this._batch = this._llama.batchCreate(Math.min(this.nCtx, 2048))

    // Detect chat template from model metadata
    const metaTemplate = this._llama.modelMetaValStr(this._model, "tokenizer.chat_template")
    this._template = detectTemplate(this.modelPath, metaTemplate)
    console.log(`[engine] Chat template: ${this._template}`)
  }

  formatMessages(messages) {
    const fn = templates[this._template] || templates.chatml
    return fn(messages)
  }

  async *generate(messages, {
    temperature = 0.7,
    topP        = 0.9,
    maxTokens   = 2048,
    seed,
    kvCache,
  } = {}) {
    const llama   = this._llama
    const model   = this._model
    const ctx     = this._ctx
    const batch   = this._batch

    const useSeed = (seed !== undefined) ? seed : (Math.random() * 0xFFFFFFFF) >>> 0
    const sampler = llama.samplerCreate(temperature, topP, useSeed)

    try {
      const prompt  = this.formatMessages(messages)
      const tokens  = llama.tokenize(model, prompt, true, true)
      const nTokens = tokens.length

      // ── KV cache: try to reuse system-prompt prefix ────────────────────────
      const sysMsg   = messages.find(m => m.role === "system")
      const sysTokens = sysMsg
        ? llama.tokenize(model, this.formatMessages([sysMsg]).trimEnd(), true, true)
        : null

      let nPast = 0
      let restored = false

      if (kvCache && sysTokens && sysTokens.length > 0) {
        const entry = kvCache.get(sysTokens)
        if (entry) {
          llama.kvCacheClear(ctx)
          llama.stateSetData(ctx, entry.stateBuffer)
          nPast    = entry.nTokens
          restored = true
        }
      }

      // ── Encode prompt tokens ───────────────────────────────────────────────
      const BATCH_SIZE = 512
      const startPos   = restored ? nPast : 0
      const tokensToEncode = restored ? tokens.slice(nPast) : tokens

      for (let off = 0; off < tokensToEncode.length; off += BATCH_SIZE) {
        llama.batchClear(batch)
        const chunk = tokensToEncode.slice(off, off + BATCH_SIZE)
        for (let i = 0; i < chunk.length; i++) {
          const isLast = (off + i) === tokensToEncode.length - 1
          llama.batchAdd(batch, chunk[i], startPos + off + i, isLast)
        }
        const ret = llama.batchDecode(ctx, batch)
        if (ret !== 0) throw new Error(`llama_decode failed: ${ret}`)
      }

      // Save KV state after system prompt if not restored
      if (kvCache && sysTokens && sysTokens.length > 0 && !restored) {
        const stateBuffer = llama.stateGetData(ctx)
        kvCache.set(sysTokens, stateBuffer, sysTokens.length)
      }

      // ── Sample loop ────────────────────────────────────────────────────────
      let nGenerated = 0
      let pos        = startPos + tokensToEncode.length

      while (nGenerated < maxTokens) {
        const lastIdx = llama.batchNTokens(batch) - 1
        const token   = llama.samplerSample(sampler, ctx, lastIdx)

        if (llama.tokenIsEog(model, token)) break

        const piece = llama.tokenToPiece(model, token, false)
        if (piece) yield piece

        llama.samplerAccept(sampler, token)
        nGenerated++

        llama.batchClear(batch)
        llama.batchAdd(batch, token, pos, true)
        pos++

        const ret = llama.batchDecode(ctx, batch)
        if (ret !== 0) throw new Error(`llama_decode failed during sampling: ${ret}`)
      }
    } finally {
      llama.samplerFree(sampler)
    }
  }

  unload() {
    const llama = this._llama
    if (!llama) return

    if (this._batch)  { llama.batchFree(this._batch);  this._batch   = null }
    if (this._ctx)    { llama.freeContext(this._ctx);   this._ctx     = null }
    if (this._model)  { llama.freeModel(this._model);   this._model   = null }

    llama.backendFree()
    this._llama = null
    console.log("[engine] Unloaded")
  }
}
