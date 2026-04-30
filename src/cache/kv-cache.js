// KVCache — LRU in-memory store for llama KV states, keyed by system-prompt token hash

export class KVCache {
  constructor({ maxEntries = 4 } = {}) {
    this.maxEntries = maxEntries
    /** @type {Map<string, { key: string, stateBuffer: Uint8Array, nTokens: number, lastUsed: number }>} */
    this._store = new Map()
  }

  // FNV-1a over a Int32Array
  hash(tokens) {
    let h = 2166136261
    for (let i = 0; i < tokens.length; i++) {
      const v = tokens[i]
      h ^= v & 0xFF;         h = Math.imul(h, 16777619)
      h ^= (v >> 8) & 0xFF;  h = Math.imul(h, 16777619)
      h ^= (v >> 16) & 0xFF; h = Math.imul(h, 16777619)
      h ^= (v >> 24) & 0xFF; h = Math.imul(h, 16777619)
    }
    return (h >>> 0).toString(16).padStart(8, "0")
  }

  get(tokens) {
    const key = this.hash(tokens)
    const entry = this._store.get(key)
    if (!entry) return null
    entry.lastUsed = Date.now()
    return entry
  }

  set(tokens, stateBuffer, nTokens) {
    const key = this.hash(tokens)
    if (this._store.size >= this.maxEntries && !this._store.has(key)) {
      this.evict()
    }
    this._store.set(key, { key, stateBuffer, nTokens, lastUsed: Date.now() })
  }

  evict() {
    let oldest = null
    let oldestTime = Infinity
    for (const [k, entry] of this._store) {
      if (entry.lastUsed < oldestTime) {
        oldestTime = entry.lastUsed
        oldest = k
      }
    }
    if (oldest !== null) this._store.delete(oldest)
  }

  clear() {
    this._store.clear()
  }

  get size() {
    return this._store.size
  }
}
