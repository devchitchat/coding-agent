import { resolve, dirname } from "path"
import { fileURLToPath } from "url"
import { mkdirSync } from "fs"

const __dir  = dirname(fileURLToPath(import.meta.url))
const DATA   = resolve(__dir, "../../data")
const FILE   = resolve(DATA, "memory.json")

const EMPTY  = { conversations: [] }

export class Memory {
  constructor() {
    this._data = null
  }

  async load() {
    mkdirSync(DATA, { recursive: true })
    try {
      const f = Bun.file(FILE)
      const exists = await f.exists()
      this._data = exists ? await f.json() : { ...EMPTY }
    } catch {
      this._data = { ...EMPTY }
    }
  }

  async save(conversation) {
    if (!conversation.id) conversation.id = crypto.randomUUID()
    if (!conversation.timestamp) conversation.timestamp = new Date().toISOString()

    // Upsert by id
    const idx = this._data.conversations.findIndex(c => c.id === conversation.id)
    if (idx >= 0) {
      this._data.conversations[idx] = conversation
    } else {
      this._data.conversations.push(conversation)
    }

    // Keep last 100
    if (this._data.conversations.length > 100) {
      this._data.conversations = this._data.conversations.slice(-100)
    }

    await Bun.write(FILE, JSON.stringify(this._data, null, 2))
  }

  async search(query) {
    if (!query) return []
    const lower = query.toLowerCase()
    const results = []
    for (const conv of this._data.conversations) {
      const text = conv.messages.map(m => m.content).join(" ").toLowerCase()
      if (text.includes(lower)) results.push(conv)
    }
    // Return top 5 (most recent matching)
    return results.slice(-5).reverse()
  }

  async getRecent(n = 10) {
    return this._data.conversations.slice(-n).reverse()
  }

  async clearAll() {
    this._data = { ...EMPTY }
    await Bun.write(FILE, JSON.stringify(this._data, null, 2))
  }
}
