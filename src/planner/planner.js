import { resolve, dirname } from "path"
import { fileURLToPath } from "url"
import { mkdirSync } from "fs"

const __dir = dirname(fileURLToPath(import.meta.url))
const DATA  = resolve(__dir, "../../data")
const FILE  = resolve(DATA, "planner.json")

const EMPTY = { missions: [], tasks: [], feedback: [] }

export class Planner {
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
    // Ensure all arrays exist (backward compat)
    this._data.missions  ??= []
    this._data.tasks     ??= []
    this._data.feedback  ??= []
  }

  async save() {
    await Bun.write(FILE, JSON.stringify(this._data, null, 2))
  }

  // ── Missions ─────────────────────────────────────────────────────────────

  createMission(title, description = "") {
    const mission = {
      id:          crypto.randomUUID(),
      title,
      description,
      status:      "active",
      createdAt:   new Date().toISOString(),
      updatedAt:   new Date().toISOString(),
    }
    this._data.missions.push(mission)
    this.save()
    return mission
  }

  updateMission(id, patch) {
    const m = this._find("missions", id)
    Object.assign(m, patch, { updatedAt: new Date().toISOString() })
    this.save()
    return m
  }

  // ── Tasks ─────────────────────────────────────────────────────────────────

  createTask(title, description = "", { missionId = null, priority = "medium" } = {}) {
    const task = {
      id:          crypto.randomUUID(),
      missionId,
      title,
      description,
      status:      "pending",
      priority,
      createdAt:   new Date().toISOString(),
      updatedAt:   new Date().toISOString(),
    }
    this._data.tasks.push(task)
    this.save()
    return task
  }

  updateTask(id, patch) {
    const t = this._find("tasks", id)
    Object.assign(t, patch, { updatedAt: new Date().toISOString() })
    this.save()
    return t
  }

  // ── Feedback ──────────────────────────────────────────────────────────────

  addFeedback({ missionId = null, taskId = null, content, rating = null }) {
    const fb = {
      id:        crypto.randomUUID(),
      missionId,
      taskId,
      content,
      rating,
      createdAt: new Date().toISOString(),
    }
    this._data.feedback.push(fb)
    this.save()
    return fb
  }

  // ── Queries ───────────────────────────────────────────────────────────────

  getMissionContext(missionId) {
    const mission = this._data.missions.find(m => m.id === missionId)
    if (!mission) return ""
    const tasks    = this._data.tasks.filter(t => t.missionId === missionId)
    const feedback = this._data.feedback.filter(f => f.missionId === missionId).slice(-5)

    let out = `## Active Mission: ${mission.title}\n`
    if (mission.description) out += `${mission.description}\n`
    out += `Status: ${mission.status}\n\n`

    if (tasks.length > 0) {
      out += "### Tasks\n"
      for (const t of tasks) {
        const icon = { pending: "○", in_progress: "◐", completed: "●", blocked: "✗" }[t.status] || "?"
        out += `${icon} [${t.priority}] ${t.title} — ${t.status}\n`
      }
      out += "\n"
    }

    if (feedback.length > 0) {
      out += "### Recent Feedback\n"
      for (const f of feedback) {
        const rating = f.rating ? ` (${f.rating}/5)` : ""
        out += `- ${f.content}${rating}\n`
      }
    }

    return out
  }

  listActive() {
    return {
      missions: this._data.missions.filter(m => m.status === "active"),
      tasks:    this._data.tasks.filter(t => t.status !== "completed"),
    }
  }

  getStats(missionId) {
    const tasks    = this._data.tasks.filter(t => t.missionId === missionId)
    const feedback = this._data.feedback.filter(f => f.missionId === missionId)
    const rated    = feedback.filter(f => f.rating !== null)
    const avgRating = rated.length > 0
      ? rated.reduce((s, f) => s + f.rating, 0) / rated.length
      : null
    return {
      totalTasks:     tasks.length,
      completedTasks: tasks.filter(t => t.status === "completed").length,
      avgRating,
      feedbackCount:  feedback.length,
    }
  }

  formatForPrompt(missionId = null) {
    if (!missionId) {
      const active = this.listActive()
      if (active.missions.length === 0) return ""
      return this.getMissionContext(active.missions[0].id)
    }
    return this.getMissionContext(missionId)
  }

  // ── Internal ──────────────────────────────────────────────────────────────

  _find(collection, idPrefix) {
    const item = this._data[collection].find(
      x => x.id === idPrefix || x.id.startsWith(idPrefix)
    )
    if (!item) throw new Error(`${collection.slice(0, -1)} not found: ${idPrefix}`)
    return item
  }
}
