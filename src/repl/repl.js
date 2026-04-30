import readline from "readline"

// ANSI palette (matches index.js)
const c = {
  reset:   "\x1b[0m",
  bright:  "\x1b[1m",
  dim:     "\x1b[2m",
  red:     "\x1b[31m",
  green:   "\x1b[32m",
  yellow:  "\x1b[33m",
  blue:    "\x1b[34m",
  magenta: "\x1b[35m",
  cyan:    "\x1b[36m",
  gray:    "\x1b[90m",
}

function ask(rl, question) {
  return new Promise(resolve => rl.question(question, resolve))
}

function printTable(rows, cols) {
  const widths = cols.map((col, i) =>
    Math.max(col.length, ...rows.map(r => String(r[i] ?? "").length))
  )
  const row = (cells) =>
    cells.map((v, i) => String(v ?? "").padEnd(widths[i])).join("  ")
  console.log(c.dim + row(cols) + c.reset)
  console.log(c.dim + widths.map(w => "─".repeat(w)).join("  ") + c.reset)
  for (const r of rows) console.log(row(r))
}

export async function startREPL(engine, memory, planner, cache, config = {}) {
  let currentMissionId   = null
  let currentTaskId      = null
  let conversationMessages = [
    { role: "system", content: "You are a helpful assistant." },
  ]
  let conversationId     = crypto.randomUUID()

  const rl = readline.createInterface({
    input:  process.stdin,
    output: process.stdout,
    terminal: true,
  })

  console.log(`
${c.cyan}╔══════════════════════════════════════════════╗
║   Local LLM — Bun FFI / llama.cpp            ║
║   Model: ${(engine.modelName || "").padEnd(34)}║
╚══════════════════════════════════════════════╝${c.reset}
${c.gray}Type /help for commands or start chatting${c.reset}
`)

  const prompt = () => {
    const missionTag = currentMissionId
      ? `${c.yellow}[mission]${c.reset} `
      : ""
    return `${missionTag}${c.green}> ${c.reset}`
  }

  // ── Slash command handlers ─────────────────────────────────────────────────

  async function handleCommand(input) {
    const parts = input.slice(1).trim().split(/\s+/)
    const cmd   = parts[0]?.toLowerCase()
    const sub   = parts[1]?.toLowerCase()
    const rest  = parts.slice(2).join(" ")

    // ── /mission ──────────────────────────────────────────────────────────────
    if (cmd === "mission") {
      if (sub === "create") {
        const [title, ...descParts] = rest.split("|")
        const m = planner.createMission(title.trim(), descParts.join("|").trim())
        currentMissionId = m.id
        console.log(`${c.green}Mission created:${c.reset} ${m.title} (${m.id.slice(0, 8)})`)
        return
      }
      if (sub === "list") {
        const { missions } = planner.listActive()
        if (missions.length === 0) { console.log(`${c.gray}No active missions.${c.reset}`); return }
        printTable(
          missions.map(m => [m.id.slice(0, 8), m.status, m.title]),
          ["ID", "Status", "Title"]
        )
        return
      }
      if (sub === "set") {
        try {
          const m = planner._find("missions", rest.trim())
          currentMissionId = m.id
          console.log(`${c.cyan}Switched to mission:${c.reset} ${m.title}`)
        } catch (e) { console.log(`${c.red}${e.message}${c.reset}`) }
        return
      }
      if (sub === "done") {
        try {
          const m = planner.updateMission(rest.trim(), { status: "completed" })
          if (currentMissionId === m.id) currentMissionId = null
          console.log(`${c.green}Mission completed:${c.reset} ${m.title}`)
        } catch (e) { console.log(`${c.red}${e.message}${c.reset}`) }
        return
      }
      if (sub === "context") {
        if (!currentMissionId) { console.log(`${c.yellow}No active mission.${c.reset}`); return }
        console.log(planner.getMissionContext(currentMissionId))
        const stats = planner.getStats(currentMissionId)
        console.log(`${c.dim}Tasks: ${stats.completedTasks}/${stats.totalTasks} completed  Feedback: ${stats.feedbackCount}  Avg rating: ${stats.avgRating ? stats.avgRating.toFixed(1) : "n/a"}${c.reset}`)
        return
      }
      console.log(`${c.yellow}Unknown mission subcommand. Try: create | list | set | done | context${c.reset}`)
      return
    }

    // ── /task ─────────────────────────────────────────────────────────────────
    if (cmd === "task") {
      if (sub === "create") {
        const t = planner.createTask(rest, "", { missionId: currentMissionId })
        currentTaskId = t.id
        console.log(`${c.green}Task created:${c.reset} ${t.title} (${t.id.slice(0, 8)})`)
        return
      }
      if (sub === "list") {
        const tasks = currentMissionId
          ? planner._data.tasks.filter(t => t.missionId === currentMissionId)
          : planner._data.tasks
        if (tasks.length === 0) { console.log(`${c.gray}No tasks.${c.reset}`); return }
        printTable(
          tasks.map(t => [t.id.slice(0, 8), t.priority, t.status, t.title]),
          ["ID", "Priority", "Status", "Title"]
        )
        return
      }
      const statusMap = { start: "in_progress", done: "completed", block: "blocked" }
      if (statusMap[sub]) {
        try {
          const t = planner.updateTask(rest.trim(), { status: statusMap[sub] })
          console.log(`${c.cyan}Task [${sub}]:${c.reset} ${t.title}`)
        } catch (e) { console.log(`${c.red}${e.message}${c.reset}`) }
        return
      }
      console.log(`${c.yellow}Unknown task subcommand. Try: create | list | start | done | block${c.reset}`)
      return
    }

    // ── /feedback ─────────────────────────────────────────────────────────────
    if (cmd === "feedback") {
      const content = parts.slice(1).join(" ")
      planner.addFeedback({ missionId: currentMissionId, taskId: currentTaskId, content })
      console.log(`${c.green}Feedback saved.${c.reset}`)
      return
    }

    // ── /plan ─────────────────────────────────────────────────────────────────
    if (cmd === "plan") {
      const { missions, tasks } = planner.listActive()
      if (missions.length === 0 && tasks.length === 0) {
        console.log(`${c.gray}No active missions or tasks.${c.reset}`)
        return
      }
      if (missions.length > 0) {
        console.log(`${c.cyan}${c.bright}Missions:${c.reset}`)
        printTable(missions.map(m => [m.id.slice(0, 8), m.status, m.title]), ["ID", "Status", "Title"])
      }
      if (tasks.length > 0) {
        console.log(`\n${c.cyan}${c.bright}Tasks:${c.reset}`)
        printTable(tasks.map(t => [t.id.slice(0, 8), t.priority, t.status, t.title]), ["ID", "Priority", "Status", "Title"])
      }
      return
    }

    // ── /memory ───────────────────────────────────────────────────────────────
    if (cmd === "memory") {
      if (sub === "search") {
        const results = await memory.search(rest)
        if (results.length === 0) { console.log(`${c.gray}No results.${c.reset}`); return }
        for (const conv of results) {
          console.log(`${c.dim}[${conv.timestamp?.slice(0, 10)}] ${conv.id.slice(0, 8)}${c.reset}`)
          const preview = conv.messages.slice(0, 2).map(m => `  ${m.role}: ${m.content.slice(0, 80)}`).join("\n")
          console.log(preview)
        }
        return
      }
      if (sub === "recent") {
        const convs = await memory.getRecent(5)
        for (const conv of convs) {
          const msgs = conv.messages.length
          console.log(`${c.dim}[${conv.timestamp?.slice(0, 10)}]${c.reset} ${conv.id.slice(0, 8)} — ${msgs} messages`)
        }
        return
      }
      if (sub === "clear") {
        const answer = await ask(rl, `${c.red}Clear ALL memory? (yes/no): ${c.reset}`)
        if (answer.trim().toLowerCase() === "yes") {
          await memory.clearAll()
          console.log(`${c.green}Memory cleared.${c.reset}`)
        } else {
          console.log("Cancelled.")
        }
        return
      }
      console.log(`${c.yellow}Unknown memory subcommand. Try: search | recent | clear${c.reset}`)
      return
    }

    // ── /help ─────────────────────────────────────────────────────────────────
    if (cmd === "help") {
      console.log(`
${c.cyan}${c.bright}Commands:${c.reset}
  /mission create <title> | <desc>   Create mission (set as current)
  /mission list                      List active missions
  /mission set <id_prefix>           Switch active mission
  /mission done <id_prefix>          Mark mission completed
  /mission context                   Show mission + tasks + feedback

  /task create <title>               Create task (linked to current mission)
  /task list                         List tasks
  /task start <id_prefix>            Mark task in_progress
  /task done  <id_prefix>            Mark task completed
  /task block <id_prefix>            Mark task blocked

  /feedback <text>                   Add feedback to current mission
  /plan                              Show all active missions + tasks

  /memory search <query>             Search past conversations
  /memory recent                     Show last 5 conversations
  /memory clear                      Clear all memory

  /help                              Show this help
  /quit  /exit                       Exit
`)
      return
    }

    // ── /quit / /exit ─────────────────────────────────────────────────────────
    if (cmd === "quit" || cmd === "exit") {
      console.log(`${c.cyan}Goodbye!${c.reset}`)
      rl.close()
      process.exit(0)
    }

    console.log(`${c.yellow}Unknown command: /${cmd}. Type /help for help.${c.reset}`)
  }

  // ── Main loop ─────────────────────────────────────────────────────────────

  const loop = () => {
    rl.question(prompt(), async (rawInput) => {
      const input = rawInput.trim()

      if (!input) { loop(); return }

      if (input.startsWith("/")) {
        await handleCommand(input)
        loop()
        return
      }

      // ── Chat message ──────────────────────────────────────────────────────
      conversationMessages.push({ role: "user", content: input })

      // Inject planner context into system message if mission active
      const messages = [...conversationMessages]
      if (currentMissionId) {
        const planCtx = planner.formatForPrompt(currentMissionId)
        if (planCtx) {
          messages[0] = {
            role:    "system",
            content: messages[0].content + "\n\n" + planCtx,
          }
        }
      }

      process.stdout.write(`${c.cyan}Assistant:${c.reset} `)
      let fullResponse = ""

      try {
        for await (const chunk of engine.generate(messages, {
          temperature: config.temperature ?? 0.7,
          topP:        config.topP        ?? 0.9,
          maxTokens:   config.maxTokens   ?? 2048,
          kvCache:     cache,
        })) {
          process.stdout.write(chunk)
          fullResponse += chunk
        }
        console.log()
      } catch (err) {
        console.log()
        console.error(`${c.red}Error: ${err.message}${c.reset}`)
        loop()
        return
      }

      conversationMessages.push({ role: "assistant", content: fullResponse })

      // Save conversation
      await memory.save({
        id:         conversationId,
        timestamp:  new Date().toISOString(),
        missionId:  currentMissionId,
        messages:   [...conversationMessages.slice(1)], // exclude system
      })

      // Rate response if mission active
      if (currentMissionId) {
        const rateRaw = await ask(rl, `${c.dim}Rate this response (1-5) or Enter to skip: ${c.reset}`)
        const rating  = parseInt(rateRaw.trim(), 10)
        if (!isNaN(rating) && rating >= 1 && rating <= 5) {
          planner.addFeedback({
            missionId: currentMissionId,
            taskId:    currentTaskId,
            content:   `Response rated from conversation ${conversationId.slice(0, 8)}`,
            rating,
          })
        }
      }

      loop()
    })
  }

  loop()
}
