// Bun HTTP server — OpenAI + Ollama compatible + planner/memory APIs

export function createServer(engine, memory, planner, cache) {
  const modelName = engine.modelName

  // ── SSE helpers ───────────────────────────────────────────────────────────

  function sseStream(gen) {
    let controller
    const stream = new ReadableStream({
      async start(c) {
        controller = c
        try {
          for await (const chunk of gen) {
            const data = JSON.stringify({
              id:      "chatcmpl-" + Date.now(),
              object:  "chat.completion.chunk",
              model:   modelName,
              choices: [{ delta: { content: chunk }, index: 0, finish_reason: null }],
            })
            controller.enqueue(new TextEncoder().encode(`data: ${data}\n\n`))
          }
          controller.enqueue(new TextEncoder().encode("data: [DONE]\n\n"))
        } catch (err) {
          controller.enqueue(new TextEncoder().encode(
            `data: ${JSON.stringify({ error: err.message })}\n\n`
          ))
        } finally {
          controller.close()
        }
      },
    })
    return new Response(stream, {
      headers: {
        "Content-Type":  "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection":    "keep-alive",
      },
    })
  }

  function ndjsonStream(gen) {
    let controller
    const stream = new ReadableStream({
      async start(c) {
        controller = c
        try {
          for await (const chunk of gen) {
            const line = JSON.stringify({ message: { role: "assistant", content: chunk }, done: false })
            controller.enqueue(new TextEncoder().encode(line + "\n"))
          }
          controller.enqueue(new TextEncoder().encode(JSON.stringify({ done: true }) + "\n"))
        } catch (err) {
          controller.enqueue(new TextEncoder().encode(
            JSON.stringify({ error: err.message, done: true }) + "\n"
          ))
        } finally {
          controller.close()
        }
      },
    })
    return new Response(stream, {
      headers: { "Content-Type": "application/x-ndjson" },
    })
  }

  // ── Route helpers ─────────────────────────────────────────────────────────

  function json(data, status = 200) {
    return new Response(JSON.stringify(data), {
      status,
      headers: { "Content-Type": "application/json" },
    })
  }

  function notFound() {
    return json({ error: "Not found" }, 404)
  }

  function methodNotAllowed() {
    return json({ error: "Method not allowed" }, 405)
  }

  // ── Server ────────────────────────────────────────────────────────────────

  return Bun.serve({
    port: engine._port || 8080,

    async fetch(req) {
      const url    = new URL(req.url)
      const path   = url.pathname
      const method = req.method

      // ── OpenAI: GET /v1/models ─────────────────────────────────────────────
      if (path === "/v1/models" && method === "GET") {
        return json({ object: "list", data: [{ id: modelName, object: "model", owned_by: "local" }] })
      }

      // ── OpenAI: POST /v1/chat/completions ─────────────────────────────────
      if (path === "/v1/chat/completions" && method === "POST") {
        const body = await req.json()
        const { messages, tools, stream = false, temperature, top_p, max_tokens, seed } = body
        const opts = {
          temperature: temperature ?? 0.7,
          topP:        top_p       ?? 0.9,
          maxTokens:   max_tokens  ?? 2048,
          seed,
          kvCache:     cache,
          tools,
        }

        console.log("[server] ── request ──────────────────────────")
        console.log("[server] tools:", JSON.stringify(tools ?? null, null, 2))
        console.log("[server] messages:", JSON.stringify(messages, null, 2))

        if (stream) {
          return sseStream(engine.generate(messages, opts))
        }

        let full = ""
        for await (const chunk of engine.generate(messages, opts)) full += chunk
        console.log("[server] ── response ─────────────────────────")
        console.log("[server]", full)
        return json({
          id:      "chatcmpl-" + Date.now(),
          object:  "chat.completion",
          model:   modelName,
          choices: [{
            index:         0,
            message:       { role: "assistant", content: full },
            finish_reason: "stop",
          }],
          usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
        })
      }

      // ── Ollama: GET /api/tags ──────────────────────────────────────────────
      if (path === "/api/tags" && method === "GET") {
        return json({
          models: [{
            name:        modelName,
            modified_at: new Date().toISOString(),
            size:        0,
          }],
        })
      }

      // ── Ollama: POST /api/chat ─────────────────────────────────────────────
      if (path === "/api/chat" && method === "POST") {
        const body = await req.json()
        const { messages, stream = true, options = {} } = body
        const opts = {
          temperature: options.temperature ?? 0.7,
          topP:        options.top_p       ?? 0.9,
          maxTokens:   options.num_predict ?? 2048,
          kvCache:     cache,
        }

        if (stream) {
          return ndjsonStream(engine.generate(messages, opts))
        }

        let full = ""
        for await (const chunk of engine.generate(messages, opts)) full += chunk
        return json({
          model:     modelName,
          message:   { role: "assistant", content: full },
          done:      true,
          done_reason: "stop",
        })
      }

      // ── Planner: GET /api/missions ────────────────────────────────────────
      if (path === "/api/missions") {
        if (method === "GET") {
          return json(planner._data.missions)
        }
        if (method === "POST") {
          const { title, description } = await req.json()
          return json(planner.createMission(title, description), 201)
        }
        return methodNotAllowed()
      }

      // ── Planner: PATCH /api/missions/:id ─────────────────────────────────
      const missionMatch = path.match(/^\/api\/missions\/([^/]+)$/)
      if (missionMatch) {
        if (method === "PATCH") {
          const patch = await req.json()
          try {
            return json(planner.updateMission(missionMatch[1], patch))
          } catch (e) {
            return json({ error: e.message }, 404)
          }
        }
        return methodNotAllowed()
      }

      // ── Planner: GET/POST /api/tasks ──────────────────────────────────────
      if (path === "/api/tasks") {
        if (method === "GET") {
          const missionId = url.searchParams.get("missionId")
          const tasks = missionId
            ? planner._data.tasks.filter(t => t.missionId === missionId)
            : planner._data.tasks
          return json(tasks)
        }
        if (method === "POST") {
          const { title, description, missionId, priority } = await req.json()
          return json(planner.createTask(title, description, { missionId, priority }), 201)
        }
        return methodNotAllowed()
      }

      // ── Planner: PATCH /api/tasks/:id ─────────────────────────────────────
      const taskMatch = path.match(/^\/api\/tasks\/([^/]+)$/)
      if (taskMatch) {
        if (method === "PATCH") {
          const patch = await req.json()
          try {
            return json(planner.updateTask(taskMatch[1], patch))
          } catch (e) {
            return json({ error: e.message }, 404)
          }
        }
        return methodNotAllowed()
      }

      // ── Planner: POST /api/feedback ───────────────────────────────────────
      if (path === "/api/feedback" && method === "POST") {
        const body = await req.json()
        return json(planner.addFeedback(body), 201)
      }

      // ── Planner: GET /api/plan ────────────────────────────────────────────
      if (path === "/api/plan" && method === "GET") {
        return json(planner.listActive())
      }

      // ── Memory: GET /api/memory ───────────────────────────────────────────
      if (path === "/api/memory") {
        if (method === "GET") {
          const q = url.searchParams.get("q")
          if (q) {
            return json(await memory.search(q))
          }
          return json(await memory.getRecent(10))
        }
        if (method === "DELETE") {
          await memory.clearAll()
          return json({ ok: true })
        }
        return methodNotAllowed()
      }

      return notFound()
    },

    error(err) {
      return new Response(JSON.stringify({ error: err.message }), {
        status:  500,
        headers: { "Content-Type": "application/json" },
      })
    },
  })
}
