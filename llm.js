import { parseArgs } from "util"
import os from "os"
import { InferenceEngine } from "./src/inference/engine.js"
import { KVCache }         from "./src/cache/kv-cache.js"
import { Memory }          from "./src/memory/memory.js"
import { Planner }         from "./src/planner/planner.js"
import { createServer }    from "./src/api/server.js"
import { startREPL }       from "./src/repl/repl.js"

// ─── ANSI palette ─────────────────────────────────────────────────────────────

const c = {
  reset:  "\x1b[0m",
  bright: "\x1b[1m",
  cyan:   "\x1b[36m",
  green:  "\x1b[32m",
  yellow: "\x1b[33m",
  gray:   "\x1b[90m",
  red:    "\x1b[31m",
}

// ─── CLI args ─────────────────────────────────────────────────────────────────

function printHelp() {
  console.log(`
${c.cyan}Local LLM Server — Bun FFI + llama.cpp${c.reset}

${c.yellow}Usage:${c.reset}
  bun llm.js [options]

${c.yellow}Options:${c.reset}
  --model <path>       Path to GGUF model file (or MODEL_PATH env var)
  --gpu-layers <n>     GPU offload layers (default: 0)
  --ctx <n>            Context window size (default: 4096)
  --threads <n>        CPU threads (default: half of CPU cores)
  --port <n>           HTTP server port (default: 8080)
  --server             Start HTTP server only (no REPL)
  --no-server          Start REPL only (no HTTP server)
  --help               Show this help

${c.yellow}Environment:${c.reset}
  MODEL_PATH           Path to GGUF model file
  LLAMA_SHIM_PATH      Path to llama_shim.dylib (default: lib/llama_shim.dylib)

${c.yellow}Examples:${c.reset}
  bun llm.js --model ~/models/mistral-7b.gguf --gpu-layers 32
  bun llm.js --model ~/models/llama3.gguf --port 11434 --server
  bun llm.js --model ~/models/phi3.gguf --no-server
`)
}

const { values } = parseArgs({
  args: process.argv.slice(2),
  options: {
    model:        { type: "string"  },
    "gpu-layers": { type: "string"  },
    ctx:          { type: "string"  },
    threads:      { type: "string"  },
    port:         { type: "string"  },
    server:       { type: "boolean", default: false },
    "no-server":  { type: "boolean", default: false },
    verbose:      { type: "boolean", default: false },
    help:         { type: "boolean", default: false },
  },
  strict: false,
  allowPositionals: true,
})

if (values.help) {
  printHelp()
  process.exit(0)
}

const modelPath  = values.model       || process.env.MODEL_PATH
const nGpuLayers = parseInt(values["gpu-layers"] ?? "0",   10)
const nCtx       = parseInt(values.ctx            ?? "4096", 10)
const nThreads   = parseInt(values.threads        ?? String(Math.max(1, Math.floor(os.cpus().length / 2))), 10)
const port       = parseInt(values.port           ?? "8080", 10)
const serverOnly = values["server"]    === true
const noServer   = values["no-server"] === true

// ─── Banner ───────────────────────────────────────────────────────────────────

function printBanner() {
  const model = modelPath ? modelPath.split("/").pop() : "(none)"
  console.log(`
${c.cyan}╔══════════════════════════════════════════════════╗
║   Local LLM Server — Bun FFI + llama.cpp          ║
╠══════════════════════════════════════════════════╣
║  Model      : ${model.padEnd(34)}║
║  Port       : ${String(port).padEnd(34)}║
║  GPU Layers : ${String(nGpuLayers).padEnd(34)}║
║  Context    : ${String(nCtx).padEnd(34)}║
║  Threads    : ${String(nThreads).padEnd(34)}║
╚══════════════════════════════════════════════════╝${c.reset}
`)
}

// ─── Main ─────────────────────────────────────────────────────────────────────

async function main() {
  printBanner()

  if (!modelPath) {
    console.error(`${c.red}Error: --model <path> or MODEL_PATH env var is required.${c.reset}`)
    printHelp()
    process.exit(1)
  }

  // Bootstrap shared services
  const memory  = new Memory()
  const planner = new Planner()
  await Promise.all([memory.load(), planner.load()])
  console.log(`${c.green}✓${c.reset} Memory and planner loaded`)

  const cache = new KVCache({ maxEntries: 4 })

  // Build engine
  const engine = new InferenceEngine({ modelPath, nGpuLayers, nCtx, nThreads })
  engine._port = port  // let server.js pick it up

  if (values.verbose) engine.llama.setVerbose(true)

  console.log(`${c.gray}Loading model…${c.reset}`)
  await engine.load()
  console.log(`${c.green}✓${c.reset} Model loaded\n`)

  // Graceful shutdown
  const shutdown = async (sig) => {
    console.log(`\n${c.yellow}${sig} received — shutting down…${c.reset}`)
    engine.unload()
    process.exit(0)
  }
  process.on("SIGINT",  () => shutdown("SIGINT"))
  process.on("SIGTERM", () => shutdown("SIGTERM"))

  // Start HTTP server
  if (!noServer) {
    const server = createServer(engine, memory, planner, cache)
    console.log(`${c.cyan}HTTP server listening on http://localhost:${server.port}${c.reset}`)
    console.log(`${c.gray}  OpenAI : POST /v1/chat/completions${c.reset}`)
    console.log(`${c.gray}  Ollama : POST /api/chat${c.reset}`)
    console.log()
  }

  // Start REPL
  if (!serverOnly) {
    await startREPL(engine, memory, planner, cache, {
      temperature: 0.7,
      topP:        0.9,
      maxTokens:   2048,
    })
  }
}

main().catch(err => {
  console.error(`${c.red}Fatal: ${err.message}${c.reset}`)
  process.exit(1)
})
