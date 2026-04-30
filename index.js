/**
 * Local LLM Coding Agent
 *
 * A coding agent powered by Bun.js that connects to local LLMs
 * Supports Ollama, llama.cpp, LM Studio, and other OpenAI-compatible APIs
 */

import readline from "readline"

// ANSI color codes for syntax highlighting
const colors = {
  reset: "\x1b[0m",
  bright: "\x1b[1m",
  dim: "\x1b[2m",
  red: "\x1b[31m",
  green: "\x1b[32m",
  yellow: "\x1b[33m",
  blue: "\x1b[34m",
  magenta: "\x1b[35m",
  cyan: "\x1b[36m",
  gray: "\x1b[90m",
}

// Default system prompt
const DEFAULT_SYSTEM_PROMPT = `You are an expert coding assistant helping a developer write code.
You provide clear, concise, and idiomatic code solutions. When explaining code, use comments to clarify complex logic.
Prefer modern JavaScript/TypeScript solutions unless another language is requested.`

// Parse command line arguments
function parseArgs() {
  const args = process.argv.slice(2)
  const result = { prompt: undefined, url: undefined, model: "qwen2.5-coder", interactive: true }

  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--prompt" || args[i] === "-p") {
      result.prompt = args[++i]
    } else if (args[i] === "--url" || args[i] === "-u") {
      result.url = args[++i]
    } else if (args[i] === "--model" || args[i] === "-m") {
      result.model = args[++i]
    } else if (args[i] === "--help" || args[i] === "-h") {
      printHelp()
      process.exit(0)
    } else if (args[i] === "--non-interactive") {
      result.interactive = false
    } else if (args[i].startsWith("--")) {
      // Unknown flag
      console.error(`${colors.red}Unknown flag: ${args[i]}${colors.reset}`)
      printHelp()
      process.exit(1)
    } else if (!result.prompt) {
      result.prompt = args[i]
    }
  }

  return result
}

function printHelp() {
  console.log(`
${colors.cyan}Local LLM Coding Agent${colors.reset}
${colors.gray}A coding agent powered by Bun.js${colors.reset}

${colors.yellow}Usage:${colors.reset}
  bun run start [options]

${colors.yellow}Options:${colors.reset}
  -p, --prompt <text>     Send a single prompt and exit
  -u, --url <url>         LLM API URL (default: http://localhost:11434)
  -m, --model <name>     Model name (default: codellama)
  --non-interactive      Non-interactive mode (for piping)
  -h, --help           Show this help message

${colors.yellow}Environment Variables:${colors.reset}
  LLM_URL                LLM API URL
  LLM_MODEL              Model name

${colors.yellow}Examples:${colors.reset}
  bun run start
  bun run start -- --prompt "Hello!"
  bun run start -- --url http://localhost:11434 --model llama2
  `)
}

// Create HTTP client for LLM API
async function createChatCompletion(config, messages, onChunk) {
  const request = {
    model: config.model,
    messages,
    temperature: config.temperature,
    max_tokens: config.maxTokens,
    stream: !!onChunk,
  }

  const response = await fetch(`${config.url}/api/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(request),
  })

  if (!response.ok) {
    const error = await response.text()
    throw new Error(`API error: ${response.status} ${error}`)
  }

  if (onChunk && response.body) {
    // Streaming mode
    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let fullResponse = ""
    let buffer = ""

    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split("\n")
      buffer = lines.pop() || ""

      for (const line of lines) {
        if (!line.trim()) continue
        try {
          const data = JSON.parse(line)
          if (data.message?.content) {
            const chunk = data.message.content
            fullResponse += chunk
            onChunk(chunk)
          }
        } catch {
          // Skip invalid JSON
        }
      }
    }

    return fullResponse
  } else {
    // Non-streaming mode
    const data = await response.json()
    return data.message?.content || ""
  }
}

// Syntax highlight code blocks
function highlightCode(text) {
  // Simple syntax highlighting for common patterns
  return text
    // Comments
    .replace(/(\/\/.*$)/gm, `${colors.gray}$1${colors.reset}`)
    .replace(/(\/\*[\s\S]*?\*\/)/g, `${colors.gray}$1${colors.reset}`)
    // Keywords
    .replace(/\b(const|let|var|function|class|import|export|from|return|if|else|for|while|async|await)\b/g,
      `${colors.blue}$1${colors.reset}`)
    // Strings
    .replace(/(['"`])(?:(?!\1)[^\\]|\\.)*\1/g,
      `${colors.green}$&${colors.reset}`)
    // Numbers
    .replace(/\b(\d+)\b/g,
      `${colors.magenta}$1${colors.reset}`)
    // Functions
    .replace(/\b([a-zA-Z_]\w*)\s*\(/g,
      `${colors.cyan}$1${colors.reset}`)
}

// Interactive REPL
async function startREPL(config) {
  const messages = [
    { role: "system", content: DEFAULT_SYSTEM_PROMPT },
  ]

  console.log(`
${colors.cyan}╔══════════════════════════════════════════╗
║   Local LLM Coding Agent (Bun.js)           ║
║   Model: ${config.model.padEnd(28)}║
║   API:  ${config.url.padEnd(28)}║
╚══════════════════════════════════════════╝
${colors.reset}
${colors.gray}Type your prompts or 'quit' to exit${colors.reset}
`)

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  })

  const prompt = () => {
    rl.question(`${colors.green}> ${colors.reset}`, async (input) => {
      const trimmed = input.trim()

      if (trimmed.toLowerCase() === "quit" || trimmed.toLowerCase() === "exit") {
        console.log(`${colors.cyan}Goodbye!${colors.reset}`)
        rl.close()
        return
      }

      if (!trimmed) {
        prompt()
        return
      }

      messages.push({ role: "user", content: trimmed })

      console.log(`${colors.cyan}Assistant:${colors.reset} `)

      try {
        const response = await createChatCompletion(config, messages, (chunk) => {
          process.stdout.write(highlightCode(chunk))
        })

        console.log() // Newline after streaming
        messages.push({ role: "assistant", content: response })

        // Keep history manageable
        if (messages.length > 20) {
          messages.splice(1, messages.length - 20)
        }
      } catch (error) {
        console.error(`${colors.red}Error: ${error}${colors.reset}`)
      }

      prompt()
    })
  }

  prompt()
}

// Single prompt mode
async function runSinglePrompt(config, promptText) {
  const messages = [
    { role: "system", content: DEFAULT_SYSTEM_PROMPT },
    { role: "user", content: promptText },
  ]

  try {
    const response = await createChatCompletion(config, messages, (chunk) => {
      process.stdout.write(highlightCode(chunk))
    })
    console.log()
  } catch (error) {
    console.error(`${colors.red}Error: ${error}${colors.reset}`)
    process.exit(1)
  }
}

// Main entry point
async function main() {
  const args = parseArgs()

  // Load configuration
  const config = {
    url: args.url || process.env.LLM_URL || "http://localhost:11434",
    model: args.model || process.env.LLM_MODEL || "qwen2.5-coder",
    temperature: 0.7,
    maxTokens: 4096,
  }

  // Test connection
  try {
    console.log(`${colors.gray}Connecting to ${config.url}...${colors.reset}`)

    const testResponse = await fetch(`${config.url}/api/tags`, {
      method: "GET",
    })

    if (!testResponse.ok) {
      throw new Error(`API not responding: ${testResponse.status}`)
    }

    // Get model from /api/tags endpoint (Ollama)
    const models = await testResponse.json()
    const modelList = models.models || []
    const modelNames = modelList.map((m) => m.name).join(", ") || "none"

    if (modelNames === "none") {
      console.log(`${colors.yellow}⚠ No models found. Pull a model first:${colors.reset}`)
      console.log(`${colors.gray}  ollama pull codellama${colors.reset}`)
    } else {
      console.log(`${colors.green}✓ Connected. Available models: ${modelNames}${colors.reset}`)
    }

    // Check if requested model is available
    const modelAvailable = modelList.some((m) => m.name === config.model)
    if (!modelAvailable && modelNames !== "none") {
      console.log(`${colors.yellow}⚠ Model '${config.model}' not found. Available: ${modelNames}${colors.reset}`)
      console.log(`${colors.gray}Use --model to select an available model${colors.reset}`)
    }
  } catch (error) {
    console.error(`${colors.red}Failed to connect to LLM API:${colors.reset}`)
    console.error(`${colors.red}Make sure Ollama or your LLM server is running at ${config.url}${colors.reset}`)
    console.error(`${colors.gray}Error: ${error}${colors.reset}`)
    process.exit(1)
  }

  // Run in appropriate mode
  if (args.prompt) {
    await runSinglePrompt(config, args.prompt)
  } else {
    await startREPL(config)
  }
}

main()
