# coding-agent

To install dependencies:

```bash
bun install
```

# silent (default)
```sh
bun index.js --model ~/models/qwen2.5-coder-7b-q4_k_m.gguf --gpu-layers 99
```

# with llama.cpp logs
```sh
bun index.js --model ~/models/qwen2.5-coder-7b-q4_k_m.gguf --gpu-layers 99 --verbose
```