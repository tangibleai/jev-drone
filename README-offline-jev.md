# Offline Jev

### Quickstart

To run the demo using qwen3-1.7b:

1. Back up ~/code/hobs/llama.cpp/llama-swap.yaml
2. Add the qwen3-1.7b and qwen3-4b-instruct entries to ~/code/hobs/llama.cpp/llama-swap.yaml and the non-exclusive judges group
3. `systemctl --user restart llama-multi-models`
4. `systenctl --user restart llama-swap`
5. `browse localhost:8080/v1/models`


### Download models and monitory progress
```bash
ssh -t taco-remote tmux attach -t drone-judges-download
```

### Models:

┌─────────────────────────────────────────┬────────┬─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                  model                  │  size  │                                               why                                               │
├─────────────────────────────────────────┼────────┼─────────────────────────────────────────────────────────────────────────────────────────────────┤
│ Qwen3-1.7B Q4_K_M (unsloth)             │ 1.1 GB │ about half the active compute of qwen3-coder-30b. This is the one likely to actually be faster. │
├─────────────────────────────────────────┼────────┼─────────────────────────────────────────────────────────────────────────────────────────────────┤
│ Qwen3-4B-Instruct-2507 Q4_K_M (unsloth) │ 2.5 GB │ no reasoning mode, smarter. A quality fallback.                                                 │
└─────────────────────────────────────────┴────────┴─────────────────────────────────────────────────────────────────────────────────────────────────┘

A 4B model isn't automatically faster than qwen3-coder-30b. Each judgment produces a single token, so the time is almost all spent reading the prompt. That cost tracks active parameters, and qwen3-coder-30b only uses about 3.3B of its 30B at a time. The 4B might be about the same speed. The 1.7B should be noticeably faster but may judge less well. Once both are on disk, a quick timing comparison of the three will settle it.

groups:
  judges:
    swap: false
    exclusive: false
    members: ["qwen3-1.7b", "qwen3-4b-instruct"]
models:
  "qwen3-1.7b":
    cmd: |
      ${llama_bin} --port ${PORT} --model ${models}/Qwen3-1.7B-Q4_K_M.gguf
      ${common_args} --ctx-size 8192 --parallel 3 --cache-reuse 256
  "qwen3-4b-instruct":
    cmd: |
      ${llama_bin} --port ${PORT} --model ${models}/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
      ${common_args} --ctx-size 8192 --parallel 3 --cache-reuse 256

--parallel 3 lets the three questions in each judgment run at the same time. Want me to add these entries and restart llama-swap once the downloads finish?

