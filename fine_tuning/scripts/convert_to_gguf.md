# Convert fine-tuned Qwen3-VL back to GGUF

The exact command depends on the llama.cpp version and Qwen3-VL converter support available when you train.

The intended flow is:

```bash
python fine_tuning/scripts/merge_adapter.py \
  --base-model Qwen/Qwen3-VL-8B-Instruct \
  --adapter fine_tuning/outputs/qwen3vl_8b_qlora \
  --output fine_tuning/outputs/qwen3vl_8b_merged

python .tools/llama.cpp/convert_hf_to_gguf.py \
  fine_tuning/outputs/qwen3vl_8b_merged \
  --outfile models/gguf/Qwen3VL-8B-Instruct-finetuned-F16.gguf

.tools/llama.cpp/build/bin/llama-quantize \
  models/gguf/Qwen3VL-8B-Instruct-finetuned-F16.gguf \
  models/gguf/Qwen3VL-8B-Instruct-finetuned-Q4_K_M.gguf \
  Q4_K_M
```

Keep the vision projector compatible with the base Qwen3-VL family unless your training stack explicitly changes it.
