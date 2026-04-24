# Fine-tuning Qwen3-VL for this board

Fine-tuning is separate from llama.cpp inference.

Do not train the GGUF files directly. GGUF is the deployment format used by llama.cpp. Train a LoRA or QLoRA adapter against the Hugging Face Qwen3-VL checkpoint, evaluate it, then merge and convert back to GGUF.

## Dataset shape

Use board captures and corrected annotations to produce JSONL examples:

```json
{
  "image": "data/raw/captures/capture_000001_color.jpg",
  "messages": [
    {
      "role": "user",
      "content": "Locate the left 5k knob, right 220 ohm knob, transistors, resistors, capacitors, and terminals. Return strict JSON boxes."
    },
    {
      "role": "assistant",
      "content": "{\"objects\":[{\"label\":\"left 5k knob\",\"bbox_norm_1000\":[210,300,390,520]}]}"
    }
  ]
}
```

## Recommended collection strategy

- Capture 100-300 images before first training.
- Vary light, board angle, camera height, and knob positions.
- Include near-misses and partial occlusions if the robot will see them.
- Keep a held-out validation set from a different capture session.

## Training strategy

- On the 12 GB Windows GPU, start with Qwen3-VL-4B LoRA if training locally.
- On the Ubuntu 22.04 server, use Qwen3-VL-8B QLoRA if the GPU has enough memory.
- Train adapters only first.
- Evaluate by label consistency and bounding-box IoU on held-out board images.

## Deployment strategy

1. Train adapter.
2. Test adapter with Transformers.
3. Merge adapter into base model if needed.
4. Convert merged checkpoint to GGUF using llama.cpp conversion tooling.
5. Quantize to Q4_K_M or Q5_K_M.
6. Update `configs/models.yaml`.

