# Colab Notebook Workflow

These notebooks are intended to be copied or uploaded to Google Colab.

Recommended order:

1. `00_prepare_dataset_for_colab.ipynb`
   - Upload or mount your repo/data.
   - Check `train.jsonl`, `val.jsonl`, and `test.jsonl`.
   - Preview labeled examples.

2. `01_qwen3vl_qlora_train_colab.ipynb`
   - Install the training stack.
   - Load Qwen3-VL in 4-bit.
   - Train a LoRA/QLoRA adapter on the board dataset.
   - Save the adapter.

3. `02_test_adapter_and_export.ipynb`
   - Load the trained adapter.
   - Run test-image inference.
   - Save predictions.
   - Package the adapter for download.

For the current tiny dataset, keep the first run as a smoke test:

- `max_steps`: 10-30
- `batch_size`: 1
- Start with `Qwen/Qwen3-VL-4B-Instruct`
- Try `Qwen/Qwen3-VL-8B-Instruct` only after the 4B notebook works

