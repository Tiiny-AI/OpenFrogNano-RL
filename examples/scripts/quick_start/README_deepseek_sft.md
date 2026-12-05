# DeepSeek 128K SFT with CP4

This recipe combines:

- `Deepseek-V4/train.jsonl`, the math/general SFT corpus;
- `DeepSeek-v4-Pro-Agent/*.jsonl`, raw Teich agent sessions.

The converter renders each sample with the target model tokenizer. If a session
is longer than 128K tokens, it removes the oldest complete assistant/tool
rounds until the retained conversation fits. It never cuts through thinking,
tool calls, tool results, or individual message text.

## Prepare and train

Activate the Molt environment and provide the target model and source paths.
Set `PYTHON_BIN` when the active shell may resolve `python3` from another
Conda environment:

```bash
PYTHON_BIN=/path/to/molt/bin/python \
MODEL_PATH=/path/to/Qwen3.5-9B \
MATH_DATASET=/path/to/Deepseek-V4/train.jsonl \
AGENT_DATASET_DIR=/path/to/DeepSeek-v4-Pro-Agent \
bash examples/scripts/quick_start/sft_deepseek_128k.sh
```

The launcher first creates a reusable normalized JSONL dataset. The output
contains `messages`, `images`, and length metadata. Delete `PREPARED_DATASET` or
choose a new path after changing the model, tokenizer chat template, thinking
setting, or `MAX_LEN`.

The default eight-GPU topology is:

```text
TP=1, CP=4, EP=1, DP=2, micro batch=1, global batch=16, sequence length=131072
```

Override the main resource knobs with environment variables:

```bash
MAX_LEN=131072 \
CP_SIZE=4 \
TP_SIZE=1 \
MICRO_BATCH_SIZE=1 \
TRAIN_BATCH_SIZE=16 \
bash examples/scripts/quick_start/sft_deepseek_128k.sh
```

The launcher uses full activation checkpointing, BF16 parameters, BF16 master
parameters by default, and SDPA attention. Set `MASTER_PARAM_DTYPE=fp32` or
`FSDP_ATTN_IMPLEMENTATION` explicitly when the target model recipe requires it.
Packing stays disabled because the data contains tool-aware and potentially
multimodal conversations.

## Agent trace conversion

Raw agent events are converted as follows:

- `developer` becomes the initial `system` message;
- `user` remains `user`;
- assistant thinking is stored as `reasoning_content`;
- assistant tool calls become structured `tool_calls`;
- `toolResult` becomes a `tool` message matched by `tool_call_id`;
- base64 images are retained in the message and row `images` list.

An assistant message and all following tool results form one atomic agent
round. Trimming removes only the oldest complete rounds, preserving the final
assistant delivery whenever the protected prefix plus that delivery can fit.
The strict SFT flag makes the trainer fail if the tokenizer/template used at
training time disagrees with the converter and produces a row above 131072.

To remove every sample containing an image instead of altering its content, use
a fresh prepared-dataset path:

```bash
FILTER_IMAGES=1 \
PREPARED_DATASET=/path/to/deepseek-v4-sft-128k/train-no-images.jsonl \
MODEL_PATH=/path/to/model \
MATH_DATASET=/path/to/Deepseek-V4/train.jsonl \
AGENT_DATASET_DIR=/path/to/DeepSeek-v4-Pro-Agent \
bash examples/scripts/quick_start/sft_deepseek_128k.sh
```

For a text-only target model, remove image content during conversion and omit
`--data.image_key` from the training command:

```bash
DROP_IMAGES=1 \
MODEL_PATH=/path/to/text-model \
MATH_DATASET=/path/to/Deepseek-V4/train.jsonl \
AGENT_DATASET_DIR=/path/to/DeepSeek-v4-Pro-Agent \
bash examples/scripts/quick_start/sft_deepseek_128k.sh
```

The ten sessions containing images are otherwise supported by the existing Molt
VLM processor path. A structurally unfit sample whose protected prefix and
final unremovable round alone exceed 128K is reported as an error; deleting
whole rounds cannot make such a sample valid without splitting message text.

## Standalone conversion

```bash
python3 examples/python/utils/prepare_deepseek_sft.py \
  --math-dataset /path/to/Deepseek-V4/train.jsonl \
  --agent-dir /path/to/DeepSeek-v4-Pro-Agent \
  --tokenizer /path/to/target-model \
  --output /path/to/deepseek-v4-sft-128k/train.jsonl \
  --max-length 131072
```

The converter prints JSON statistics including the number of rows from each
source, trimmed rows, removed rounds, image rows, and the largest final token
length. The length check uses the target tokenizer/chat template, not the source
producer's `usage.totalTokens` metadata.
