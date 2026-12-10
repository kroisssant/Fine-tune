# Function calling finetune (Llama-3.2-3B)

LoRA finetune of Llama-3.2-3B-Instruct that teaches the model to answer with a structured tool call when one of the given functions fits, and in plain text when none does.

Everything is in one notebook, `tunning.ipynb`, run on a single GPU in Google Colab.

## What it does

1. **Data.** 11,000 rows sampled from [glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2), split into 10,000 for training and 1,000 held out. The raw Glaive text is parsed into clean chat messages.
2. **New tokens.** `<tool_call>`, `</tool_call>`, `<tool_response>` and `</tool_response>` are added to the tokenizer, so a call is marked by single tokens. A sample call takes 28 tokens instead of 33 (15% fewer).
3. **Training.** LoRA (rank 16, alpha 32) on all attention and feed-forward projections, with the embedding and output layers trained in full so the new tokens are learned. Loss is computed only on the assistant's turns. One epoch, bf16, 8-bit paged AdamW, gradient checkpointing.
4. **Merge.** The adapter is merged into the base model and saved.
5. **Evaluation.** The base model and the finetuned model are scored on the same 200 held-out conversations.

## Results

200 held-out examples: 92 should produce a call, 108 should not.

| Metric | Base model | Finetuned |
|---|---|---|
| Function name accuracy | 0% | **92.4%** |
| Argument exact match | 0% | **91.3%** |
| Valid JSON in the call | 0% | **95.7%** |
| Missed calls (false negatives) | 100% | 4.3% |
| Calls when none was needed (false positives) | 0% | 9.3% |

The base model scores 0% because it never learned this call format. The main remaining weakness is false positives: the finetuned model sometimes calls a function when it should answer in text.

## Run it

Open `tunning.ipynb` in Colab (or any machine with a CUDA GPU with enough memory for a 3B model in bf16) and run the cells in order. The first cell installs the dependencies: `transformers`, `peft`, `accelerate`, `bitsandbytes`, `datasets`, `pandas`, `matplotlib`.

## Stack

Python, PyTorch, Hugging Face Transformers, PEFT (LoRA), Datasets, pandas, matplotlib.
