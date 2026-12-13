# Dialogue Summarizer

Fine-tuning FLAN-T5-small to summarize two-person conversations, comparing full fine-tuning with parameter-efficient fine-tuning (LoRA).

## Overview

The project starts from `google/flan-t5-small` and fine-tunes it on the DialogSum dataset to produce short, abstractive summaries of dialogues. It answers four questions:

1. What can the original model already do without training?
2. What does the model need to learn from the data?
3. Does fine-tuning improve the summaries, and how much data is needed?
4. Can similar gains be obtained with fewer resources (LoRA)?

## Dataset

[DialogSum](https://huggingface.co/datasets/knkarthick/dialogsum) (`knkarthick/dialogsum`)

| Split      | Examples |
|------------|----------|
| Train      | 12,460   |
| Validation | 500      |
| Test       | 1,500    |

## Method

The original model is compared with two fine-tuned versions:

1. **Baseline:** FLAN-T5-small is evaluated as is, using an instruction prompt that asks for a summary.
2. **Full fine-tuning:** all model weights are updated. Training on 500, 2,000 and then all 12,460 examples shows the effect of data size.
3. **LoRA:** only small low-rank adapters on the attention layers are trained, while the base model stays frozen.

All systems are scored with ROUGE-1, ROUGE-2 and ROUGE-L, complemented by a small human evaluation (faithfulness, coverage, speakers, concision). Training uses early stopping on the validation loss, and checkpoints are saved to Google Drive so a run can resume after a Colab disconnection.

## Results

### Validation set (ROUGE-L)

| Run                     | Training examples | ROUGE-1 | ROUGE-2 | ROUGE-L |
|-------------------------|-------------------|---------|---------|---------|
| Baseline (no training)  | 0                 | 0.150   | 0.050   | 0.135   |
| Full fine-tuning        | 500               | 0.393   | 0.152   | 0.320   |
| Full fine-tuning        | 2,000             | 0.418   | 0.172   | 0.340   |
| Full fine-tuning        | 12,460            | 0.424   | 0.185   | 0.350   |
| LoRA                    | 12,460            | 0.399   | 0.166   | 0.326   |

### Test set

| System           | ROUGE-1 | ROUGE-2 | ROUGE-L |
|------------------|---------|---------|---------|
| Baseline         | 0.150   | 0.042   | 0.134   |
| Full fine-tuning | 0.398   | 0.156   | 0.320   |
| LoRA             | 0.378   | 0.141   | 0.305   |

ROUGE-L gain over the baseline: +0.186 for full fine-tuning and +0.171 for LoRA (95% confidence intervals exclude zero).

### Full fine-tuning vs LoRA

| Metric                | Full fine-tuning | LoRA           |
|-----------------------|------------------|----------------|
| Trainable parameters  | 76.96 M (100%)   | 0.69 M (0.89%) |
| Saved model size      | about 294 MB     | about 2.6 MB   |
| Peak GPU memory       | 6.7 GB           | 5.7 GB         |
| Training time         | about 1,015 s    | about 2,078 s  |
| ROUGE-L (validation)  | 0.350            | 0.326          |

LoRA recovers most of the improvement with a model file more than 100 times smaller, at a modest cost in ROUGE. Training was slower in this setup (Tesla T4).

### Key observations

- The baseline produces very short outputs (about 7 words versus about 21 in the references).
- Most of the gain comes from the first 500 examples; additional data gives smaller improvements.
- Performance drops as dialogues get longer.
- Fine-tuned models sometimes generate malformed speaker tags (for example `#Per1#`), especially with the n-gram repetition constraint.

## Repository Structure

```
dialogue_summarizer/
├── projet05_finetuning_dialogue_summarizer.ipynb
└── README.md
```

## Getting Started

### Google Colab

1. Open `projet05_finetuning_dialogue_summarizer.ipynb` in Google Colab.
2. Select a GPU runtime (Runtime > Change runtime type > T4 GPU).
3. Run the cells in order. The first cell mounts Google Drive to store checkpoints.

### Local setup

```bash
git clone https://github.com/Ayaa-ch/dialogue_summarizer.git
cd dialogue_summarizer
pip install torch transformers datasets evaluate rouge_score peft accelerate scikit-learn pandas matplotlib jupyter
jupyter notebook projet05_finetuning_dialogue_summarizer.ipynb
```

Remove or adapt the Google Drive cell when running outside Colab.

## Inference

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

path = "path/to/saved/model"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForSeq2SeqLM.from_pretrained(path)

dialogue = """#Person1#: I'd like to book an appointment with Dr. Brown.
#Person2#: He is free on Thursday at 10 a.m.
#Person1#: Thursday works for me."""

prompt = f"Summarize the following conversation.\n\n{dialogue}\n\nSummary:"
inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=512)
output = model.generate(**inputs, num_beams=4, max_new_tokens=100, no_repeat_ngram_size=3)
print(tok.decode(output[0], skip_special_tokens=True))
```

For a LoRA adapter, load the base model first and then attach the adapter with `PeftModel.from_pretrained`.

## Tech Stack

Python, PyTorch, Hugging Face Transformers, Datasets, PEFT, Evaluate (ROUGE), scikit-learn, pandas, matplotlib.

## Author

Ayaa-ch - [GitHub](https://github.com/Ayaa-ch)
