# CELL-1

CELL-1 is the first experimental language model released under the CELL project. It is based on GPT-2 and trained using LoRA on Simple English Wikipedia.

## Model Information

| Property | Value |
|---|---|
| Base Model | GPT-2 |
| Architecture | GPT-2 |
| Training Method | LoRA |
| LoRA Rank | 8 |
| LoRA Alpha | 16 |
| Trainable Parameters | 811,008 |
| Context Length | 1024 tokens |

## Training

- Dataset: Simple English Wikipedia
- Training Chunks: 33
- Optimizer Updates: 9,025
- GPU: NVIDIA Tesla T4
- Platform: Google Colab

## Evaluation

Evaluated against the original GPT-2 using WikiText-2.

| Metric | GPT-2 | CELL-1 |
|---|---:|---:|
| Loss | 3.3680 | 3.4223 |
| Perplexity | 29.02 | 30.64 |

CELL-1 is an experimental release and did not outperform GPT-2 in this evaluation.

## Usage

Install dependencies:

```bash
pip install torch transformers peft safetensors
````

Load the model:

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_PATH = "./CELL-1"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

base_model = AutoModelForCausalLM.from_pretrained(
    "openai-community/gpt2"
)

model = PeftModel.from_pretrained(
    base_model,
    MODEL_PATH
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()
```

### Limitations

* Experimental model.

* May generate repetitive text.

* May produce inaccurate information.

* Not instruction-tuned.

### License

See the repository license and individual model and dataset licensing terms.

### Credits
