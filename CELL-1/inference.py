import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


def load_model(model_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    base_model = AutoModelForCausalLM.from_pretrained(
        "openai-community/gpt2"
    )

    model = PeftModel.from_pretrained(
        base_model,
        model_path
    )

    model.to(device)
    model.eval()

    return model, tokenizer, device


def generate(model, tokenizer, device, prompt, max_tokens=100):
    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )


def main():
    parser = argparse.ArgumentParser(description="CELL-1 text generation")

    parser.add_argument("--model", default="./CELL-1")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=100)

    args = parser.parse_args()

    print("Loading CELL-1...")

    model, tokenizer, device = load_model(args.model)

    print(f"Device: {device}")
    print("\nGenerating...\n")

    result = generate(
        model,
        tokenizer,
        device,
        args.prompt,
        args.max_tokens
    )

    print(result)


if __name__ == "__main__":
    main()
