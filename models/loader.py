import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig
)


def load_model(model_name, device="cuda:0", dtype=torch.float16):

    model_id = model_name

    print(f"Loading {model_name}...")
    print(f"HuggingFace ID: {model_id}")

    config = AutoConfig.from_pretrained(
        model_id
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=device
    )

    model.eval()

    print(f"{model_name} loaded successfully!\n")
    print(model.device)

    return model, tokenizer, config