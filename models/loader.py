import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig
)

from models.registry import MODELS


def load_model(model_name, device="cuda:0", dtype=torch.float16):

    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")

    model_id = MODELS[model_name]

    print(f"Loading {model_name}...")
    print(f"HuggingFace ID: {model_id}")

    config = AutoConfig.from_pretrained(
        model_id,
        trust_remote_code=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        trust_remote_code=True
    )

    model.to(device)
    model.eval()

    print(f"{model_name} loaded successfully!\n")

    return model, tokenizer, config