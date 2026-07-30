import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # change to your model
SECONDARY_MODEL_NAME = "meta-llama/Llama-3.1-8B"  # change to your secondary model
TERTIARY_MODEL_NAME = "Qwen/Qwen2.5-7B"  # change to your tertiary model
SMALLER_MODEL_NAME = "HuggingFaceTB/SmolLM-135M"  # change to your smaller model
DEVICE = "cuda"
PROMPT = "Explain about LLMs in simple terms."

# Load model
tokenizer = AutoTokenizer.from_pretrained(SMALLER_MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    SMALLER_MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

# Tokenize input
inputs = tokenizer(PROMPT, return_tensors="pt").to(DEVICE)

# Model config details
config = model.config
num_layers = config.num_hidden_layers
num_heads = config.num_attention_heads
num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
hidden_size = config.hidden_size
head_dim = hidden_size // num_heads

with torch.no_grad():
    outputs = model(**inputs, use_cache=True)

kv_history = []
token_steps = []

past_key_values = outputs.past_key_values
input_ids = inputs.input_ids[:, -1:]

for step in range(100):  # generate 100 tokens
    

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=True
        )
        
    token_steps.append(seq_len)


    # Update cache
    past_key_values = outputs.past_key_values
    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1)
    input_ids = next_token.unsqueeze(0)

    seq_len += 1

    # kv_breakdown(past_key_values)
    token_text = tokenizer.decode(next_token)
    print("Next token:", token_text)
    layer0 = past_key_values.layers[0]

    k = layer0.keys
    v = layer0.values

    print(f"Token {step}")
    print("Pointer:", hex(k.data_ptr()))
    print("Shape:", k.shape)

    print("K shape:", k.shape)
    print("V shape:", v.shape)
    print("Seq len:", k.shape[2])
    print("Memory (MB):", (k.numel() + v.numel()) * k.element_size() / (1024**2))

    print("K pointer:", hex(k.data_ptr()))
    print("V pointer:", hex(v.data_ptr()))


    print(f"\nToken {step + 1}:")