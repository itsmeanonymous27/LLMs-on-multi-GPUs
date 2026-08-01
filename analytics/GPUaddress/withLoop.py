import os, sys, torch, pandas as pd
from huggingface_hub import scan_cache_dir

script_path = os.path.abspath(__file__)
current_dir = os.path.dirname(script_path)
analytics_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(analytics_dir)

if project_root not in sys.path:
    sys.path.insert(0,project_root)

from models.loader import load_model
from va_to_pa import virtual_to_physical
from models.registry import MODELS
from models.clean_model_from_disk import clean_model_from_disk

results = []

for [model_acronym,model_name] in MODELS.items():

    print("="*100)
    print(model_name)
    print("="*100)

    try:
        
        model, tokenizer, config = load_model("gpt2")

        warmup_prompt = "Assume the persona of an expert, highly capable AI assistant. Before answering my questions, take a moment to understand the context, reason step-by-step to evaluate different angles, and check for consistency. Always be clear, concise, and direct. Let me know if a question requires more specific information."

        inputs = tokenizer(warmup_prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            eos_token_id=None,
        )


        input_prompt = "Describe about yourself"
        inputs = tokenizer(input_prompt, return_tensors="pt").to(model.device)
        input_ids = inputs.input_ids
        past_key_values = None

        key_address_v = []
        value_address_v = []
        key_address_hex = []
        value_address_hex = []

        for step in range(256):
            with torch.no_grad():
                model_inputs = input_ids if step == 0 else next_token.unsqueeze(-1)
                outputs = model(
                    model_inputs,
                    past_key_values=past_key_values,
                    use_cache=True
                )

            past_key_values = outputs.past_key_values
            next_token = torch.argmax(outputs.logits[:,-1,:],dim=-1)
            input_ids = torch.cat([input_ids,next_token.unsqueeze(-1)],dim=1)

            layer0 = past_key_values.layers[0]
            
            k = layer0.keys
            v = layer0.values
            key_address_v.append(k.data_ptr())
            value_address_v.append(v.data_ptr())
            key_address_hex.append(hex(key_address_v[-1]))
            value_address_hex.append(hex(value_address_v[-1]))

        addresses = {'Model' : model_name, 'key_addresses_hex' : key_address_hex, 'key_addresses_v' : key_address_v,'value_addresses_hex' : value_address_hex, 'value_addresses_v' : value_address_v,}
        
        results.append(addresses)

    finally:
            print(f"\n--- Cleaning up files and memory for {model_name} ---")
            
            if 'model' in locals(): 
                del model
            if 'tokenizer' in locals(): 
                del tokenizer
            torch.cuda.empty_cache()
            print("GPU Memory cleared.")
            clean_model_from_disk(model_name,project_root)

df = pd.DataFrame(results)
output_dir = os.path.join(current_dir, "results")
output_file = os.path.join(output_dir, "gpuaddressesloop.csv")
os.makedirs(output_dir, exist_ok=True)
df.to_csv(output_file, index=False)
print(f"Successfully saved results to: {output_file}")
