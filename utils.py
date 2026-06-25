from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer, AutoModelForCausalLM
import torch
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

def printk(k):
    for i in range(k[0][0].shape[0]):
        print("\nKey for token", i+1, "is: ")
        print(k[0][0][i])

    print("\n\n\n")

def printv(v):
    for i in range(v[0][0].shape[0]):
        print("\nValue for token", i+1, "is: ")
        print(v[0][0][i])

    print("\n\n\n")

def printq(q):
    for i in range(q[0][0].shape[0]):
        print("\nQuery for token", i+1, "is: ")
        print(q[0][0][i])

    print("\n\n\n")

def getkv(model, input_ids):
    with torch.no_grad():
        outputs = model(
            input_ids,
            use_cache=True
        )

    layer0 = outputs.past_key_values.layers[0]
    k = layer0.keys
    v = layer0.values

    return k , v

def printattn(attn):
    for i in range(attn[0][0].shape[0]):
        print("\nAttention for token", i+1, "is: ")
        print(attn[0][0][i])

    print("\n\n\n")

def generate_tokens(model, input_ids, max_tokens_to_generate, tokenizer, temperature=0.7, top_p=0.9):
    model.eval()

    generated_tokens = input_ids

    past_key_values = None

    eos_token_id = tokenizer.eos_token_id

    with torch.no_grad():
        for i in range(max_tokens_to_generate):
            if i == 0:
                outputs = model(generated_tokens, use_cache=True)
            else:
                outputs = model(
                    generated_tokens[:, -1:], 
                    past_key_values=past_key_values, 
                    use_cache=True
                )

            past_key_values = outputs.past_key_values

            next_token_logits = outputs.logits[:, -1, :]
            
            if temperature > 0:
                next_token_logits = next_token_logits / temperature
                
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = -float('Inf')

                provs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(provs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            generated_tokens = torch.cat([generated_tokens, next_token], dim=1)

            if(next_token.item() == eos_token_id):
                break
            # probs = torch.softmax(next_token_logits, dim=-1)

            # next_token = torch.multinomial(
            #     probs,
            #     num_samples=1
            # )

            # next_token = torch.argmax(
            #     next_token_logits,
            #     dim=-1,
            #     keepdim=True
            # )

    return generated_tokens

def cosinesimlarity(a, b):
    return F.cosine_similarity(a, b, dim=-1)

def KVaftergeneration(model, input_ids, max_tokens_to_generate, tokenizer, temperature=0.7, top_p=0.9, past_key_values=None):
    model.eval()

    device = next(model.parameters()).device

    input_ids = input_ids.to(device)
    generated_tokens = input_ids

    # past_key_values = None

    eos_token_id = tokenizer.eos_token_id

    with torch.no_grad():
        for i in range(max_tokens_to_generate):

            if i == 0:
                if past_key_values is not None:
                    outputs = model(
                        generated_tokens[:, -1:], 
                        past_key_values=past_key_values, 
                        use_cache=True
                    )
                else:
                    outputs = model(generated_tokens, use_cache=True)
            else:   
                outputs = model(
                    generated_tokens[:, -1:], 
                    past_key_values=past_key_values, 
                    use_cache=True
                )

            past_key_values = outputs.past_key_values
            # print("Curr Tok: ", generated_tokens.size(), " K size: ", past_key_values.layers[0].keys.shape)
            next_token_logits = outputs.logits[:, -1, :]

            if temperature > 0:
                next_token_logits = next_token_logits / temperature
                
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = -float('Inf')

                provs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(provs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            generated_tokens = torch.cat([generated_tokens, next_token], dim=1)

            if(next_token.item() == eos_token_id):
                break
            # probs = torch.softmax(next_token_logits, dim=-1)

            # next_token = torch.multinomial(
            #     probs,
            #     num_samples=1
            # )

            # next_token = torch.argmax(
            #     next_token_logits,
            #     dim=-1,
            #     keepdim=True
            # )

    # outputs = model(
    #             generated_tokens[:, -1:], 
    #             past_key_values=past_key_values, 
    #             use_cache=True
    #         )

    all_keys = []
    all_values = []
    
    for layer_cache in outputs.past_key_values.layers:
        all_keys.append(layer_cache.keys)   
        all_values.append(layer_cache.values)


    k = torch.stack(all_keys, dim=0)
    v = torch.stack(all_values, dim=0)
    # print(k.shape)
    # print(v.shape)
    # print(generated_tokens.shape)
    return k,v, generated_tokens

def pad_kv_to_same_length(a, b):
    target_len = max(a.shape[2], b.shape[2])

    if a.shape[2] < target_len:
        a = F.pad(a, (0, 0, 0, target_len - a.shape[2]))

    if b.shape[2] < target_len:
        b = F.pad(b, (0, 0, 0, target_len - b.shape[2]))

    return a, b

def AI(model, input_ids, max_tokens_to_generate, tokenizer, temperature=0.7, top_p=0.9):
    model.eval()
    
    # Track exactly what we are appending
    generated_tokens = input_ids
    
    # Initialize the KV Cache as None for the first token forward pass
    past_key_values = None
    
    # Pull the exact EOS token ID for your loaded model
    eos_token_id = tokenizer.eos_token_id

    with torch.no_grad():
        for i in range(max_tokens_to_generate):
            
            # Efficiently manage the model inputs using the KV Cache
            if i == 0:
                # First iteration: process the entire prompt sequence
                outputs = model(generated_tokens, use_cache=True)
            else:
                # Subsequent iterations: feed ONLY the single, newly generated token
                outputs = model(
                    generated_tokens[:, -1:], 
                    past_key_values=past_key_values, 
                    use_cache=True
                )
            
            # Save the updated key/value projections for the next loop step
            past_key_values = outputs.past_key_values
            
            # Extract the raw logits for the very last token position
            next_token_logits = outputs.logits[:, -1, :]
            
            # Apply Temperature Scaling (lower = deterministic, higher = creative)
            if temperature > 0:
                next_token_logits = next_token_logits / temperature
                
                # Apply Top-P (Nucleus) Filtering to eliminate low-probability noise
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Strip out tokens past our probability threshold limit
                sorted_indices_to_remove = cumulative_probs > top_p
                # Shift indices to keep the first token exceeding the top_p threshold
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                # Map the masked configurations back into our baseline logits
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = -float('Inf')
                
                # Convert logits cleanly into probabilities
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                # Fallback to pure greedy decoding if temperature is set explicitly to 0
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # Append the single new token natively into our tensor stack
            generated_tokens = torch.cat([generated_tokens, next_token], dim=1)
            
            # Stop execution immediately if the model signals completion
            if next_token.item() == eos_token_id:
                break
                
    return generated_tokens

def sync_all_gpus():
    torch.cuda.synchronize("cuda:0")
    torch.cuda.synchronize("cuda:1")

tokenizersh = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0") 
configsinglehead = LlamaConfig(
    hidden_size=64,
    intermediate_size=256,
    num_hidden_layers=1,
    num_attention_heads=1,
    num_key_value_heads=1,
    vocab_size=tokenizersh.vocab_size,
    _attn_implementation="eager"
)

modelsinglehead = LlamaForCausalLM(configsinglehead)

# Qwen/Qwen2.5-7B.
# meta-llama/Llama-3.1-8B
#"Qwen/Qwen2.5-1.5B-Instruct
# "Qwen/Qwen2.5-7B-Instruct
# deepseek-ai/DeepSeek-R1-Distill-Qwen-14B
modelmultiheadname = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(modelmultiheadname)
modelmultihead = AutoModelForCausalLM.from_pretrained(
    modelmultiheadname,
    dtype=torch.float32,
    # device_map="auto"
).to("cuda:0")