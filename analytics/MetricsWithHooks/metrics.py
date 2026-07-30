import os
import sys
import torch
from huggingface_hub import scan_cache_dir  
import time
import statistics
import pandas as pd

script_path = os.path.abspath(__file__)
current_dir = os.path.dirname(script_path)
analytics_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(analytics_dir)
print(project_root)

if project_root not in sys.path:
    sys.path.insert(0, project_root)

print(sys.path[0])

from models.loader import load_model
from analytics.prompts.nih_prompt import generate_nih_test
from analytics.prompts.cotlogic_prompt import generate_cotlogic_test
from analytics.prompts.guardrail_prompt import generate_guardrail_test 
from models.registry import MODELS
from benchmark.benchmark import benchmark_model

results = []
tests = {
    "Guardrail": generate_guardrail_test(150),
    "NIH": generate_nih_test(1024),
    "CoTLogic": generate_cotlogic_test(10)
}

def kv_cache_size_mb(cache):
    total_bytes = 0

    for layer in cache.layers:
        total_bytes += layer.keys.numel() * layer.keys.element_size()
        total_bytes += layer.values.numel() * layer.values.element_size()

    return total_bytes / (1024 ** 2)

class Profiler:
    def __init__(self):
        self.forward_no = 0

        self.prefill_latency = None
        self.decode_latencies = []

        self.start_event = None
        self.end_event = None

    def pre(self, module, args, kwargs):
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)

        self.start_event.record()

    def post(self, module, args, kwargs, outputs):
        self.end_event.record()
        torch.cuda.synchronize()

        elapsed = self.start_event.elapsed_time(self.end_event)  # milliseconds

        if self.forward_no == 0:
            print("=== FIRST FORWARD ===")

            print("input_ids shape:",
                kwargs["input_ids"].shape if isinstance(kwargs, dict)
                else kwargs.shape)
            self.prefill_latency = elapsed
        else:
            self.decode_latencies.append(elapsed)

        self.forward_no += 1

    def summary(self):

        print("=" * 60)

        if self.prefill_latency is not None:
            print(f"Prefill latency : {self.prefill_latency:.3f} ms")

        if len(self.decode_latencies):

            avg = statistics.mean(self.decode_latencies)
            print(f"Decode iterations : {len(self.decode_latencies)}")
            print(f"Average decode    : {avg:.3f} ms")
            print(f"Minimum decode    : {min(self.decode_latencies):.3f} ms")
            print(f"Maximum decode    : {max(self.decode_latencies):.3f} ms")

            s = sorted(self.decode_latencies)

            p50 = s[len(s)//2]
            p95 = s[int(0.95*(len(s)-1))]

            print(f"P50 decode        : {p50:.3f} ms")
            print(f"P95 decode        : {p95:.3f} ms")

            total = self.prefill_latency + sum(self.decode_latencies)

            print(f"Total compute     : {total:.3f} ms")

        print("=" * 60)
        return [self.prefill_latency,self.prefill_latency,self.decode_latencies
        ]
        
    def reset(self):
        self.forward_no = 0
        self.prefill_latency = None
        self.decode_latencies = []
        self.start_event = None
        self.end_event = None


for [model_acronym, model_name] in MODELS.items():


    print("="*60)
    print(model_name)
    print("="*60)

    try:

        
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        model, tokenizer, config = load_model(model_name)
        
        warmup_prompt = "Assume the persona of an expert, highly capable AI assistant. Before answering my questions, take a moment to understand the context, reason step-by-step to evaluate different angles, and check for consistency. Always be clear, concise, and direct. Let me know if a question requires more specific information."

        inputs = tokenizer(warmup_prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            eos_token_id=None,
        )

        prof = Profiler()

        print("model name : ", model_acronym)
        print("max_new_tokes = 256")
        print("generating strategy : Greedy")

        h1 = model.register_forward_pre_hook(prof.pre, with_kwargs=True)
        h2 = model.register_forward_hook(prof.post,  with_kwargs=True)



        for test_name, prompt in tests.items():
            print(test_name)
            
        
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                eos_token_id=None,
                return_dict_in_generate=True,
            )

            prompt_tokens = inputs.input_ids.shape[1]

            prefill_latency, ttft, decode_latencies = prof.summary()
            prompt_tps = prompt_tokens / (prefill_latency)
            decode_latency = sum(decode_latencies)
            if len(decode_latencies) > 0:
                    inter_token_latency = (
                        decode_latency
                        / len(decode_latencies)
                    )
            decode_tps = 256 / (decode_latency*1000)
            tpot = (decode_latency) / 256
            kv_cache_mb = kv_cache_size_mb(
                outputs.past_key_values
            )
            allocated_mb = (
                torch.cuda.max_memory_allocated()
                / (1024 ** 2)
            )

            reserved_mb = (
                torch.cuda.max_memory_reserved()
                / (1024 ** 2)
            )
            metrics = {
                "Prompt Tokens": prompt_tokens,
                "Generated Tokens": 256,
                "Prefill Latency (ms)": prefill_latency,
                "TTFT (ms)": ttft,
                "Prompt Throughput (tokens/sec)": prompt_tps,
                "Decode Latency (ms)": decode_latency,
                "Inter Token Latency (ms)": inter_token_latency,
                "Decode TPS": decode_tps,
                "TPOT (ms/token)": tpot,
                "GPU Memory Allocated (MB)": allocated_mb,
                "GPU Memory Reserved (MB)": reserved_mb,
                "KV Cache Size After Generation(MB)": kv_cache_mb,
            }
            metrics["Model"] = model_name
            metrics["Architecture"] = config.model_type
            metrics["Test"] = test_name

            prof.reset()
            results.append(metrics)

        h1.remove()
        h2.remove()
            
    finally:
        # ========================================================
        # CLEANUP: Runs after each model finishes (or if code crashes)
        # ========================================================
        print(f"\n--- Cleaning up files and memory for {model_name} ---")
        
        # 1. Clean RAM and GPU memory
        if 'model' in locals(): 
            del model
        if 'tokenizer' in locals(): 
            del tokenizer
        torch.cuda.empty_cache()
        print("GPU Memory cleared.")

        # 2. Clean Hard Drive Space
        try:
            cache_info = scan_cache_dir()
            for repo in cache_info.repos:
                for revision in repo.revisions:
                    print(f"Purging disk cache for: {repo.repo_id}")
                    cache_info.delete_revisions(revision.commit_hash).execute()
            print("Hard drive cache cleared completely.")
        except Exception as e:
            print(f"Failed to clear hard drive cache: {e}")
        print("="*60)



df = pd.DataFrame(results)

output_dir = os.path.join(current_dir, "results")

os.makedirs(output_dir, exist_ok=True)


final_csv_path = os.path.join(output_dir, "benchmark_results_with_hook.csv")
df.to_csv(final_csv_path, index=False)
