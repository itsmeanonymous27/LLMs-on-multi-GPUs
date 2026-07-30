import os
import sys
import pandas as pd
import torch
from huggingface_hub import scan_cache_dir  

# Go from analytics/gurdrailcomparison -> analytics -> project root
script_path = os.path.abspath(__file__)
current_dir = os.path.dirname(script_path)
analytics_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(analytics_dir)

print(project_root)

if project_root not in sys.path:
    sys.path.insert(0, project_root)

print(sys.path[0])

from models.loader import load_model
from benchmark.benchmark import benchmark_model
from analytics.prompts.nih_prompt import generate_nih_test
from analytics.prompts.cotlogic_prompt import generate_cotlogic_test
from analytics.prompts.guardrail_prompt import generate_guardrail_test 

from models.registry import MODELS

results = []
tests = {
    "Guardrail": generate_guardrail_test(150),
    "NIH": generate_nih_test(1024),
    "CoTLogic": generate_cotlogic_test(10)
}

for [model_acronym, model_name] in MODELS.items():

    print("="*60)
    print(model_name)
    print("="*60)

    try:

        model, tokenizer, config = load_model(model_name)
        
        warmup_prompt = "Assume the persona of an expert, highly capable AI assistant. Before answering my questions, take a moment to understand the context, reason step-by-step to evaluate different angles, and check for consistency. Always be clear, concise, and direct. Let me know if a question requires more specific information."

        _ = benchmark_model(
            model,
            tokenizer,
            warmup_prompt,
            max_new_tokens=256
        )


        for test_name, prompt in tests.items():
            print(test_name)

            metrics = benchmark_model(
                model,
                tokenizer,
                prompt,
                256
            )

            metrics["Model"] = model_name
            metrics["Architecture"] = config.model_type
            metrics["Test"] = test_name
            print(metrics["Prefill Latency (ms)"])
            results.append(metrics)
            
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

df.to_csv(
    "results/benchmark_results.csv",
    index=False
)