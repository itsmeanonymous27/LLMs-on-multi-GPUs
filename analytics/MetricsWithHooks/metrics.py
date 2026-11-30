
import os
import sys
import gc
import torch
import statistics
import pandas as pd


script_path = os.path.abspath(__file__)
current_dir = os.path.dirname(script_path)
analytics_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(analytics_dir)

if project_root not in sys.path:
    sys.path.insert(0, project_root)

from benchmark.gpu_profiler import GPUProfiler
from models.loader import load_model
from analytics.prompts.nih_prompt import generate_nih_test
from analytics.prompts.cotlogic_prompt import generate_cotlogic_test
from analytics.prompts.guardrail_prompt import generate_guardrail_test
from models.registry import MODELS


# ============================================================
# CONFIGURATION
# ============================================================

MAX_NEW_TOKENS = 256

results = []

tests = {
    "Guardrail": generate_guardrail_test(150),
    "NIH": generate_nih_test(1024),
    "CoTLogic": generate_cotlogic_test(10)
}


# ============================================================
# KV CACHE SIZE
# ============================================================

def kv_cache_size_mb(cache):

    total_bytes = 0

    for layer in cache.layers:
        if layer.keys is not None:
            total_bytes += (
                layer.keys.numel() *
                layer.keys.element_size()
            )

        if layer.values is not None:
            total_bytes += (
                layer.values.numel() *
                layer.values.element_size()
            )

    return total_bytes / (1024 ** 2)


# ============================================================
# FORWARD HOOK PROFILER
# ============================================================

class Profiler:

    def __init__(self, device):

        self.device = device
        self.forward_no = 0

        self.prefill_latency = None
        self.decode_latencies = []

        self.kv_cache_after_prefill_mb = None

        self.start_event = None
        self.end_event = None

    def pre(self, module, args, kwargs):

        self.start_event = torch.cuda.Event(
            enable_timing=True
        )

        self.end_event = torch.cuda.Event(
            enable_timing=True
        )

        self.start_event.record()

    def post(self, module, args, kwargs, outputs):

        self.end_event.record()

        torch.cuda.synchronize(self.device)

        elapsed = self.start_event.elapsed_time(
            self.end_event
        )

        if self.forward_no == 0:

            # First forward = PREFILL
            self.prefill_latency = elapsed

            self.kv_cache_after_prefill_mb = (
                kv_cache_size_mb(outputs.past_key_values)
            )

        else:

            # Subsequent forwards = DECODE
            self.decode_latencies.append(elapsed)

        self.forward_no += 1

    def reset(self):

        self.forward_no = 0
        self.prefill_latency = None
        self.decode_latencies = []
        self.kv_cache_after_prefill_mb = None

        self.start_event = None
        self.end_event = None


# ============================================================
# MODEL BENCHMARK LOOP
# ============================================================

for model_acronym, model_name in MODELS.items():

    print("=" * 60)
    print(model_name)
    print("=" * 60)

    model = None
    tokenizer = None
    h1 = None
    h2 = None
    gpu_profiler = None

    try:

        # ----------------------------------------------------
        # LOAD MODEL
        # ----------------------------------------------------

        model, tokenizer, config = load_model(model_name)

        model.eval()

        device = model.device

        print("Model:", model_acronym)
        print("Max new tokens:", MAX_NEW_TOKENS)
        print("Generation strategy: Greedy")

        # ----------------------------------------------------
        # WARMUP BEFORE REGISTERING HOOKS
        # ----------------------------------------------------

        warmup_prompt = (
            "Assume the persona of an expert, highly capable "
            "AI assistant. Before answering my questions, take "
            "a moment to understand the context, reason step-by-step "
            "to evaluate different angles, and check for consistency. "
            "Always be clear, concise, and direct. Let me know if a "
            "question requires more specific information."
        )

        warmup_inputs = tokenizer(
            warmup_prompt,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():

            model.generate(
                **warmup_inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                eos_token_id=None,
                do_sample=False,
                use_cache=True
            )

        del warmup_inputs

        torch.cuda.synchronize(device)

        # ----------------------------------------------------
        # REGISTER HOOKS AFTER WARMUP
        # ----------------------------------------------------

        prof = Profiler(device)

        h1 = model.register_forward_pre_hook(
            prof.pre,
            with_kwargs=True
        )

        h2 = model.register_forward_hook(
            prof.post,
            with_kwargs=True
        )

        # ----------------------------------------------------
        # GPU PROFILER
        # ----------------------------------------------------

        gpu_profiler = GPUProfiler()
        gpu_profiler.start()

        # ----------------------------------------------------
        # RUN EACH WORKLOAD
        # ----------------------------------------------------

        for test_name, prompt in tests.items():

            print("\nRunning:", test_name)

            prof.reset()

            # Reset peak memory before each workload
            torch.cuda.synchronize(device)

            torch.cuda.reset_peak_memory_stats(device)

            # Baseline memory before inference
            baseline_allocated_mb = (
                torch.cuda.memory_allocated(device)
                / (1024 ** 2)
            )

            # ------------------------------------------------
            # TOKENIZATION
            # ------------------------------------------------

            inputs = tokenizer(
                prompt,
                return_tensors="pt"
            ).to(device)

            prompt_tokens = inputs.input_ids.shape[1]

            # ------------------------------------------------
            # GENERATION
            # ------------------------------------------------

            with torch.no_grad():

                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    eos_token_id=None,
                    do_sample=False,
                    use_cache=True,
                    return_dict_in_generate=True
                )

            torch.cuda.synchronize(device)

            # ------------------------------------------------
            # LATENCY METRICS
            # ------------------------------------------------

            prefill_latency = prof.prefill_latency

            decode_latencies = prof.decode_latencies

            decode_tokens = len(decode_latencies)

            # With eos_token_id=None, generation runs for
            # the requested number of tokens.
            generated_tokens = MAX_NEW_TOKENS

            decode_latency = sum(decode_latencies)

            # TTFT is represented by prefill latency
            ttft = prefill_latency

            # ------------------------------------------------
            # THROUGHPUT METRICS
            # ------------------------------------------------

            prompt_tps = (
                prompt_tokens / (prefill_latency / 1000)
                if prefill_latency > 0 else 0
            )

            decode_tps = (
                decode_tokens / (decode_latency / 1000)
                if decode_latency > 0 else 0
            )

            inter_token_latency = (
                decode_latency / decode_tokens
                if decode_tokens > 0 else 0
            )

            tpot = (
                decode_latency / decode_tokens
                if decode_tokens > 0 else 0
            )

            output_tps = (
                generated_tokens /
                ((prefill_latency + decode_latency) / 1000)
                if (prefill_latency + decode_latency) > 0
                else 0
            )

            # ------------------------------------------------
            # MEMORY METRICS
            # ------------------------------------------------

            peak_allocated_mb = (
                torch.cuda.max_memory_allocated(device)
                / (1024 ** 2)
            )

            peak_reserved_mb = (
                torch.cuda.max_memory_reserved(device)
                / (1024 ** 2)
            )

            inference_memory_increase_mb = (
                peak_allocated_mb - baseline_allocated_mb
            )

            # ------------------------------------------------
            # KV CACHE AFTER PREFILL
            # ------------------------------------------------

            kv_cache_mb = prof.kv_cache_after_prefill_mb

            # ------------------------------------------------
            # COLLECT METRICS
            # ------------------------------------------------

            metrics = {

                "Prompt Tokens": prompt_tokens,
                "Generated Tokens": generated_tokens,

                "Prefill Latency (ms)": prefill_latency,
                "TTFT (ms)": ttft,

                "Prompt Throughput (tokens/sec)": prompt_tps,

                "Decode Latency (ms)": decode_latency,
                "Inter Token Latency (ms)": inter_token_latency,

                "Decode TPS": decode_tps,
                "TPOT (ms/token)": tpot,

                "Output Tokens/sec": output_tps,

                "GPU Baseline Allocated Memory (MB)": baseline_allocated_mb,
                "GPU Peak Memory Allocated (MB)": peak_allocated_mb,
                "GPU Peak Memory Reserved (MB)": peak_reserved_mb,
                "GPU Inference Memory Used (MB)": inference_memory_increase_mb,

                "KV Cache Size After Prefill (MB)": kv_cache_mb
            }

            metrics["Model"] = model_name
            metrics["Architecture"] = config.model_type
            metrics["Test"] = test_name

            results.append(metrics)

            # ------------------------------------------------
            # PRINT SUMMARY
            # ------------------------------------------------

            print(f"Prefill: {prefill_latency:.3f} ms")
            print(f"Decode steps: {decode_tokens}")
            print(f"Decode latency: {decode_latency:.3f} ms")
            print(f"Decode TPS: {decode_tps:.3f}")
            print(f"Output TPS: {output_tps:.3f}")
            print(f"KV Cache after prefill: {kv_cache_mb:.3f} MB")

            # Free workload-specific tensors
            del inputs
            del outputs

    finally:

        print(f"\n--- Cleaning up {model_name} ---")

        # Remove hooks
        if h1 is not None:
            h1.remove()

        if h2 is not None:
            h2.remove()

        # Stop GPU profiler
        if gpu_profiler is not None:
            gpu_profiler.shutdown()
            gpu_metrics = gpu_profiler.summary()

        # Release model and tokenizer
        if model is not None:
            del model

        if tokenizer is not None:
            del tokenizer

        gc.collect()
        torch.cuda.empty_cache()

        print("GPU and RAM cleanup completed.")
        print("=" * 60)


# ============================================================
# SAVE RESULTS
# ============================================================

df = pd.DataFrame(results)

output_dir = os.path.join(current_dir, "results")

os.makedirs(output_dir, exist_ok=True)

final_csv_path = os.path.join(
    output_dir,
    "benchmark_results_with_hook.csv"
)

df.to_csv(final_csv_path, index=False)

print("\nResults saved to:", final_csv_path)
