import torch
from benchmark.gpu_profiler import GPUProfiler

def kv_cache_size_mb(cache):
    total_bytes = 0

    for layer in cache.layers:
        total_bytes += layer.keys.numel() * layer.keys.element_size()
        total_bytes += layer.values.numel() * layer.values.element_size()

    return total_bytes / (1024 ** 2)


def benchmark_model(
    model,
    tokenizer,
    prompt,
    max_new_tokens
):
    """
    Benchmark a HuggingFace causal language model.

    Returns:
        metrics (dict)
    """


    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    profiler = GPUProfiler()

    profiler.start()

    ####################################
    # Tokenize Prompt
    ####################################

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    prompt_tokens = inputs.input_ids.shape[1]

    ####################################
    # Prefill
    ####################################

    prefill_start = torch.cuda.Event(enable_timing=True)
    prefill_end = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():

        prefill_start.record()

        outputs = model(
            **inputs,
            use_cache=True,
            return_dict=True,
            num_logits_to_keep=1
        )

        prefill_end.record()

    torch.cuda.synchronize()

    prefill_latency = prefill_start.elapsed_time(prefill_end)

    prompt_throughput = (
        prompt_tokens /
        (prefill_latency / 1000)
    )

    kv_cache = outputs.past_key_values

    kv_cache_mb = kv_cache_size_mb(kv_cache)

    ####################################
    # Decode
    ####################################

    generated = inputs.input_ids.clone()

    next_token = generated[:, -1:]

    past_key_values = kv_cache

    decode_times = []

    ttft = None

    for step in range(max_new_tokens):

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        with torch.no_grad():

            start.record()

            outputs = model(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
                num_logits_to_keep=1
            )

            end.record()

        torch.cuda.synchronize()

        latency = start.elapsed_time(end)

        if step == 0:
            ttft = latency

        decode_times.append(latency)

        next_token = outputs.logits[:, -1].argmax(
            dim=-1,
            keepdim=True
        )

        generated = torch.cat(
            [generated, next_token],
            dim=1
        )

        past_key_values = outputs.past_key_values

        if (
            tokenizer.eos_token_id is not None
            and next_token.item() == tokenizer.eos_token_id
        ):
            break

    ####################################
    # Decode Metrics
    ####################################

    generated_tokens = len(decode_times)

    decode_latency = sum(decode_times)

    inter_token_latency = (
        decode_latency / generated_tokens
        if generated_tokens > 0
        else 0
    )

    tpot = inter_token_latency

    output_tps = (
        generated_tokens /
        (decode_latency / 1000)
        if decode_latency > 0
        else 0
    )

    ####################################
    # GPU Memory
    ####################################

    allocated_mb = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
    )

    reserved_mb = (
        torch.cuda.max_memory_reserved()
        / (1024 ** 2)
    )

    ####################################
    # Generated Text
    ####################################

    generated_text = tokenizer.decode(
        generated[0],
        skip_special_tokens=True
    )

    profiler.stop()

    ####################################
    # Metrics Dictionary
    ####################################

    gpu_metrics = profiler.summary()

    metrics = {

        "Prompt Tokens": prompt_tokens,

        "Generated Tokens": generated_tokens,

        "Prefill Latency (ms)": prefill_latency,

        "TTFT (ms)": ttft,

        "Prompt Throughput (tokens/sec)": prompt_throughput,

        "Decode Latency (ms)": decode_latency,

        "Inter Token Latency (ms)": inter_token_latency,

        "TPOT (ms/token)": tpot,

        "Output Tokens/sec": output_tps,

        "GPU Memory Allocated (MB)": allocated_mb,

        "GPU Memory Reserved (MB)": reserved_mb,

        "KV Cache Size (MB)": kv_cache_mb

    }
    metrics.update(gpu_metrics)
    return metrics

# prompt = generate_guardrail_test(150)

# metrics = benchmark_model(
#     model,
#     tokenizer,
#     prompt
# )

# for k, v in metrics.items():
#     print(f"{k}:")
#     print(v)
#     print()