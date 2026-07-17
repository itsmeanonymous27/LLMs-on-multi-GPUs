import torch
from benchmark.gpu_profiler import GPUProfiler

def kv_cache_size_mb(cache):
    total_bytes = 0

    for layer in cache.layers:
        total_bytes += layer.keys.numel() * layer.keys.element_size()
        total_bytes += layer.values.numel() * layer.values.element_size()

    return total_bytes / (1024 ** 2)

@torch.no_grad()
def benchmark_model(
    model,
    tokenizer,
    prompt,
    max_new_tokens
):
    model.eval()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    profiler = GPUProfiler()
    profiler.start()

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    prompt_tokens = inputs.input_ids.shape[1]

    ################################################
    # PREFILL
    ################################################

    prefill_start = torch.cuda.Event(True)
    prefill_end = torch.cuda.Event(True)

    prefill_start.record()

    outputs = model(
        **inputs,
        use_cache=True,
        return_dict=True,
    )

    prefill_end.record()
    torch.cuda.synchronize()

    prefill_latency = prefill_start.elapsed_time(
        prefill_end
    )

    prompt_tps = (
        prompt_tokens
        / (prefill_latency / 1000)
    )

    past_key_values = outputs.past_key_values

    kv_cache_mb = kv_cache_size_mb(
        past_key_values
    )

    ################################################
    # FIRST TOKEN
    ################################################

    next_token = outputs.logits[:, -1].argmax(
        dim=-1,
        keepdim=True
    )

    generated = [inputs.input_ids, next_token]

    eos_token_id = tokenizer.eos_token_id

    ttft = prefill_latency # only true for hf transformers since it has no other stuffs to do unlike other engines

    decode_times = []

    for _ in range(max_new_tokens - 1):

        start = torch.cuda.Event(True)
        end = torch.cuda.Event(True)

        start.record()

        outputs = model(
            input_ids=next_token,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )

        end.record()
        torch.cuda.synchronize()

        latency = start.elapsed_time(end)

        decode_times.append(latency)

        past_key_values = outputs.past_key_values

        next_token = outputs.logits[:, -1].argmax(
            dim=-1,
            keepdim=True
        )

        generated.append(next_token)

            

    ################################################
    # METRICS
    ################################################

    generated_tokens = 1 + len(decode_times)
    decode_tokens = len(decode_times)
    if max_new_tokens == 0:
        generated_tokens = 0

    decode_latency = sum(decode_times)

    decode_tps = (
        decode_tokens /
        (decode_latency / 1000)
        if decode_latency > 0 else 0
    )

    if len(decode_times) > 0:
        inter_token_latency = (
            sum(decode_times)
            / len(decode_times)
        )
    else:
        inter_token_latency = 0

    tpot = (
        (decode_latency)
        / decode_tokens
        if generated_tokens > 0
        else 0
    )

    output_tps = (
        generated_tokens
        / (
            (decode_latency)
            / 1000
        )
        if generated_tokens > 0
        else 0
    )

    allocated_mb = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
    )

    reserved_mb = (
        torch.cuda.max_memory_reserved()
        / (1024 ** 2)
    )

    profiler.shutdown()

    gpu_metrics = profiler.summary()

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
        "GPU Memory Allocated (MB)": allocated_mb,
        "GPU Memory Reserved (MB)": reserved_mb,
        "KV Cache Size (MB)": kv_cache_mb,
    }

    metrics.update(gpu_metrics)

    return metrics