import torch
from transformers import AutoModelForCausalLM


def bytes_tensor(shape, dtype_bytes=2):
    numel = 1
    for s in shape:
        numel *= s
    return numel * dtype_bytes


def linear_flops(batch, seq, in_dim, out_dim):
    # GEMM
    return 2 * batch * seq * in_dim * out_dim


def linear_bytes(batch, seq, in_dim, out_dim, dtype_bytes=2):
    inp = bytes_tensor((batch, seq, in_dim), dtype_bytes)
    weight = bytes_tensor((out_dim, in_dim), dtype_bytes)
    out = bytes_tensor((batch, seq, out_dim), dtype_bytes)
    return inp + weight + out


def attention_ai(hidden,
                 heads,
                 batch,
                 seq,
                 dtype_bytes):

    head_dim = hidden // heads

    qkv_flops = 3 * linear_flops(batch, seq, hidden, hidden)
    qkv_bytes = 3 * linear_bytes(batch, seq, hidden, hidden, dtype_bytes)

    attn_scores = 2 * batch * heads * seq * seq * head_dim
    attn_probs = batch * heads * seq * seq

    value = 2 * batch * heads * seq * seq * head_dim

    out_proj_flops = linear_flops(batch, seq, hidden, hidden)
    out_proj_bytes = linear_bytes(batch, seq, hidden, hidden, dtype_bytes)

    flops = qkv_flops + attn_scores + value + out_proj_flops

    bytes_ = (
        qkv_bytes +
        out_proj_bytes +
        bytes_tensor((batch, heads, seq, seq), dtype_bytes)
    )

    return {
        "flops": flops,
        "bytes": bytes_,
        "AI": flops / bytes_
    }



def mlp_ai(hidden,
           intermediate,
           batch,
           seq,
           dtype_bytes):

    up = linear_flops(batch, seq, hidden, intermediate)
    down = linear_flops(batch, seq, intermediate, hidden)

    activation = batch * seq * intermediate

    flops = up + down + activation

    bytes_ = (
        linear_bytes(batch, seq, hidden, intermediate, dtype_bytes) +
        linear_bytes(batch, seq, intermediate, hidden, dtype_bytes)
    )

    return {
        "flops": flops,
        "bytes": bytes_,
        "AI": flops / bytes_
    }


def layernorm_ai(hidden,
                 batch,
                 seq,
                 dtype_bytes):

    elems = batch * seq * hidden

    flops = 5 * elems

    bytes_ = 2 * bytes_tensor((batch, seq, hidden), dtype_bytes)

    return {
        "flops": flops,
        "bytes": bytes_,
        "AI": flops / bytes_
    }

def lm_head_ai(hidden,
               vocab,
               batch,
               seq,
               dtype_bytes):

    flops = linear_flops(batch, seq, hidden, vocab)

    bytes_ = linear_bytes(batch,
                          seq,
                          hidden,
                          vocab,
                          dtype_bytes)

    return {
        "flops": flops,
        "bytes": bytes_,
        "AI": flops / bytes_
    }



def arithmetic_intensity(
        model_name,
        batch_size=1,
        seq_len=512,
        dtype=torch.float16):

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype
    )

    config = model.config

    hidden = config.hidden_size
    layers = config.num_hidden_layers
    heads = config.num_attention_heads

    dtype_bytes = torch.tensor([], dtype=dtype).element_size()

    # intermediate size
    if hasattr(config, "intermediate_size"):
        intermediate = config.intermediate_size
    else:
        intermediate = hidden * 4

    vocab = config.vocab_size

    results = {}

    for i in range(layers):

        attn = attention_ai(
            hidden,
            heads,
            batch_size,
            seq_len,
            dtype_bytes
        )

        mlp = mlp_ai(
            hidden,
            intermediate,
            batch_size,
            seq_len,
            dtype_bytes
        )

        ln = layernorm_ai(
            hidden,
            batch_size,
            seq_len,
            dtype_bytes
        )

        decoder_flops = (
            attn["flops"] +
            mlp["flops"] +
            2 * ln["flops"]
        )

        decoder_bytes = (
            attn["bytes"] +
            mlp["bytes"] +
            2 * ln["bytes"]
        )

        results[f"decoder_{i}"] = {
            "attention": attn,
            "mlp": mlp,
            "layernorm": ln,
            "decoder": {
                "flops": decoder_flops,
                "bytes": decoder_bytes,
                "AI": decoder_flops / decoder_bytes
            }
        }

    results["lm_head"] = lm_head_ai(
        hidden,
        vocab,
        batch_size,
        seq_len,
        dtype_bytes
    )

    return results

if __name__ == "__main__":

    stats = arithmetic_intensity(
        "gpt2",
        batch_size=1,
        seq_len=512
    )

    for k, v in stats.items():
        if k == "lm_head":
            print(k, v["AI"])
        else:
            print(k, v["decoder"]["AI"])