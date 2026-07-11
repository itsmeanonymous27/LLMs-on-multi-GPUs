from vllm import LLM, SamplingParams
 
prompts = [
    "Hello, my name is",
    "The president of the United States is",
]
 
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
 
def main():
    llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",  gpu_memory_utilization=0.80,
    disable_custom_all_reduce=True,)
    llm.eval()
    # outputs = llm.generate(prompts, sampling_params)
    # print(outputs)
 
if __name__ == "__main__":
    main()