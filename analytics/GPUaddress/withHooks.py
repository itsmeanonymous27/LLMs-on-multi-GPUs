import os, sys, torch, ctypes, pandas as pd
from huggingface_hub import scan_cache_dir

script_path = os.path.abspath(__file__)
current_dir = os.path.dirname(script_path)
analytcis_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(analytcis_dir)

print(project_root)

if project_root not in sys.path:
    sys.path.insert(0, project_root)

print(sys.path[0])

from models.loader import load_model
from va_to_pa import virtual_to_physical
from models.registry import MODELS
from models.clean_model_from_disk import clean_model_from_disk


# pid = os.getpid()

# value = ctypes.c_uint64(12345)

# virtual_address = ctypes.addressof(value)

# print(f"Value:            {value.value}")
# print(f"Virtual address:  0x{virtual_address:x}")

# # Force the page to be accessed before reading pagemap.
# value.value += 1

# physical_address = virtual_to_physical(virtual_address)
# print(f"PID:{pid} Physical address: 0x{physical_address:x}")

class Profiler:
    def __init__(self):
        self.key_address_hex = []
        self.key_address_v = []
        self.value_address_hex = []
        self.value_address_v = []
        self.forward_no = 0

    def post(self, module, args, kwargs,outputs):
        if kwargs["past_key_values"] is not None:
            layer0 = kwargs["past_key_values"].layers[0]
            k = layer0.keys
            v = layer0.values
            self.key_address_v.append(k.data_ptr())
            self.value_address_v.append(v.data_ptr())
            # print(k.stride())
            # print(f"Is it physically contiguous in VRAM? {k.is_contiguous()}")
            self.key_address_hex.append(hex(self.key_address_v[-1]))
            self.value_address_hex.append(hex(self.value_address_v[-1]))
            # print(f"Key Storage Offset:   {k.storage_offset()}")
            # print(f"Value Storage Offset: {v.storage_offset()}")

        self.forward_no += 1
        # self.summary()
    
    def summary(self):
        print("="*60)
        print(f"Key Virtual Address : {self.value_address_v[-1]}\t\tKey hex Address : {self.key_address_hex[-1]}")
        print(f"Value Virtual Address : {self.value_address_v[-1]}\t\tValue hex Address : {self.value_address_hex[-1]}")

    def reset(self):
        self.key_address_hex = []
        self.key_address_v = []
        self.value_address_hex = []
        self.value_address_v = []
        self.forward_no = 0

    def return_addresses(self):
        return self.key_address_hex, self.key_address_v, self.value_address_hex, self.value_address_v

results = []

for [model_acronym, model_name] in MODELS.items():

    print("="*100)
    print(model_name)
    print("="*100)

    try:
        model, tokenizer, config = load_model(model_name)
        warmup_prompt = "Assume the persona of an expert, highly capable AI assistant. Before answering my questions, take a moment to understand the context, reason step-by-step to evaluate different angles, and check for consistency. Always be clear, concise, and direct. Let me know if a question requires more specific information."

        inputs = tokenizer(warmup_prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            eos_token_id=None,
        )

        prof = Profiler()

        print("model name : ", "gpt2")
        print("max_new_tokes = 256")
        print("generating strategy : Greedy")

        hook = model.register_forward_hook(prof.post,  with_kwargs=True)

        input_prompt = "Describe about yourself"
        inputs = tokenizer(input_prompt, return_tensors="pt").to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            eos_token_id=None,
        )
        key_hex,key_v,value_hex,value_v = prof.return_addresses()
        addresses = {'Model' : model_name, 'key_addresses_hex' : key_hex, 'key_addresses_v' : key_v,'value_addresses_hex' : value_hex, 'value_addresses_v' : value_v,}

        prof.reset()
        hook.remove()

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
output_file = os.path.join(output_dir, "gpuaddresseshook.csv")
os.makedirs(output_dir, exist_ok=True)
df.to_csv(output_file, index=False)
print(f"Successfully saved results to: {output_file}")

