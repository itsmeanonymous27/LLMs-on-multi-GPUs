import os
import sys
import torch
import pandas as pd

script_path = os.path.abspath(__file__)
current_dir = os.path.dirname(script_path)
analytics_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(analytics_dir)
print(project_root)

if project_root not in sys.path:
    sys.path.insert(0, project_root)

print(sys.path[0])

from models.registry import MODELS
from analytics.TheoreticalArithmeticIntensity.function_ai import arithmetic_intensity


results = []

for [model_acronym, model_name] in MODELS.items():


    print("="*60)
    print(model_name)
    print("="*60)

    stats = arithmetic_intensity(
        model_name,
        batch_size=1,
        seq_len=512
    )

    
    for layer_name, layer_stats in stats.items():
        if layer_name == "lm_head":
            print(layer_name, layer_stats["AI"])
            results.append({
                "Model": model_acronym,
                "Layer": "LM Head",
                "Layer_ID": -1,
                "Arithmetic_Intensity": layer_stats["AI"],
                "FLOPs": layer_stats["flops"],
                "Bytes": layer_stats["bytes"]
            })
        else:
            print(layer_name, layer_stats["decoder"]["AI"])

            layer_id = int(layer_name.split("_")[1])

            results.append({
                "Model": model_acronym,
                "Layer": "Decoder",
                "Layer_ID": layer_id,
                "Arithmetic_Intensity": layer_stats["decoder"]["AI"],
                "FLOPs": layer_stats["decoder"]["flops"],
                "Bytes": layer_stats["decoder"]["bytes"]
            })


df = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

csv_path = "results/theoretical_arithmetic_intensity.csv"
df.to_csv(csv_path, index=False)

print(f"Saved to {csv_path}")