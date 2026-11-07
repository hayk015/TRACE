"""Register the merged+quantised GGUF in Ollama with a TEMPLATE identical to the training chat template.

Prereq (see README section 'GGUF export'):
    python finetune/merge_lora.py
    python llama.cpp/convert_hf_to_gguf.py finetune/output/trace_merged --outfile finetune/output/trace-f16.gguf --outtype f16
    llama-quantize finetune/output/trace-f16.gguf finetune/output/trace-q5_k_m.gguf Q5_K_M     # or Q4_K_M
    python finetune/export_to_ollama.py --gguf finetune/output/trace-q5_k_m.gguf

No SYSTEM block on purpose: the TRACE backend must send the exact system prompts from trace_schemas.py,
because those are what the model was trained on.
"""
import argparse
import subprocess
from pathlib import Path

TEMPLATE = '''{{- range $i, $_ := .Messages }}
{{- if eq .Role "system" }}<|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

{{ .Content }}<|eot_id|>
{{- else }}<|start_header_id|>{{ .Role }}<|end_header_id|>

{{ .Content }}<|eot_id|>
{{- end }}
{{- end }}<|start_header_id|>assistant<|end_header_id|>

'''

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True)
ap.add_argument("--name", default="trace-llama3.1")
a = ap.parse_args()

modelfile = f'''FROM {Path(a.gguf).resolve().as_posix()}
TEMPLATE """{TEMPLATE}"""
PARAMETER temperature 0
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
PARAMETER stop "<|eot_id|>"
PARAMETER stop "<|start_header_id|>"
PARAMETER stop "<|end_header_id|>"
'''
Path("finetune/Modelfile").write_text(modelfile, encoding="utf-8")
subprocess.run(["ollama", "create", a.name, "-f", "finetune/Modelfile"], check=True)
print(f"Registered {a.name}. Verify parity:  python finetune/evaluate_model.py --ollama {a.name}")
