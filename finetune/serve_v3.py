"""Local OpenAI-Compatible Server for TRACE Fine-Tuned v3 Model
Serves the local GPU-accelerated model directly on http://127.0.0.1:8001
Supports both streaming and non-streaming /v1/chat/completions.
"""
import os
os.environ["HF_HOME"] = "D:\\huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import json
import time
import asyncio
import threading
import logging
from typing import List, Dict, Any, Optional
import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer

logger = logging.getLogger("serve_v3")
logging.basicConfig(level=logging.INFO)

MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
ADAPTER_DIR = "finetune/output/trace_llama3.1_lora_v3/final_adapter"

app = FastAPI(title="TRACE Fine-Tuned v3 Model Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
model = None
tok = None
is_ready = False

def load_model():
    global model, tok, is_ready
    print("=" * 60)
    print("Loading TRACE v3 Adapter into GPU...")
    print("=" * 60)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb,
        device_map={"": 0},
        dtype=dtype,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model.eval()

    # Warmup generation to pre-allocate CUDA kernels and prevent cold-start lag
    print("Warming up GPU kernels...")
    with torch.inference_mode():
        dummy_in = tok("warmup", return_tensors="pt").to(model.device)
        model.generate(**dummy_in, max_new_tokens=2, use_cache=True)

    is_ready = True
    print("=" * 60)
    print(">>> TRACE v3 Model Server Ready on http://127.0.0.1:8001 <<<")
    print("=" * 60)

@app.get("/health")
@app.get("/healthz")
async def health():
    return {"status": "ok" if is_ready else "loading", "model": "trace-llama3.1-v3", "gpu": torch.cuda.get_device_name(0)}

@app.get("/v1/models")
@app.get("/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "trace-llama3.1-v3",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "trace-local",
            }
        ]
    }

def _run_sync_generate(inputs, max_tokens, stop_ids):
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            use_cache=True,
            repetition_penalty=1.05,
            pad_token_id=tok.eos_token_id,
            eos_token_id=stop_ids,
        )
    return out

@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(req: Request):
    if not is_ready:
        return JSONResponse(
            status_code=503,
            content={"error": {"message": "Model is still loading into GPU. Please wait a few seconds.", "type": "model_loading"}}
        )

    try:
        data = await req.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": {"message": "Invalid JSON body"}})

    messages = data.get("messages", [])
    max_tokens = min(int(data.get("max_tokens") or 512), 1024)
    stream = bool(data.get("stream", False))

    try:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    except Exception as e:
        logger.error(f"Tokenization error: {e}")
        return JSONResponse(status_code=400, content={"error": {"message": str(e)}})

    stop_ids = list(set([s for s in [tok.eos_token_id, 128001, 128009] if s is not None]))

    if stream:
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_tokens,
            do_sample=False,
            use_cache=True,
            repetition_penalty=1.05,
            pad_token_id=tok.eos_token_id,
            eos_token_id=stop_ids,
        )
        thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
        thread.start()

        def stream_generator():
            try:
                for new_text in streamer:
                    chunk = {
                        "id": f"chatcmpl-{int(time.time()*1000)}",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": "trace-llama3.1-v3",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": new_text},
                                "finish_reason": None,
                            }
                        ]
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
            except Exception as stream_err:
                logger.error(f"Streaming error: {stream_err}")
            finally:
                yield "data: [DONE]\n\n"

        return StreamingResponse(stream_generator(), media_type="text/event-stream")

    # Non-streaming: run generate in worker thread so event loop remains unblocked
    try:
        out = await asyncio.to_thread(_run_sync_generate, inputs, max_tokens, stop_ids)
        output_text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    except Exception as gen_err:
        logger.error(f"Generation error: {gen_err}")
        return JSONResponse(status_code=500, content={"error": {"message": str(gen_err)}})

    return {
        "id": f"chatcmpl-{int(time.time()*1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "trace-llama3.1-v3",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": output_text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(inputs["input_ids"][0]),
            "completion_tokens": len(out[0]) - len(inputs["input_ids"][0]),
            "total_tokens": len(out[0]),
        }
    }

if __name__ == "__main__":
    load_model()
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
