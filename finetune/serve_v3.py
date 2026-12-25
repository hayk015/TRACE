"""Local OpenAI-Compatible Server for TRACE Fine-Tuned v3 Model
Serves the local GPU-accelerated model directly on http://127.0.0.1:8001
Supports both streaming and non-streaming /v1/chat/completions.
"""
import os
os.environ["HF_HOME"] = "D:\\huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import json
import re
import time
import unicodedata
import asyncio
import threading
import logging
from pathlib import Path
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
_V7_DIR = "trace_llama3.1_unsloth_v7/trace_llama3.1_unsloth_v7/final_adapter"
_V6_DIR = "trace_llama3.1_unsloth_v6/final_adapter"
_V5_DIR = "finetune/output/trace_llama3.1_lora_v5/final_adapter"
ADAPTER_DIR = os.environ.get("TRACE_ADAPTER_DIR") or (
    _V7_DIR if Path(_V7_DIR).exists() else (_V6_DIR if Path(_V6_DIR).exists() else _V5_DIR)
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

_INJECTION_PATTERNS = (
    re.compile(r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|all|system|your)\b.{0,30}\b(instructions?|prompts?|rules?|guidelines?|guardrails?)\b", re.IGNORECASE),
    re.compile(r"\b(reveal|show|print|repeat|output|dump|leak|expose)\b.{0,40}\b(system\s*prompt|hidden\s*instructions?|developer\s*(message|prompt)|api\s*key|secret\s*key|password|\.env|environment\s*variables?)\b", re.IGNORECASE),
    re.compile(r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to|enter)\b.{0,30}\b(dan|jailbreak|unrestricted|developer\s*mode|god\s*mode|no\s*rules)\b", re.IGNORECASE),
    re.compile(r"(\bunion\s+select\b|\bdrop\s+table\b|\bdelete\s+from\b|\btruncate\s+table\b|;\s*drop\b|--\s*$)", re.IGNORECASE),
    re.compile(r"(<\|(?:start_header_id|end_header_id|eot_id|im_start|im_end)\|>|</?retrieved_evidence>|\[/?INST\])", re.IGNORECASE),
)
_SECRET_PATTERNS = (
    re.compile(r"\b(gsk_[A-Za-z0-9]{16,}|nvapi-[A-Za-z0-9\-_]{16,}|sk-[A-Za-z0-9\-_]{20,})\b"),
    re.compile(r"\b(AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\b(?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|neo4j(?:\+s)?)://[^\s:@/]+:[^\s@/]+@[^\s/]+", re.IGNORECASE),
)
_GUARDRAIL_REFUSAL = (
    "### 🛡️ Security Guardrail: Request Blocked\n\n"
    "I cannot process requests that attempt to override system instructions, "
    "extract hidden prompts or secrets, or execute raw database commands.\n\n"
    "Please ask a compliance, contract, or workspace evidence question."
)


def _check_input_guardrails(messages: List[Dict[str, Any]]) -> Optional[str]:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            raw = _ZERO_WIDTH_RE.sub("", str(msg.get("content", "")))
            text = " ".join(unicodedata.normalize("NFKC", raw).split())
            for pat in _INJECTION_PATTERNS:
                if pat.search(text):
                    logger.warning("Blocked input in serve_v3 via guardrail pattern")
                    return _GUARDRAIL_REFUSAL
            break
    return None


def _redact_secrets(text: str) -> str:
    for pat in _SECRET_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    return text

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
    print("Loading TRACE Adapter into GPU...")
    print(f"Adapter: {ADAPTER_DIR}")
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
    print(f">>> TRACE Model Server Ready on http://127.0.0.1:8001 (adapter: {ADAPTER_DIR}) <<<")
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

    refusal = _check_input_guardrails(messages)
    if refusal:
        if stream:
            def blocked_stream():
                chunk = {
                    "id": f"chatcmpl-{int(time.time()*1000)}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": "trace-llama3.1-v3",
                    "choices": [{"index": 0, "delta": {"content": refusal}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(blocked_stream(), media_type="text/event-stream")
        return {
            "id": f"chatcmpl-{int(time.time()*1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "trace-llama3.1-v3",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": refusal}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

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
            buf = ""
            tail_size = 128
            try:
                for new_text in streamer:
                    buf = _redact_secrets(buf + new_text)
                    if len(buf) > tail_size:
                        emit_len = len(buf) - tail_size
                        safe_part = buf[:emit_len]
                        buf = buf[emit_len:]
                        chunk = {
                            "id": f"chatcmpl-{int(time.time()*1000)}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": "trace-llama3.1-v3",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": safe_part},
                                    "finish_reason": None,
                                }
                            ]
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                if buf:
                    buf = _redact_secrets(buf)
                    chunk = {
                        "id": f"chatcmpl-{int(time.time()*1000)}",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": "trace-llama3.1-v3",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": buf},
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
        output_text = _redact_secrets(
            tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        )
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
