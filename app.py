# filepath: app.py
import os, json, time, threading
from typing import List, Dict, Any, Generator, Optional
from fastapi import FastAPI, Request, Header
from fastapi.responses import JSONResponse, StreamingResponse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

# ====== 설정 ======
MODEL_PATH = os.environ.get("MODEL_PATH", "/vagrant/llm-app/models/Qwen2.5-Coder-7B-Instruct")
DEFAULT_MODEL_ID = os.environ.get("DEFAULT_MODEL_ID", "Qwen/Qwen2.5-Coder-7B-Instruct")
LANG_RULE = "모든 답변은 **한국어로만** 작성하세요. 가능한 한 간결하게, 코드 블록은 언어 태그를 포함해 주세요."

app = FastAPI(title="Local OpenAI-Compatible Chat API")

def now() -> int:
    return int(time.time())

# ====== 모델 로드 ======
print(f"[LOAD] loading model from {MODEL_PATH}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map={"": "cuda:0"} if torch.cuda.is_available() else {"": "cpu"},
    low_cpu_mem_usage=True,
    local_files_only=True,
)
model.eval()
print("[LOAD] model ready.")

# ====== 유틸: 메시지 정규화/언어 규칙/프롬프트 ======
def _extract_text(content: Any) -> str:
    """
    OpenAI 스타일 content가 문자열 또는 파트 배열일 수 있음.
    배열이면 type=="text" 만 취합.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            t = p.get("type")
            if t == "text":
                parts.append(p.get("text", ""))
            # 이미지 등은 무시(비전 미지원 가정)
        return "\n".join(parts)
    return str(content) if content is not None else ""

def normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for m in messages:
        role = m.get("role")
        text = _extract_text(m.get("content", ""))
        if role in ("system", "user", "assistant"):
            out.append({"role": role, "content": text})
    return out

def inject_language_rule(msgs: List[Dict[str, str]]) -> List[Dict[str, str]]:
    # 첫 system에 병합, 없으면 새로 추가
    out = msgs[:]
    for i, m in enumerate(out):
        if m["role"] == "system":
            merged = (m.get("content") or "").strip()
            if LANG_RULE not in merged:
                merged = (merged + "\n\n" + LANG_RULE).strip()
            out[i] = {"role": "system", "content": merged}
            break
    else:
        out.insert(0, {"role": "system", "content": LANG_RULE})
    return out

def build_prompt_with_template(msgs: List[Dict[str, str]]) -> str:
    # 우선 chat template 시도 → 없으면 간단 포맷 사용
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False
            )
        except Exception:
            pass
    # fallback (아주 단순)
    sys = ""
    turns = []
    for m in msgs:
        if m["role"] == "system":
            sys = m["content"].strip()
        elif m["role"] == "user":
            turns.append(f"User: {m['content'].strip()}")
        elif m["role"] == "assistant":
            turns.append(f"Assistant: {m['content'].strip()}")
    pre = f"System: {sys}\n\n" if sys else ""
    conv = "\n".join(turns)
    return pre + conv + ("\nAssistant: " if not conv.endswith("Assistant: ") else "")

def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))

# ====== 생성기 ======
@torch.inference_mode()
def generate_once(prompt: str, max_new_tokens: int, temperature: float, top_p: float, stop: Optional[List[str]]) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    output_ids = model.generate(
        **inputs,
        do_sample=bool(temperature and temperature > 0),
        temperature=temperature if temperature is not None else 0.2,
        top_p=top_p if top_p is not None else 0.95,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    if stop:
        for s in stop:
            if s:
                idx = text.find(s)
                if idx >= 0:
                    text = text[:idx]
                    break
    return text

def stream_generate(prompt: str, max_new_tokens: int, temperature: float, top_p: float, stop: Optional[List[str]]) -> Generator[str, None, None]:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        **inputs,
        streamer=streamer,
        do_sample=bool(temperature and temperature > 0),
        temperature=temperature if temperature is not None else 0.2,
        top_p=top_p if top_p is not None else 0.95,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()

    acc = ""
    for piece in streamer:
        acc += piece
        if stop:
            cut = False
            for s in stop:
                if s and s in acc:
                    acc = acc.split(s, 1)[0]
                    cut = True
                    break
            if cut:
                break
        yield piece
    thread.join()

# ====== OpenAI 호환 엔드포인트 ======
@app.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: str | None = Header(None)):
    body = await request.json()
    model_id = body.get("model", DEFAULT_MODEL_ID)

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return JSONResponse(status_code=400, content={"error": {"message": "`messages` must be a non-empty array"}})

    # 파라미터 정규화
    temperature = float(body.get("temperature", 0.2))
    top_p = float(body.get("top_p", 0.95))
    max_new_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 512)
    stream = bool(body.get("stream", False))
    stop = body.get("stop") or body.get("stop_sequences")
    if isinstance(stop, str):
        stop = [stop]

    # 메시지 정규화 + 한국어 규칙 주입 + 템플릿 적용
    msgs = inject_language_rule(normalize_messages(messages))
    prompt = build_prompt_with_template(msgs)
    created = now()

    if not stream:
        completion = generate_once(prompt, max_new_tokens, temperature, top_p, stop)
        usage = {
            "prompt_tokens": count_tokens(prompt),
            "completion_tokens": count_tokens(completion),
            "total_tokens": count_tokens(prompt) + count_tokens(completion),
        }
        return {
            "id": f"chatcmpl-local-{int(time.time()*1000)}",
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": completion},
                "finish_reason": "stop"
            }],
            "usage": usage
        }

    # ==== SSE 스트리밍 ====
    def sse() -> Generator[bytes, None, None]:
        cid = f"chatcmpl-local-{int(time.time()*1000)}"

        # 첫 청크: role만(일부 클라이언트가 content를 비워두길 기대)
        first = {
            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]
        }
        yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n".encode("utf-8")

        # 토큰 스트림
        for token in stream_generate(prompt, max_new_tokens, temperature, top_p, stop):
            chunk = {
                "id": cid, "object": "chat.completion.chunk", "created": now(), "model": model_id,
                "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}]
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")

        # 종료 청크(+ [DONE])
        end = {
            "id": cid, "object": "chat.completion.chunk", "created": now(), "model": model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        }
        yield f"data: {json.dumps(end, ensure_ascii=False)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",  # nginx 등 프록시 버퍼링 방지
    }
    return StreamingResponse(sse(), media_type="text/event-stream", headers=headers)

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id": DEFAULT_MODEL_ID,
            "object": "model",
            "created": now(),
            "owned_by": "local"
        }]
    }

@app.get("/healthz")
async def healthz():
    return {"ok": True, "device": str(next(iter(model.parameters())).device)}
