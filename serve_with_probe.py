#!/usr/bin/env python
"""OpenAI-compatible server with mid-generation confidence monitoring.

Serves a HuggingFace model via /v1/chat/completions (streaming).
Every CHECK_EVERY tokens, reads hidden states and scores confidence
via a contrastive "correctness direction" probe (Ribeiro et al. 2025).

When confidence drops below threshold:
  1. Stops generation
  2. Appends a gentle nudge to the response
  3. Disarms the probe for the next turn (so recovery isn't interrupted)
  4. Re-arms after the recovery turn completes

Usage:
  python serve_with_probe.py --model Qwen/Qwen2.5-Coder-7B-Instruct
  python serve_with_probe.py --model Qwen/Qwen2.5-Coder-7B-Instruct --probe probe_direction.pt
"""

import argparse
import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager

import torch
import numpy as np
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CHECK_EVERY = 64          # check probe every N tokens
CONFIDENCE_THRESHOLD = 0.4  # below this = "not confident"
NUDGE_MESSAGE = (
    "\n\nHmm, I'm not fully confident in that approach. "
    "Let me step back and reason through this more carefully, "
    "and verify with documentation or tests before continuing."
)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

model = None
tokenizer = None
collector = None
probe_direction = None  # [d_model] tensor — the correctness direction
probe_layer = None
probe_armed = True       # disarms after firing, re-arms on next fresh request
probe_enabled = True     # master switch


# ---------------------------------------------------------------------------
# Activation collector (same as step27)
# ---------------------------------------------------------------------------

class ActivationCollector:
    def __init__(self, model_obj):
        self.cache = {}
        self.hooks = []
        self.enabled = False
        for i, layer in enumerate(model_obj.model.layers):
            h = layer.register_forward_hook(self._make_hook(i))
            self.hooks.append(h)

    def _make_hook(self, idx):
        def hook_fn(module, input, output):
            if not self.enabled:
                return
            h = output[0] if isinstance(output, tuple) else output
            self.cache[idx] = h[:, -1, :].detach().cpu().float()
        return hook_fn

    def get_acts(self, layer):
        return self.cache[layer].squeeze(0)  # [d_model]

    def clear(self):
        self.cache.clear()

    def enable(self):
        self.enabled = True

    def disable(self):
        self.enabled = False


# ---------------------------------------------------------------------------
# Contrastive probe (Ribeiro-style)
# ---------------------------------------------------------------------------

def compute_correctness_direction(pass_acts, fail_acts, layer):
    """Compute the correctness direction from contrastive pairs.

    Args:
        pass_acts: list of [n_layers, d_model] tensors (correct code)
        fail_acts: list of [n_layers, d_model] tensors (incorrect code)
        layer: which layer to use

    Returns: [d_model] unit vector pointing from fail→pass
    """
    pass_vecs = torch.stack([a[layer] for a in pass_acts]).float()
    fail_vecs = torch.stack([a[layer] for a in fail_acts]).float()

    mean_pass = pass_vecs.mean(dim=0)
    mean_fail = fail_vecs.mean(dim=0)
    direction = mean_pass - mean_fail
    direction = direction / direction.norm()
    return direction


def score_confidence(hidden_state, direction, pass_mean, fail_mean):
    """Score a hidden state on the correctness direction.

    Returns a float in [0, 1] where 1 = confident (close to pass centroid).
    Uses sigmoid of the projection, centered between pass and fail means.
    """
    midpoint = (pass_mean + fail_mean) / 2
    centered = hidden_state.float() - midpoint
    projection = torch.dot(centered, direction).item()

    # Scale: distance between pass and fail means along the direction
    scale = torch.dot(pass_mean - fail_mean, direction).item()
    if abs(scale) < 1e-8:
        return 0.5

    # Normalize to [-1, 1] range, then sigmoid to [0, 1]
    normalized = projection / (abs(scale) / 2)
    confidence = 1.0 / (1.0 + np.exp(-normalized))
    return float(confidence)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(model_name, dtype="bfloat16"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {model_name}...")
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    dt = getattr(torch, dtype)
    m = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=dt, device_map="auto", trust_remote_code=True,
    )
    m.eval()
    n_layers = len(m.model.layers)
    d_model = m.config.hidden_size
    print(f"Loaded: {n_layers} layers, d_model={d_model}")
    return m, tok, n_layers, d_model


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str = ""
    messages: list[ChatMessage]
    max_tokens: int = Field(default=2048, alias="max_tokens")
    temperature: float = 0.0
    stream: bool = True
    # Probe control
    probe_armed_override: bool | None = None  # client can force arm/disarm

class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "local"


# ---------------------------------------------------------------------------
# Generation with probe monitoring
# ---------------------------------------------------------------------------

def generate_with_monitor(messages, max_tokens=2048, temperature=0.0):
    """Token-by-token generation with mid-gen confidence monitoring.

    Yields (token_text, finished, interrupted) tuples.
    """
    global probe_armed

    try:
        formatted = tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages],
            tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        formatted = tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages],
            tokenize=False, add_generation_prompt=True,
        )

    input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to(
        next(model.parameters()).device
    )

    past_kv = None
    current_input = input_ids
    collector.disable()

    for step in range(max_tokens):
        # Enable collector only at check steps when probe is armed
        is_check = (step > 0 and step % CHECK_EVERY == 0
                    and probe_armed and probe_enabled
                    and probe_direction is not None)

        if is_check:
            collector.enable()
            collector.clear()

        with torch.no_grad():
            out = model(current_input, past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values

        if temperature > 0:
            probs = torch.softmax(out.logits[:, -1, :] / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        token_text = tokenizer.decode(next_token[0], skip_special_tokens=True)

        # Check probe at checkpoint
        if is_check:
            acts = collector.get_acts(probe_layer)
            confidence = score_confidence(
                acts, probe_direction, probe_pass_mean, probe_fail_mean
            )
            collector.disable()

            if confidence < CONFIDENCE_THRESHOLD:
                # Fire! Interrupt generation.
                probe_armed = False  # disarm for recovery turn
                yield token_text, False, True  # interrupted
                return

        current_input = next_token

        if next_token.item() == tokenizer.eos_token_id:
            yield "", True, False
            return

        yield token_text, False, False

    yield "", True, False  # hit max tokens


# ---------------------------------------------------------------------------
# SSE streaming helpers
# ---------------------------------------------------------------------------

def make_chunk(request_id, model_name, content=None, finish_reason=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    if finish_reason:
        delta["role"] = "assistant"

    chunk = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }
    return f"data: {json.dumps(chunk)}\n\n"


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(title="Probe Monitor Server", lifespan=lifespan)


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": args.model, "object": "model", "owned_by": "local"}],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    global probe_armed

    # Client can override arm state
    if request.probe_armed_override is not None:
        probe_armed = request.probe_armed_override

    request_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    model_name = request.model or args.model

    if not request.stream:
        # Non-streaming: collect full response
        tokens = []
        interrupted = False
        for tok, finished, inter in generate_with_monitor(
            request.messages, request.max_tokens, request.temperature
        ):
            if inter:
                interrupted = True
                tokens.append(tok)
                break
            tokens.append(tok)
            if finished:
                break

        content = "".join(tokens)
        if interrupted:
            content += NUDGE_MESSAGE

        return {
            "id": request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": len(tokens),
                      "total_tokens": len(tokens)},
        }

    # Streaming response
    async def stream():
        # Initial role chunk
        yield make_chunk(request_id, model_name, content="")

        interrupted = False
        for tok, finished, inter in generate_with_monitor(
            request.messages, request.max_tokens, request.temperature
        ):
            if inter:
                interrupted = True
                if tok:
                    yield make_chunk(request_id, model_name, content=tok)
                # Inject nudge
                yield make_chunk(request_id, model_name, content=NUDGE_MESSAGE)
                yield make_chunk(request_id, model_name, finish_reason="stop")
                yield "data: [DONE]\n\n"
                return

            if finished:
                yield make_chunk(request_id, model_name, finish_reason="stop")
                yield "data: [DONE]\n\n"
                return

            if tok:
                yield make_chunk(request_id, model_name, content=tok)
                await asyncio.sleep(0)  # yield control for streaming

        yield make_chunk(request_id, model_name, finish_reason="stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/v1/probe/arm")
async def arm_probe():
    global probe_armed
    probe_armed = True
    return {"status": "armed"}


@app.post("/v1/probe/disarm")
async def disarm_probe():
    global probe_armed
    probe_armed = False
    return {"status": "disarmed"}


@app.get("/v1/probe/status")
async def probe_status():
    return {
        "armed": probe_armed,
        "enabled": probe_enabled,
        "has_direction": probe_direction is not None,
        "layer": probe_layer,
        "threshold": CONFIDENCE_THRESHOLD,
        "check_every": CHECK_EVERY,
    }


# ---------------------------------------------------------------------------
# Calibration: collect contrastive pairs and train probe
# ---------------------------------------------------------------------------

@app.post("/v1/probe/calibrate")
async def calibrate_probe():
    """Run calibration: generate solutions for HumanEval problems,
    collect hidden states, compute correctness direction."""
    global probe_direction, probe_layer, probe_pass_mean, probe_fail_mean

    from lib.code_benchmarks import load_humaneval, extract_code, run_code_with_tests

    items = load_humaneval()[:50]  # first 50 for calibration
    device = next(model.parameters()).device

    pass_acts = []
    fail_acts = []

    for idx, item in enumerate(items):
        prompt = (
            "Complete the following Python function. "
            "Return ONLY the function body, no explanation.\n\n"
            f"{item['prompt']}"
        )
        messages = [ChatMessage(role="user", content=prompt)]

        try:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )

        input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to(device)

        # Generate
        with torch.no_grad():
            out = model.generate(
                input_ids, max_new_tokens=1024, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_text = tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)

        # Post-gen activation extraction
        collector.enable()
        collector.clear()
        full_ids = tokenizer(
            formatted + gen_text, return_tensors="pt"
        ).input_ids.to(device)
        with torch.no_grad():
            model(full_ids)
        collector.disable()

        n_layers = len(model.model.layers)
        acts = torch.stack([collector.cache[i].squeeze(0) for i in range(n_layers)])

        # Test
        code = extract_code(gen_text, item["entry_point"], item["benchmark"])
        result = run_code_with_tests(code, item)

        if result["passed"]:
            pass_acts.append(acts)
        else:
            fail_acts.append(acts)

        status = "PASS" if result["passed"] else "FAIL"
        print(f"  [{idx+1}/{len(items)}] {item['id']}: {status}")

    print(f"\nCalibration: {len(pass_acts)} pass, {len(fail_acts)} fail")

    if len(pass_acts) < 3 or len(fail_acts) < 3:
        return {"error": "Need at least 3 pass and 3 fail examples",
                "n_pass": len(pass_acts), "n_fail": len(fail_acts)}

    # Find best layer by separation
    pass_stack = torch.stack(pass_acts)   # [n_pass, n_layers, d_model]
    fail_stack = torch.stack(fail_acts)   # [n_fail, n_layers, d_model]
    n_layers = pass_stack.shape[1]

    best_sep = -1
    best_layer = n_layers // 2  # default to middle

    for layer in range(n_layers):
        p_mean = pass_stack[:, layer].float().mean(dim=0)
        f_mean = fail_stack[:, layer].float().mean(dim=0)
        direction = p_mean - f_mean
        direction = direction / direction.norm()

        p_proj = torch.stack([torch.dot(a[layer].float() - f_mean, direction)
                              for a in pass_acts])
        f_proj = torch.stack([torch.dot(a[layer].float() - f_mean, direction)
                              for a in fail_acts])

        sep = (p_proj.mean() - f_proj.mean()).abs().item()
        if sep > best_sep:
            best_sep = sep
            best_layer = layer

    # Compute direction at best layer
    probe_layer = best_layer
    p_mean = pass_stack[:, probe_layer].float().mean(dim=0)
    f_mean = fail_stack[:, probe_layer].float().mean(dim=0)
    probe_direction = (p_mean - f_mean)
    probe_direction = probe_direction / probe_direction.norm()
    probe_pass_mean = p_mean
    probe_fail_mean = f_mean

    # Save
    save_path = os.path.join(os.path.dirname(__file__), "probe_direction.pt")
    torch.save({
        "direction": probe_direction,
        "pass_mean": probe_pass_mean,
        "fail_mean": probe_fail_mean,
        "layer": probe_layer,
        "n_pass": len(pass_acts),
        "n_fail": len(fail_acts),
        "separation": best_sep,
    }, save_path)

    print(f"Probe trained: layer={probe_layer}, separation={best_sep:.4f}")
    return {
        "status": "calibrated",
        "layer": probe_layer,
        "separation": round(best_sep, 4),
        "n_pass": len(pass_acts),
        "n_fail": len(fail_acts),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global model, tokenizer, collector, probe_direction, probe_layer
    global probe_pass_mean, probe_fail_mean, args

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--probe", type=str, default=None,
                        help="Path to pre-trained probe_direction.pt")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--check-every", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()

    global CHECK_EVERY, CONFIDENCE_THRESHOLD
    CHECK_EVERY = args.check_every
    CONFIDENCE_THRESHOLD = args.threshold

    model, tokenizer, n_layers, d_model = load_model_and_tokenizer(
        args.model, args.dtype
    )
    collector = ActivationCollector(model)

    # Load pre-trained probe if available
    if args.probe and os.path.exists(args.probe):
        data = torch.load(args.probe, weights_only=False)
        probe_direction = data["direction"]
        probe_pass_mean = data["pass_mean"]
        probe_fail_mean = data["fail_mean"]
        probe_layer = data["layer"]
        print(f"Loaded probe: layer={probe_layer}")
    else:
        print("No probe loaded. Run POST /v1/probe/calibrate to train one.")
        probe_pass_mean = torch.zeros(d_model)
        probe_fail_mean = torch.zeros(d_model)

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
