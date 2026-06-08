"""Activation steering -- causal intervention during generation."""

import torch
import numpy as np
from sklearn.decomposition import PCA


def extract_direction(acts_a, acts_b, layer):
    """Extract the principal direction separating two conditions at a layer.

    Args:
        acts_a: Tensor[n_a, n_layers, d_model]
        acts_b: Tensor[n_b, n_layers, d_model]
        layer: which layer to extract from

    Returns: Tensor[d_model] (unit vector)
    """
    min_n = min(acts_a.shape[0], acts_b.shape[0])
    diff = (acts_a[:min_n, layer] - acts_b[:min_n, layer]).float().numpy()
    pca = PCA(n_components=1)
    pca.fit(diff)
    direction = torch.tensor(pca.components_[0], dtype=torch.float32)
    direction = direction / direction.norm()
    return direction


def mean_direction(acts_a, acts_b, layer):
    """Simple mean-difference direction (alternative to PCA)."""
    min_n = min(acts_a.shape[0], acts_b.shape[0])
    diff = (acts_a[:min_n, layer] - acts_b[:min_n, layer]).float().mean(dim=0)
    return diff / diff.norm()


def steer_and_generate(model, prompt, steering_vector, layer, alpha, max_tokens=50):
    """Generate tokens while adding a steering vector at a specific layer."""
    hook_name = f"blocks.{layer}.hook_resid_post"
    sv = steering_vector.to(model.cfg.device).to(model.cfg.dtype)

    tokens = model.to_tokens(prompt, prepend_bos=True)
    generated = []
    step_entropies = []

    with torch.no_grad():
        for _ in range(max_tokens):
            def steer_hook(value, hook):
                value[0, -1] = value[0, -1] + alpha * sv
                return value

            logits = model.run_with_hooks(
                tokens,
                fwd_hooks=[(hook_name, steer_hook)],
            )
            probs = torch.softmax(logits[0, -1].float(), dim=0)
            entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
            step_entropies.append(entropy)

            next_tok = logits[0, -1].argmax(dim=-1, keepdim=True)
            tok_str = model.to_string(next_tok)
            generated.append(tok_str)
            tokens = torch.cat([tokens, next_tok.unsqueeze(0)], dim=-1)

            if next_tok.item() == model.tokenizer.eos_token_id:
                break

    return "".join(generated), step_entropies


def sweep_alpha(model, prompts, steering_vector, layer, alphas, max_tokens=50):
    """Run steering across multiple alpha values."""
    results = []
    for prompt in prompts:
        for alpha in alphas:
            text, entropies = steer_and_generate(
                model, prompt, steering_vector, layer, alpha, max_tokens
            )
            results.append({
                "alpha": alpha,
                "prompt": prompt[:80],
                "text": text,
                "mean_entropy": float(np.mean(entropies)) if entropies else 0,
                "entropies": entropies,
            })
    return results
