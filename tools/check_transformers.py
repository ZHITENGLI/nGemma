"""Write a real BF16 safetensors file, export, reload with stock Transformers.

No downloaded weights. Keep real layer order, sharing and scale sequences.
Shrink the hidden width, head sizes, MLP and vocab for a fast numerical test.
"""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import transformers as tx
from safetensors.torch import load_file, save_file

from ngemma import SPECS, NGemma, Scales, export
from ngemma.checkpoint import PREFIX
from ngemma.export import StorageView


def fixture(path, g):
    ple = g.stride == 5
    sparse = g.stride == 7
    c = tx.Gemma4TextConfig(
        vocab_size=103,
        hidden_size=g.width,
        intermediate_size=96,
        num_hidden_layers=g.n,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        sliding_window=8,
        num_kv_shared_layers=g.n - g.first_shared,
        max_position_embeddings=128,
        layer_types=[
            "full_attention" if (i + 1) % g.period == 0 else "sliding_attention"
            for i in range(g.n)
        ],
        vocab_size_per_layer_input=103,
        hidden_size_per_layer_input=256 if ple else 0,
        use_double_wide_mlp=ple,
        attention_k_eq_v=not ple,
        enable_moe_block=sparse,
        num_experts=128 if sparse else None,
        top_k_experts=8 if sparse else None,
        moe_intermediate_size=12 if sparse else None,
        tie_word_embeddings=True,
        attention_dropout=0.0,
        use_cache=True,
        final_logit_softcapping=30.0,
    )
    cfg = tx.Gemma4Config(text_config=c, vision_config=None, audio_config=None)
    cfg.save_pretrained(path)
    tx.GenerationConfig(temperature=1.0, top_k=64, top_p=0.95, do_sample=True).save_pretrained(
        path
    )
    base = tx.Gemma4ForConditionalGeneration(cfg)
    state = {
        PREFIX + k: v.detach().bfloat16().contiguous()
        for k, v in base.model.language_model.state_dict().items()
    }
    for i, kind in enumerate(c.layer_types):
        pre = PREFIX + f"layers.{i}.self_attn."
        d = c.global_head_dim if kind == "full_attention" else c.head_dim
        state[pre + "q_norm.weight"].fill_(float(g.q[i]))
        if i >= g.first_shared:
            # Released E-series shards retain unused weights skipped by HF.
            state[pre + "k_norm.weight"] = torch.empty(d, dtype=torch.bfloat16)
            for k in ("k", "v"):
                state[pre + k + "_proj.weight"] = torch.randn(2 * d, g.width).bfloat16()
        state[pre + "k_norm.weight"].fill_(float(g.k[i]))
        if sparse:
            root = PREFIX + f"layers.{i}.router."
            state[root + "scale"].copy_(torch.from_numpy(g.router[i]))
            state[root + "per_expert_scale"].copy_(torch.from_numpy(g.expert[i]))
    save_file(state, path / "model.safetensors", metadata={"format": "pt"})


def load_stock(path):
    model, details = tx.Gemma4ForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        attn_implementation="eager",
        dtype=torch.float32,
        output_loading_info=True,
    )
    for name in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys"):
        if details.get(name):
            raise AssertionError((name, details[name][:3]))
    assert (
        model.lm_head.weight.data_ptr()
        == model.model.language_model.embed_tokens.weight.data_ptr()
    )
    assert model.generation_config.temperature == 1.0
    assert model.config.text_config.rms_norm_eps == 1e-6
    return model.eval()


def observe(model, ids, sparse):
    """Track selected expert IDs as sets, as well as output logits."""
    routes = []

    def hook(module, inputs, result):
        routes.append(result[-1].detach().sort(dim=-1).values)

    handles = []
    if sparse:
        handles = [
            l.router.register_forward_hook(hook) for l in model.model.language_model.layers
        ]
    try:
        values = model(input_ids=ids, use_cache=False).logits
        assert torch.isfinite(values).all()
        return values, torch.stack(routes) if routes else torch.empty(0)
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def check(name):
    torch.manual_seed(982)
    n, _, stride, period, first = SPECS[name]
    with tempfile.TemporaryDirectory() as d, patch.dict(
        SPECS, {name: (n, 64, stride, period, first)}
    ):
        src, out = Path(d) / "original", Path(d) / "exported"
        src.mkdir()
        fixture(src, Scales(name))
        m = NGemma(src)
        view = StorageView(m)
        meta = export(m, out)
        ids = torch.randint(3, 103, (2, 19))
        packed = load_file(out / "model.safetensors")
        for key, v in packed.items():
            torch.testing.assert_close(
                v.float(), torch.from_numpy(view.read(key[len(PREFIX) :])), atol=0.0, rtol=0.0
            )
        model = load_stock(src)
        raw, routes = observe(model, ids, stride == 7)
        actual, actual_routes = observe(load_stock(out), ids, stride == 7)
        # Compare the reloaded shards against the independently loaded original
        # with every text weight replaced in memory at the export precision.
        for key, val in model.model.language_model.state_dict().items():
            val.copy_(torch.from_numpy(view.read(key)))
        expected, expected_routes = observe(model, ids, stride == 7)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(actual_routes, expected_routes, atol=0, rtol=0)
        return dict(
            model=name,
            width=64,
            layers=n,
            tensors=len(packed),
            changed=meta["affected_tensors"],
            max_abs_export_vs_simulation=float((actual - expected).abs().max()),
            max_abs_export_vs_original=float((actual - raw).abs().max()),
            changed_top_k_sets=int((actual_routes != routes).any(-1).sum())
            if stride == 7
            else None,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    tx.utils.logging.disable_progress_bar()
    print(json.dumps([check(name) for name in SPECS], indent=2))
