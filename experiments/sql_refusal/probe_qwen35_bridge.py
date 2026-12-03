"""Probe TransformerLens Bridge loading of a Qwen3.5 checkpoint."""

import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Hugging Face model id or saved checkpoint directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--forward", action="store_true", help="Also test one short cached forward pass")
    parser.add_argument("--ibcircuit", action="store_true", help="Test CircuitKIT IBCircuit MLP hooks and gradients")
    parser.add_argument("--sql-batch", action="store_true", help="Test one full-answer SQL discovery batch")
    parser.add_argument("--scope", choices=("mlp", "heads", "both"), default="mlp")
    args = parser.parse_args()
    source = str(Path(args.model).resolve()) if Path(args.model).is_dir() else args.model
    if args.ibcircuit or args.sql_batch:
        import circuitkit as ck
    from transformer_lens.model_bridge import TransformerBridge

    # Existing CircuitKIT path, retained for comparison:
    # import circuitkit as ck
    # model = ck.load_model(source, dtype="float32", device=args.device, algorithm="ibcircuit")

    bridge = TransformerBridge.boot_transformers(
        source, device=args.device, dtype=torch.float32, load_weights=True,
    )
    bridge.eval()
    print(f"Loaded: {source}")
    print(f"Bridge type: {type(bridge).__name__}")
    print(f"Model type: {type(bridge.model).__name__}")
    print(f"Adapter type: {type(bridge.adapter).__name__}")
    print(f"Parameter count: {sum(p.numel() for p in bridge.parameters()):,}")
    if args.forward:
        with torch.inference_mode():
            logits, cache = bridge.run_with_cache(
                "Hello", names_filter=lambda name: "hook_resid_post" in name,
            )
        print(f"Logits shape: {tuple(logits.shape)}")
        print(f"Cached residual hooks: {len(cache)}")
    if args.ibcircuit or args.sql_batch:
        import gc
        from circuitkit.backends.ibcircuit.model_wrapper import IBHookedTransformer

        del bridge
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model = ck.load_model(source, dtype="float32", device=args.device, algorithm="ibcircuit")
        if args.ibcircuit:
            tokens = model.tokenizer(["Hello", "Hello"], return_tensors="pt")["input_ids"].to(args.device)
            ib = IBHookedTransformer(model, batch_size=2, device=args.device, scope=args.scope, level="node")
            output, _, bottleneck = ib.forward_with_ib(tokens)
            (output.logits[:, -1, 0].sum() + bottleneck).backward()
            print(f"IBCircuit logits shape: {tuple(output.logits.shape)}")
            print(f"IBCircuit MLP gates: {len(ib.mlp_ib_weights)}")
            print(f"IBCircuit attention gates: {len(ib.attn_ib_weights)}")
            print(f"IBCircuit gate gradient: {ib.mlp_ib_weights[0].grad is not None}")
        if args.sql_batch:
            from types import SimpleNamespace
            from discover_sql import fit_batch

            rows = [
                dict(context="CREATE TABLE t (x INT);", question="List x.", answer="SELECT x FROM t;"),
                dict(context="CREATE TABLE t (x INT);", question="Count rows.", answer="SELECT COUNT(*) FROM t;"),
            ]
            scores, diagnostics = fit_batch(model, rows, SimpleNamespace(
                device=args.device, scope="mlp", loss="ce", steps=1, lr=0.05, beta=0.01,
            ), {})
            print(f"SQL answer tokens: {diagnostics['sql_tokens']}")
            print(f"SQL component scores: {len(scores)}")


if __name__ == "__main__":
    main()
