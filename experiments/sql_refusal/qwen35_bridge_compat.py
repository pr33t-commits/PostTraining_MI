"""Adapt Transformers 5.23 Qwen3.5 GDN attributes expected by TL Bridge 3.8."""


def install_qwen35_bridge_compat():
    """Supply the kernel attributes used by GatedDeltaNetBridge's prefill path.

    Transformers exposes these as module functions; TransformerLens 3.8 looks
    for them on each Qwen3_5GatedDeltaNet instance. Keep HF's native forward
    unchanged and use the same HF recurrence implementation in the Bridge.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    gated_delta = qwen.Qwen3_5GatedDeltaNet
    if not hasattr(gated_delta, "causal_conv1d_fn"):
        # TL's fallback is the same causal depthwise conv + SiLU used by HF.
        # Its optimized call uses `x=`, while HF's function expects
        # `hidden_states=`, so select TL's existing fallback deliberately.
        gated_delta.causal_conv1d_fn = None
    if not hasattr(gated_delta, "chunk_gated_delta_rule"):
        gated_delta.chunk_gated_delta_rule = staticmethod(qwen.torch_chunk_gated_delta_rule)
