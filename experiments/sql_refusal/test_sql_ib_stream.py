"""Offline numerical checks against full-sequence CircuitKIT backpropagation."""
import tempfile
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from circuitkit.backends.ibcircuit.model_wrapper import IBHookedTransformer
from transformer_lens import HookedTransformer, HookedTransformerConfig

from sql_ib_stream import (backward_chunks, forward_kwargs, generate_trajectories,
                           pack_sample, prepare_teacher, projected_forward, fit_generated_batch,
                           trained_node_scores)
from qwen35_bridge_compat import install_qwen35_bridge_compat


def tokenizer():
    backend = Tokenizer(models.WordLevel({str(i): i for i in range(16)}, unk_token="0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="0", eos_token="1", pad_token="0")
    tok.chat_template = "{{ messages[0]['content'] }}"
    return tok


def legacy_model():
    model = HookedTransformer(HookedTransformerConfig(
        n_layers=2, n_heads=2, d_model=16, d_head=8, d_mlp=32,
        n_ctx=128, d_vocab=16, act_fn="relu", device="cpu", seed=7,
    ), tokenizer=tokenizer())
    return model.eval()


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def check_model(self, model, expect_inactive_heads=False):
        prompts = [[2, 3, 4], [5, 6]]
        samples = [[[7, 8, 9, 10, 11, 12, 1], [4, 1]], [[8, 9, 1], [7, 8, 9, 10, 1]]]
        for scope in ("mlp", "heads", "both"):
            torch.manual_seed(11)
            ref = IBHookedTransformer(model, 2, "cpu", scope=scope)
            initial = [p.detach().clone() for p in ref.get_trainable_parameters()]
            opt = torch.optim.Adam(ref.get_trainable_parameters(), lr=0.05)
            torch.manual_seed(123)
            loss_value = comp_value = 0.
            for responses in samples:
                tokens, attention = pack_sample(prompts, responses, 0, "cpu")
                with torch.no_grad():
                    clean = model(tokens, **forward_kwargs(model, attention)).float().log_softmax(-1)
                output, _, compression = ref.forward_with_ib(tokens, **forward_kwargs(model, attention))
                loss = sum(F.kl_div(
                    output.logits[i, len(p)-1:len(p)-1+len(r)].float().log_softmax(-1),
                    clean[i, len(p)-1:len(p)-1+len(r)], reduction="none", log_target=True,
                ).sum(-1).mean() for i, (p, r) in enumerate(zip(prompts, responses))) / 2 / len(samples)
                (loss + 0.01 * compression / len(samples)).backward()
                loss_value += float(loss.detach())
                comp_value += float(compression.detach()) / len(samples)
            grads = [p.grad.clone() if p.grad is not None else None
                     for p in ref.get_trainable_parameters()]
            scores, inactive = trained_node_scores(ref)
            self.assertTrue(all(name not in scores for name in inactive))
            if expect_inactive_heads and scope in ("heads", "both"):
                self.assertTrue(any(name.startswith("A0.") for name in inactive))
            torch.nn.utils.clip_grad_norm_(ref.get_trainable_parameters(), 1.0)
            opt.step()
            updated = [p.detach().clone() for p in ref.get_trainable_parameters()]
            for size in (1, 5, 20):
                args = SimpleNamespace(max_tokens=size, device="cpu")
                prepared, _ = prepare_teacher(model, prompts, samples, args)
                ib = IBHookedTransformer(model, 2, "cpu", scope=scope)
                with torch.no_grad():
                    for p, value in zip(ib.get_trainable_parameters(), initial):
                        p.copy_(value)
                opt = torch.optim.Adam(ib.get_trainable_parameters(), lr=0.05)
                torch.manual_seed(123)
                behavior, compression = backward_chunks(model, ib, prompts, prepared, size, 0.01)
                self.assertAlmostEqual(behavior, loss_value, places=6)
                self.assertAlmostEqual(compression, comp_value, places=6)
                for p, grad in zip(ib.get_trainable_parameters(), grads):
                    if grad is None:
                        self.assertIsNone(p.grad)
                    else:
                        torch.testing.assert_close(p.grad, grad, atol=2e-7, rtol=2e-4)
                torch.nn.utils.clip_grad_norm_(ib.get_trainable_parameters(), 1.0)
                opt.step()
                for p, value in zip(ib.get_trainable_parameters(), updated):
                    torch.testing.assert_close(p, value, atol=2e-6, rtol=2e-5)
                self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))

    def test_legacy_equivalence(self):
        self.check_model(legacy_model())

    def check_qwen35(self, layer_types):
        from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
        from transformer_lens.model_bridge import TransformerBridge
        config = Qwen3_5TextConfig(
            vocab_size=16, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=8,
            linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=2,
            layer_types=layer_types,
            rope_parameters={"rope_type": "default", "rope_theta": 10000., "partial_rotary_factor": 1.0},
            eos_token_id=1, pad_token_id=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            Qwen3_5ForCausalLM(config).save_pretrained(tmp)
            tokenizer().save_pretrained(tmp)
            model = TransformerBridge.boot_transformers(tmp, device="cpu", dtype=torch.float32)
            install_qwen35_bridge_compat()
            model(torch.tensor([[2, 3], [4, 5]]), use_cache=False)
            self.check_model(model.eval(), expect_inactive_heads="linear_attention" in layer_types)

    def test_qwen35_bridge_equivalence(self):
        self.check_qwen35(["full_attention", "full_attention"])

    def test_qwen35_hybrid_bridge_equivalence(self):
        self.check_qwen35(["linear_attention", "full_attention"])

    def test_projection_and_sampling(self):
        model = legacy_model()
        tokens = torch.tensor([[2, 3, 4], [5, 6, 7]])
        positions = torch.tensor([[0, 2], [1, 2]])
        full = model(tokens)
        actual = projected_forward(model, tokens, torch.ones_like(tokens), positions)
        torch.testing.assert_close(actual, full[torch.arange(2)[:, None], positions])
        torch.testing.assert_close(model(tokens), full)  # projection hook removed
        args = SimpleNamespace(device="cpu", seed=9, num_samples=2, max_new_tokens=7, temperature=1.)
        state = torch.random.get_rng_state()
        first = generate_trajectories(model, [[2, 3], [4]], args)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(first, generate_trajectories(model, [[2, 3], [4]], args))
        for sample in first:
            for response in sample:
                self.assertTrue(1 <= len(response) <= 7)
                self.assertTrue(len(response) == 7 or response[-1] == 1)
        args.temperature = 0
        args.max_new_tokens = 1
        greedy = generate_trajectories(model, [[2, 3]], args)
        self.assertEqual(greedy[0][0][0], int(model(torch.tensor([[2, 3]]))[0, -1].argmax()))

    def test_generated_training(self):
        model = legacy_model()
        args = SimpleNamespace(device="cpu", scope="both", steps=2, lr=0.05, beta=0.01,
                               max_tokens=2, max_new_tokens=4, temperature=1., num_samples=2, seed=4)
        scores, info = fit_generated_batch(model, ["2 3", "4 5"], args, {}, lambda r: r)
        self.assertEqual(len(scores), 6)
        self.assertEqual(len(info["history"]), 2)
        self.assertEqual(len(info["trajectories"]), 2)
        self.assertTrue(all(torch.isfinite(torch.tensor(h["behavior"])) for h in info["history"]))


if __name__ == "__main__":
    unittest.main()
