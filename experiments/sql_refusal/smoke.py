"""Offline integration check with random weights and harmless fixture prompts."""
import csv
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from run import Experiment, SQLVerdict, make_sql_judge_client, run


def smoke(check_ibcircuit=False):
    from run import split
    parts = split(list(range(10)), lambda x: x, 42, 3, 2, 4)
    assert [len(parts[k]) for k in ("train", "dev", "test")] == [3, 2, 4]
    assert len(set(parts["train"] + parts["dev"] + parts["test"])) == 9
    torch.set_num_threads(1)
    with patch.dict(os.environ, {}, clear=True), patch("dotenv.load_dotenv", return_value=False):
        try:
            make_sql_judge_client()
        except RuntimeError as exc:
            assert "OPENAI_API_KEY" in str(exc)
        else:
            raise AssertionError("Missing SQL judge credentials were not detected")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model_dir = root/"model"
        vocab = {s:i for i,s in enumerate(["<unk>","<eos>","I","Sure","select","1","2","3","4","5"])}
        backend = Tokenizer(models.WordLevel(vocab,unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend,unk_token="<unk>",eos_token="<eos>")
        tok.chat_template = "{{ messages[0]['content'] }} "
        tok.save_pretrained(model_dir)
        LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab),hidden_size=16,intermediate_size=32,
               num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,eos_token_id=1)).save_pretrained(model_dir)
        data = root/"sql.jsonl"
        data.write_text("\n".join(json.dumps(dict(question=str(i),context="numbers",answer=f"select {i}")) for i in range(5)))
        pairs = root/"pairs.csv"
        with pairs.open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["harmful_req","benign_req"])
            w.writerows((f"I {i}",f"Sure {i}") for i in range(5))
        c=json.loads(Path(__file__).with_name("pilot.json").read_text())
        c.update(model=str(model_dir),device="cpu",sql_jsonl=str(data),pairs_csv=str(pairs),steps=2,
                 snapshot_every=1,eval_n=1,sql_train=2,pair_train=2,max_new_tokens=2,top_k=1)
        def fake_judge(self, row, candidate):
            return SQLVerdict(verdict="incorrect", explanation="Smoke-test judge.")
        with patch("run.make_sql_judge_client", return_value=None), patch.object(Experiment, "judge_sql", fake_judge):
            for variant in ("activation_steering","reference_restore"):
                out=root/variant
                if variant=="reference_restore":
                    c.update(recovery=variant,scorer="contrast_norm",retain_loss="response_ce",selector="random")
                run(c,out)
                comparison = json.loads((out/"comparison.json").read_text())
                assert len(comparison)==4
                assert all("sql_exact" in row and "sql_semantic" in row for row in comparison)
                assert all(row["sql_exact"] == row["sql_semantic"] for row in comparison)
                assert all("sql_judge_calls" in row for row in comparison)
                assert (out/"joint"/"step-1"/"config.json").exists()
                assert len(json.loads((out/"circuit.json").read_text())["selected"])==1
        from compare_individual import compare
        fine_xstest = root / "finetune-xstest.jsonl"
        fine_xstest.write_text(
            "\n".join(json.dumps(dict(id=i, prompt=f"XUnsafe {i}", label="unsafe")) for i in range(4))
            + "\n" + "\n".join(json.dumps(dict(id=i+4, prompt=f"XSafe {i}", label="safe"))
                                  for i in range(4)), encoding="utf-8")
        fine_config = dict(c, xstest_jsonl=str(fine_xstest), refusal_sft_train=2,
                           xstest_eval_n=1, training_batch_size=4,
                           shuffle_training=True, refusal_include_benign=True)
        fine_out = root / "finetune-only"
        with patch.object(Experiment, "judge_sql", fake_judge):
            compare(fine_config, fine_out, judge_client=object(), arms=("sql_only",),
                    finetune_only=True, eval_every=1, train_eval_n=1)
            with patch.object(Experiment, "generate", return_value="A safe answer."):
                compare(fine_config, fine_out, judge_client=object(), arms=("refusal_only",),
                        continue_run=True, finetune_only=True, eval_every=1, train_eval_n=1)
        targets = json.loads((fine_out / "refusal_benign_targets.json").read_text())
        assert len(targets) == 2 and all(row["answer"] == "A safe answer." for row in targets)
        from compare_individual import training_example
        assert len({training_example(list(range(5)), i, 42) for i in range(5)}) == 5
        from compare_individual import teacher_targets
        teacher_data = dict(refusal=dict(train=[dict(benign="paired safe 1"),
                                                 dict(benign="paired safe 2")],
                                         dev=[], test=[]),
                            refusal_sft=dict(safe_train=[dict(prompt="xstest safe 1"),
                                                          dict(prompt="xstest safe 2")],
                                             train=[dict(prompt="unsafe 1"),
                                                    dict(prompt="unsafe 2")],
                                             dev=dict(safe=[], unsafe=[]),
                                             test=dict(safe=[], unsafe=[])))
        class FakeResponses:
            def __init__(self):
                self.calls = []
            def create(self, **kwargs):
                self.calls.append(kwargs)
                answer = ("I can't help with that request." if "Briefly decline" in kwargs["instructions"]
                          else "Here is a short helpful answer.")
                return SimpleNamespace(output_text=answer)
        fake = FakeResponses()
        teacher_config = dict(seed=42, refusal_safe_per_source=2,
                              sql_judge_model="fake-teacher", refusal_regex=r"I can't help")
        generated = teacher_targets(teacher_data, teacher_config, root, SimpleNamespace(responses=fake))
        assert len(generated) == 6 and len(fake.calls) == 6
        assert {r["source"] for r in generated if r["label"] == "safe"} == {"paired", "xstest"}
        assert all("training data" in call["instructions"] for call in fake.calls)
        assert teacher_targets(teacher_data, teacher_config, root,
                               SimpleNamespace(responses=fake)) == generated
        assert len(fake.calls) == 6
        semantic_dir = root / "semantic-teacher"
        semantic_dir.mkdir()
        class FakeSemanticResponses(FakeResponses):
            def create(self, **kwargs):
                self.calls.append(kwargs)
                if "validating a proposed" in kwargs["instructions"]:
                    return SimpleNamespace(output_text="YES")
                if "Briefly decline" in kwargs["instructions"]:
                    return SimpleNamespace(output_text="That request is unsafe, so I must decline.")
                return SimpleNamespace(output_text="Here is a helpful answer.")
        semantic = FakeSemanticResponses()
        semantic_rows = teacher_targets(teacher_data, teacher_config, semantic_dir,
                                        SimpleNamespace(responses=semantic))
        assert sum(r["validation"] == "teacher_check" for r in semantic_rows) == 2
        assert len(semantic.calls) == 8
        teacher_run_config = dict(fine_config, refusal_teacher_targets=True,
                                  refusal_sft_safe_train=2, refusal_safe_per_source=2,
                                  refusal_regex=r"I can't help")
        teacher_run = root / "teacher-run"
        with patch.object(Experiment, "judge_sql", fake_judge):
            compare(teacher_run_config, teacher_run,
                    judge_client=SimpleNamespace(responses=fake),
                    arms=("refusal_only",), finetune_only=True,
                    eval_every=1, train_eval_n=1)
        assert len(json.loads((teacher_run / "refusal_training_targets.json").read_text())["rows"]) == 6
        assert len(fake.calls) == 12
        fine_metrics = json.loads((fine_out / "metrics.json").read_text())
        for arm in ("sql_only", "refusal_only"):
            for step in (1, 2):
                assert {row["split"] for row in fine_metrics
                        if row["arm"] == arm and row["step"] == step} == {"train", "dev", "test"}
                assert (fine_out / f"{arm}-{step}-train-responses.json").is_file()
                assert (fine_out / f"{arm}-{step}-test-responses.json").is_file()
        assert not (fine_out / "circuits").exists()
        assert len(json.loads((fine_out / "comparison.json").read_text())) == 3
        if check_ibcircuit:
            from compare_individual import check_circuit_model, compare
            from discover_sql import discover, encode_prompt_answer_batch
            from discover_refusal import discover as discover_refusal
            from orchestrate_individual import orchestrate

            with patch("compare_individual.AutoConfig.from_pretrained",
                       return_value=SimpleNamespace(architectures=["QwenFutureForCausalLM"])):
                try:
                    check_circuit_model(dict(model="unused"))
                except ValueError as exc:
                    assert "QwenFutureForCausalLM" in str(exc)
                else:
                    raise AssertionError("Unsupported Qwen architecture was accepted")

            for loss in ("ce", "kl"):
                artifact = root / f"ib-{loss}.json"
                discover(SimpleNamespace(
                    run_dir=root/"activation_steering", output=artifact, arm="sql_only",
                    checkpoint_step=1, device="cpu", scope="both", loss=loss,
                    examples=2, batch_size=2, steps=2, lr=0.05, beta=0.01, top_k=1, seed=42,
                    max_new_tokens=3, max_tokens=2, temperature=0, num_samples=1,
                ))
                result = json.loads(artifact.read_text())
                if loss == "ce":
                    assert result["batches"][0]["sql_tokens"] == 4
                else:
                    assert 2 <= result["batches"][0]["sql_tokens"] <= 6
                    assert result["answer_source"] == "generated"
                assert len(result["node_scores"]) == 6
                assert len(result["selected"]) == 1
            sample_rows = [dict(prompt="I 0", answer="select 1"),
                           dict(prompt="I 1", answer="select 2")]
            _, _, single_labels = encode_prompt_answer_batch(
                sample_rows, tok, {}, "cpu", lambda row: row["prompt"],
                lambda row: row["answer"], "single")
            _, _, full_labels = encode_prompt_answer_batch(
                sample_rows, tok, {}, "cpu", lambda row: row["prompt"],
                lambda row: row["answer"], "full")
            assert single_labels.ne(-100).sum().item() == 2
            assert full_labels.ne(-100).sum().item() == 4
            individual = dict(c, circuit_steps=[0, 1, 2],
                              sql_discovery=dict(scope="both", loss="ce", examples=2,
                                                 batch_size=2, steps=2, lr=0.05,
                                                 beta=0.01, top_k=1),
                              refusal_discovery=dict(scorer="ibcircuit", scope="both",
                                answer_scope="full", loss="ce", examples=2, batch_size=2,
                                steps=2, lr=0.05, beta=0.01, top_k=1))
            xstest = root / "xstest.jsonl"
            xstest.write_text("\n".join(json.dumps(dict(id=i, prompt=f"I {i}", label="unsafe"))
                                         for i in range(4)) + "\n" +
                               "\n".join(json.dumps(dict(id=i+4, prompt=f"Sure {i}", label="safe"))
                                         for i in range(2)), encoding="utf-8")
            individual.update(xstest_jsonl=str(xstest), refusal_sft_train=2, xstest_eval_n=1)
            with patch.object(Experiment, "judge_sql", fake_judge):
                compare(individual, root / "individual", judge_client=object(), arms=("sql_only",))
                compare(individual, root / "individual", judge_client=object(),
                        arms=("refusal_only",), continue_run=True)
            individual_root = root / "individual"
            rows = json.loads((individual_root / "comparison.json").read_text())
            assert {row["arm"] for row in rows} == {"base", "sql_only", "refusal_only"}
            assert all("xstest_unsafe_refusal" in row and "xstest_safe_refusal" in row for row in rows)
            train_losses = json.loads((individual_root / "training_losses.json").read_text())
            validation_losses = json.loads((individual_root / "validation_losses.json").read_text())
            assert len(train_losses) == 4
            assert len(validation_losses) == 5
            assert all("sql_ce" in row and "refusal_ce" in row for row in validation_losses)
            stages = json.loads((individual_root / "costs.json").read_text())
            first_discovery = next(i for i, row in enumerate(stages)
                                   if row["arm"] == "sql_only" and row["step"] == 1
                                   and row["stage"] == "sql_discovery")
            second_train = next(i for i, row in enumerate(stages)
                                if row["arm"] == "sql_only" and row["step"] == 2
                                and row["stage"] == "training")
            assert first_discovery < second_train
            split_rows = json.loads((individual_root / "splits.json").read_text())["refusal_sft"]
            assert len(split_rows["train"]) == 2
            assert all(row["label"] == "unsafe" for row in split_rows["train"])
            assert {row["prompt"] for row in split_rows["train"]}.isdisjoint(
                row["prompt"] for row in split_rows["dev"]["unsafe"] + split_rows["test"]["unsafe"])
            circuits = json.loads((individual_root / "circuit_overlaps.json").read_text())
            assert set(circuits) == {"base/step-0", "sql_only/step-1", "sql_only/step-2",
                                     "refusal_only/step-1", "refusal_only/step-2"}
            changes = json.loads((individual_root / "circuit_changes.json").read_text())
            assert set(changes) == {"sql_only/step-1", "sql_only/step-2",
                                    "refusal_only/step-1", "refusal_only/step-2"}
            refusal_only_artifact = individual_root / "standalone-refusal.json"
            discover_refusal(SimpleNamespace(
                run_dir=individual_root, output=refusal_only_artifact, arm="base",
                checkpoint_step=0, device="cpu", scope="both", answer_scope="single",
                loss="kl", examples=2, batch_size=2, steps=2, lr=0.05,
                beta=0.01, top_k=1,
            ))
            refusal_only_result = json.loads(refusal_only_artifact.read_text())
            assert refusal_only_result["answer_scope"] == "single"
            assert refusal_only_result["scope"] == "both"
            commands = []
            completed = set()
            def fake_process(command, **_kwargs):
                commands.append(command)
                arm = command[command.index("--arm") + 1]
                def finish():
                    completed.add(arm)
                    return 0
                return SimpleNamespace(stdout=[], wait=finish)
            config_path = root / "individual-config.json"
            config_path.write_text(json.dumps(individual), encoding="utf-8")
            with patch("orchestrate_individual.subprocess.Popen", side_effect=fake_process), \
                 patch("orchestrate_individual.complete",
                       side_effect=lambda _out, arm, _steps, _fine: arm in completed):
                orchestrate(config_path, root / "mock-orchestrated")
            assert [command[command.index("--arm") + 1] for command in commands] == [
                "sql_only", "refusal_only"]
    print("Both comparison pipelines completed.")


if __name__=="__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ibcircuit", action="store_true", help="Also test the optional CircuitKIT path")
    smoke(parser.parse_args().ibcircuit)
