import joblib
import numpy as np
import pytest
import torch

from allamo.configuration import AllamoConfiguration
from allamo.model.attentions import attention_version
from allamo.trainer.simple_trainer import SimpleTrainer
from allamo.training_context import TrainingContext


def test_get_num_samples_counts_both_sequences_in_each_dpo_pair():
    batch = {
        "chosen_input_ids": torch.zeros((3, 8), dtype=torch.long),
        "rejected_input_ids": torch.zeros((3, 8), dtype=torch.long),
    }
    assert SimpleTrainer.get_num_samples(batch) == 6


def make_trainer(tmp_path, **kwargs):
    samples = [np.arange(i, i + 9, dtype=np.int32) for i in range(7)]
    joblib.dump(samples, tmp_path / "input.alm")
    values = dict(
        load_configuration=False, device="cpu", dtype="float32", training_type="pre",
        out_dir=str(tmp_path), dataset_train_dir=str(tmp_path),
        block_size=8, vocab_size=32, n_layer=1, n_head=2, head_size=8,
        num_kv_heads=1, n_embd=16, intermediate_size=56, batch_size=2, gradient_accumulation_steps=3,
        eval_interval=0, checkpoint_interval=0, warmup_iters=1,
    )
    values.update(kwargs)
    return SimpleTrainer(AllamoConfiguration(**values), TrainingContext())


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_last_epoch_ends_with_partial_step(tmp_path, optimizer):
    # 7 samples, 6 per step: one full step and one with a single sample, nothing from the next epoch
    trainer = make_trainer(tmp_path, optimizer=optimizer, num_train_epochs=1, max_iters=10)
    trainer.train()
    assert trainer.train_ctx.iter_num == 2
    assert trainer.train_ctx.processed_tokens == 7 * 8
    assert trainer.train_dataloader.epoch == 0
    trainer.close()


def test_without_epoch_limit_batches_wrap_into_next_epoch(tmp_path):
    trainer = make_trainer(tmp_path, max_iters=2)
    trainer.train()
    # iterations 0..max_iters, each with full batches
    assert trainer.train_ctx.iter_num == 3
    assert trainer.train_ctx.processed_tokens == 3 * 6 * 8
    assert trainer.train_dataloader.epoch == 2
    trainer.close()


@pytest.fixture
def sdpa_attention():
    previous = attention_version.version
    attention_version.enable_sdpa()
    yield attention_version
    attention_version.version = previous


def test_native_gqa_only_where_sdpa_has_fast_kernels(sdpa_attention):
    q = torch.zeros(1, 4, 8, 8, dtype=torch.bfloat16)
    mask = torch.ones(8, 8, dtype=torch.bool).tril()
    assert sdpa_attention.supports_native_gqa(q, None)
    assert sdpa_attention.supports_native_gqa(q.half(), None)
    assert not sdpa_attention.supports_native_gqa(q, mask)
    assert not sdpa_attention.supports_native_gqa(q.float(), None)
    sdpa_attention.force_eager()
    assert not sdpa_attention.supports_native_gqa(q, None)


def test_native_gqa_matches_explicit_kv_repetition(sdpa_attention):
    q = torch.randn(2, 12, 9, 8, requires_grad=True)
    k, v = [torch.randn(2, 3, 9, 8, requires_grad=True) for _ in range(2)]
    actual = sdpa_attention.sdpa(q, k, v, None)
    reference = sdpa_attention.sdpa(q, k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1), None)
    torch.testing.assert_close(actual, reference)
    for result, expected in zip(torch.autograd.grad(actual.sum(), (q, k, v)),
                                torch.autograd.grad(reference.sum(), (q, k, v))):
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)


def test_eta_excludes_initial_eval_and_two_warmup_steps(monkeypatch):
    trainer = object.__new__(SimpleTrainer)
    trainer.config = AllamoConfiguration(load_configuration=False, max_iters=112)
    trainer.start_iter = 10
    trainer.eta_start = None
    trainer.train_ctx = TrainingContext()
    for step in (10, 11):
        trainer.train_ctx.iter_num = step
        assert trainer.calculate_eta() == "N/A"
    trainer.eta_start = 100
    monkeypatch.setattr("allamo.trainer.base.time.monotonic", lambda: 102)
    trainer.train_ctx.iter_num = 12
    assert trainer.calculate_eta() == "0:03:20"
    trainer.train_ctx.iter_num = 112
    assert trainer.calculate_eta() == "0:00:00"
