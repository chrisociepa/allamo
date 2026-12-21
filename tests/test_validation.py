from contextlib import nullcontext
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
import torch

from allamo.configuration import AllamoConfiguration
from allamo.dataset.data_loader import AllamoDataLoader
from allamo.trainer.simple_trainer import SimpleTrainer


def config_for(tmp_path, **kwargs):
    return AllamoConfiguration(
        load_configuration=False, device='cpu', training_type='pre', block_size=2,
        batch_size=2, dataset_validation_dir=str(tmp_path), **kwargs,
    )


def write_samples(path, ids):
    torch.save([torch.tensor([i, i, i]) for i in ids], path)


def sample_ids(loader):
    return [i for batch, count in loader.iter_validation_batches()
            for i in batch['input_ids'][:count, 0].tolist()]


def test_full_validation_restarts_across_files_and_keeps_partial_batches(tmp_path):
    write_samples(tmp_path / 'b.pt', [4])
    write_samples(tmp_path / 'a.pt', [1, 2, 3])
    loader = AllamoDataLoader(config_for(tmp_path, dataset_buffer=True), train_split=False)
    for _ in range(2):
        assert sample_ids(loader) == [1, 2, 3, 4]


@pytest.mark.parametrize('buffered', [False, True])
def test_limited_validation_continues_across_files_and_wraps(tmp_path, buffered):
    write_samples(tmp_path / 'a.pt', [1, 2, 3, 4, 5])
    write_samples(tmp_path / 'b.pt', [6, 7])
    config = config_for(tmp_path, eval_iters=1, dataset_buffer=buffered)
    loader = AllamoDataLoader(config, train_split=False)
    assert sample_ids(loader) == [1, 2]
    assert sample_ids(loader) == [3, 4]
    assert sample_ids(loader) == [5, 6]
    assert sample_ids(loader) == [7, 1]
    config.eval_iters = -1
    assert sample_ids(loader) == list(range(1, 8))


def test_distributed_validation_counts_each_sample_once(tmp_path):
    write_samples(tmp_path / 'a.pt', [1, 2, 3, 4, 5])
    write_samples(tmp_path / 'b.pt', [6])
    config = config_for(tmp_path)
    for rank, expected in enumerate([[[1, 3], [5], [6]], [[2, 4], [], []]]):
        loader = AllamoDataLoader(config, train_split=False, rank=rank, world_size=2)
        assert [batch['input_ids'][:count, 0].tolist()
                for batch, count in loader.iter_validation_batches()] == expected


class PredictZero(torch.nn.Module):
    def forward(self, input_ids, **kwargs):
        logits = torch.zeros(*input_ids.shape, 2)
        logits[..., 0] = 1
        return logits, None, None


def make_trainer(config):
    trainer = SimpleTrainer.__new__(SimpleTrainer)
    trainer.config = config
    trainer.train_ctx = SimpleNamespace(world_size=1, iter_num=0, master_process=False)
    trainer.dp_rank = 0
    trainer.dp_world_size = 1
    trainer.model = PredictZero()
    trainer.model_ctx = nullcontext()
    trainer.init_dataloaders()
    return trainer


def test_continuous_validation_weights_partial_window_and_batch(tmp_path):
    np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.uint16).tofile(tmp_path / 'val.bin')
    config = config_for(tmp_path, eval_only=True, eval_interval=0)
    config.batch_size = 3  # Four windows leave a partial final batch.
    trainer = make_trainer(config)
    expected_loss = torch.nn.functional.softplus(torch.tensor(-1.0)).item() + 1 / 7
    for _ in range(2):
        loss, tokens, accuracy = trainer.evaluate_val_loss()
        assert tokens.item() == 7
        assert accuracy.item() == pytest.approx(6 / 7)
        assert loss.item() == pytest.approx(expected_loss)
        assert trainer.model.training


def test_periodic_validation_requires_data_and_positive_interval(tmp_path):
    write_samples(tmp_path / 'train.pt', [1])
    config = config_for(tmp_path, dataset_train_dir=str(tmp_path), eval_interval=2)
    trainer = make_trainer(config)
    assert trainer.should_evaluate()
    trainer.train_ctx.iter_num = 1
    assert not trainer.should_evaluate()
    trainer.train_ctx.iter_num = 2
    assert trainer.should_evaluate()
    config.eval_interval = 0
    assert not make_trainer(config).should_evaluate()
    config.eval_interval = 2
    config.dataset_validation_dir = None
    assert not make_trainer(config).should_evaluate()


@pytest.mark.parametrize('world_size', [1, 2])
def test_continuous_validation_covers_each_pair_once_per_file(tmp_path, world_size):
    # Four full windows, two full windows plus a remainder, and one short window.
    np.arange(9, dtype=np.uint16).tofile(tmp_path / 'a.bin')
    torch.save(torch.arange(10, 16), tmp_path / 'b.pt')
    torch.save(torch.tensor([20, 21]), tmp_path / 'c.pt')
    config = config_for(tmp_path, eval_iters=0)
    pairs = []
    for rank in range(world_size):
        loader = AllamoDataLoader(config, train_split=False, rank=rank, world_size=world_size)
        counts = []
        for batch, count in loader.iter_validation_batches():
            counts.append(count)
            inputs = batch['input_ids'][:count]
            targets = batch['target_ids'][:count]
            valid = targets != config.ignore_index
            pairs.extend(zip(inputs[valid].tolist(), targets[valid].tolist()))
        if world_size == 2:
            assert counts == ([2, 2, 1] if rank == 0 else [2, 1, 0])
    assert sorted(pairs) == [(i, i + 1) for i in [*range(8), *range(10, 15), 20]]


def test_continuous_validation_keeps_lone_final_token(tmp_path):
    torch.save(torch.tensor([0, 1, 2, 3]), tmp_path / 'val.pt')
    loader = AllamoDataLoader(config_for(tmp_path), train_split=False)
    (batch, count), = loader.iter_validation_batches()
    assert count == 2
    assert batch['input_ids'][1, 0].item() == 2
    assert batch['target_ids'].tolist() == [[1, 2], [3, -100]]


def test_dpo_partial_batch_matches_single_batch(tmp_path):
    samples = [
        dict(chosen_input_ids=np.array([0, 0]), chosen_target_ids=np.array([0, i]),
             rejected_input_ids=np.array([0, 0]), rejected_target_ids=np.array([1, 1]),
             reference_chosen_logps=-2.0, reference_rejected_logps=-2.0)
        for i in [0, 0, 1]
    ]
    joblib.dump(samples, tmp_path / 'val.alm')
    config = config_for(tmp_path, eval_only=True)
    config.training_type = 'dpo'
    actual = make_trainer(config).evaluate_val_loss()
    config.batch_size = 3
    expected = make_trainer(config).evaluate_val_loss()
    torch.testing.assert_close(actual, expected)
    assert actual[1].item() == 12
    assert actual[2].item() == pytest.approx(5 / 6)
