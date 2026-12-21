import copy
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from allamo.configuration import AllamoConfiguration
from allamo.model.modeling_utils import get_model_spec
from allamo.optimizer.optimizer_utils import apply_learning_rate, configure_optimizer
from allamo.train_utils import create_model_config


def make_config(**kwargs):
    values = dict(
        load_configuration=False, training_type='pre', device='cpu', model_type='bielik2', optimizer='muon',
        n_layer=2, n_head=2, num_kv_heads=1, head_size=8, n_embd=16, intermediate_size=32,
        vocab_size=64, block_size=8, learning_rate=1e-2, weight_decay=0.1,
    )
    values.update(kwargs)
    return AllamoConfiguration(**values)


def make_model(config, seed=0):
    torch.manual_seed(seed)
    spec = get_model_spec(config.model_type)
    model = spec.model_cls(create_model_config(config, spec))
    with torch.no_grad():
        model.init_model_weights()
    return model


class TinyLM(torch.nn.Module):
    """Mimics the parameter kinds of Allamo models without attention."""

    def __init__(self, vocab=32, hidden=8):
        super().__init__()
        self.tok_embeddings = torch.nn.Embedding(vocab, hidden)
        self.up = torch.nn.Linear(hidden, 2 * hidden, bias=True)
        self.down = torch.nn.Linear(2 * hidden, hidden, bias=False)
        self.codebook = torch.nn.Parameter(torch.randn(vocab, 4) * 0.1)  # 2D, but not a Linear weight
        self.coeff = torch.nn.Parameter(torch.ones(1, hidden))           # 2D vector, e.g. LRA coefficients
        self.norm = torch.nn.RMSNorm(hidden)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

    def get_lm_head(self):
        return self.lm_head

    def forward(self, tokens):
        x = self.tok_embeddings(tokens) * self.coeff
        x = x + self.down(torch.nn.functional.silu(self.up(x)))
        return self.lm_head(self.norm(x)) + (self.codebook @ self.codebook.T)[tokens].mean(-1, keepdim=True)


def tiny_loss(model, seed):
    tokens = torch.randint(0, 32, (4, 6), generator=torch.Generator().manual_seed(seed))
    logits = model(tokens[:, :-1])
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())


def test_muon_gets_only_hidden_linear_weights():
    model = make_model(make_config())
    optimizer = configure_optimizer(model, make_config(), 'cpu')
    names = {id(p): n for n, p in model.named_parameters()}
    muon = {names[id(p)] for g in optimizer.param_groups if g['use_muon'] for p in g['params']}
    adamw = {names[id(p)] for g in optimizer.param_groups if not g['use_muon'] for p in g['params']}

    assert muon == {
        n for n, p in model.named_parameters()
        if n.startswith('layers.') and p.ndim == 2 and n.endswith('_proj.weight')
    }
    assert {'tok_embeddings.weight', 'lm_head.weight', 'norm.weight'} <= adamw
    assert muon.isdisjoint(adamw) and muon | adamw == set(names.values())


def test_generic_2d_parameters_stay_with_adamw():
    model = TinyLM()
    optimizer = configure_optimizer(model, make_config(), 'cpu')
    muon = [p for g in optimizer.param_groups if g['use_muon'] for p in g['params']]
    assert muon == [model.up.weight, model.down.weight]


def test_frozen_parameters_are_skipped():
    model = TinyLM()
    model.up.weight.requires_grad_(False)
    optimizer = configure_optimizer(model, make_config(), 'cpu')
    params = [p for g in optimizer.param_groups for p in g['params']]
    assert all(p is not model.up.weight for p in params)


def test_adamw_layout_is_unchanged():
    model = make_model(make_config())
    optimizer = configure_optimizer(model, make_config(optimizer='adamw'), 'cpu')
    assert type(optimizer) is torch.optim.AdamW
    assert [g['weight_decay'] for g in optimizer.param_groups] == [0.1, 0.0]


def test_matches_separate_torch_optimizers():
    reference = TinyLM()
    model = copy.deepcopy(reference)
    config = make_config(muon_learning_rate=2e-2, muon_weight_decay=0.05)
    optimizer = configure_optimizer(model, config, 'cpu')

    muon_names = {'up.weight', 'down.weight'}
    ref_params = dict(reference.named_parameters())
    muon_kwargs = dict(lr=2e-2, weight_decay=0.05, momentum=0.95, nesterov=True, ns_steps=5,
                       adjust_lr_fn='match_rms_adamw')
    ref_muon = torch.optim.Muon([reference.up.weight, reference.down.weight], **muon_kwargs)
    ref_adamw = torch.optim.AdamW([
        {'params': [p for n, p in ref_params.items() if n not in muon_names and not n.endswith(('.bias', 'norm.weight'))],
         'weight_decay': 0.1},
        {'params': [p for n, p in ref_params.items() if n.endswith(('.bias', 'norm.weight'))], 'weight_decay': 0.0},
    ], lr=1e-2, betas=(0.9, 0.95))

    for step in range(3):
        for net, opts in ((reference, (ref_muon, ref_adamw)), (model, (optimizer,))):
            tiny_loss(net, step).backward()
            for opt in opts:
                opt.step()
                opt.zero_grad(set_to_none=True)
    for (name, expected), actual in zip(reference.named_parameters(), model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("kind", ["muon", "muon_plus"])
def test_checkpoint_resume_matches_uninterrupted_training(tmp_path, kind):
    config = make_config(optimizer=kind)
    model = TinyLM()
    optimizer = configure_optimizer(model, config, 'cpu')
    for step in range(2):
        tiny_loss(model, step).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    torch.save(model.state_dict(), tmp_path / 'model.pt')
    torch.save(optimizer.state_dict(), tmp_path / 'optimizer.pt')

    resumed = TinyLM()
    resumed.load_state_dict(torch.load(tmp_path / 'model.pt', weights_only=True))
    resumed_optimizer = configure_optimizer(resumed, config, 'cpu')
    resumed_optimizer.load_state_dict(torch.load(tmp_path / 'optimizer.pt', weights_only=True))
    assert resumed_optimizer._muon.state is resumed_optimizer.state
    assert resumed_optimizer._adamw.param_groups[0] is resumed_optimizer.param_groups[1]

    for net, opt in ((model, optimizer), (resumed, resumed_optimizer)):
        for step in range(2, 4):
            apply_learning_rate(opt, 5e-3, config)
            tiny_loss(net, step).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
    for expected, actual in zip(model.parameters(), resumed.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_state_dict_has_momentum_and_adam_moments():
    model = TinyLM()
    optimizer = configure_optimizer(model, make_config(), 'cpu')
    tiny_loss(model, 0).backward()
    optimizer.step()
    state = optimizer.state_dict()['state']
    assert set(state[0]) == {'momentum_buffer'}
    assert {'step', 'exp_avg', 'exp_avg_sq'} <= set(state[len(state) - 1])


def test_load_rejects_adamw_state():
    model = TinyLM()
    adamw = configure_optimizer(model, make_config(optimizer='adamw'), 'cpu')
    muon = configure_optimizer(model, make_config(), 'cpu')
    with pytest.raises(ValueError):
        muon.load_state_dict(adamw.state_dict())


def test_learning_rate_per_group():
    config = make_config(learning_rate=1e-3, muon_learning_rate=2e-2)
    optimizer = configure_optimizer(TinyLM(), config, 'cpu')
    muon_lr = apply_learning_rate(optimizer, 5e-4, config)
    assert muon_lr == pytest.approx(1e-2)
    assert [g['lr'] for g in optimizer.param_groups] == [muon_lr, 5e-4, 5e-4]
    config.muon_learning_rate = None
    assert apply_learning_rate(optimizer, 5e-4, config) == 5e-4


def test_checkpoint_manager_skips_state_of_other_optimizer(tmp_path):
    from allamo.checkpoint.checkpoint_manager import CheckpointManager
    from types import SimpleNamespace

    manager = CheckpointManager(make_config(), SimpleNamespace(master_process=True), None, get_model_spec('bielik2'))
    assert not manager.should_load_optimizer_state()
    manager.checkpoint_name = 'ckpt'
    for saved, expected in ((None, True), ('muon', True), ('muon_plus', True), ('adamw', False)):
        manager.checkpoint_optimizer = saved
        assert manager.should_load_optimizer_state() is expected
    manager.config.optimizer = 'muon_plus'
    manager.checkpoint_optimizer = 'muon'
    assert manager.should_load_optimizer_state()
    manager.config.optimizer = 'adamw'
    assert not manager.should_load_optimizer_state()


def _free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _fsdp2_worker(rank, world_size, port, out_dir, kind):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor
    from allamo.checkpoint.checkpoint_manager import CheckpointManager

    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    dist.init_process_group('gloo', rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh('cpu', (world_size,))
        config = make_config(optimizer=kind)

        def build():
            torch.manual_seed(0)
            model = TinyLM(hidden=6)  # odd sizes give uneven shards
            fully_shard(model.up, mesh=mesh)
            fully_shard(model.down, mesh=mesh)
            fully_shard(model, mesh=mesh)
            return model, configure_optimizer(model, config, 'cpu')

        def run(model, optimizer, steps):
            for step in steps:
                tiny_loss(model, step).backward()  # same batch on all ranks
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        def full_params(model):
            return [(p.full_tensor() if isinstance(p, DTensor) else p).detach() for p in model.parameters()]

        model, optimizer = build()
        assert isinstance(model.up.weight, DTensor)
        run(model, optimizer, range(2))
        manager = CheckpointManager.__new__(CheckpointManager)
        manager.config = SimpleConfig()
        manager.train_ctx = None
        manager.save_distributed_optimizer_checkpoint_to(model, optimizer, out_dir, 'test')
        manager.save_distributed_model_checkpoint_to(model, out_dir, 'test')
        run(model, optimizer, range(2, 4))

        resumed, resumed_optimizer = build()
        manager.load_distributed_model_checkpoint_from(resumed, out_dir, 'test')
        manager.load_distributed_optimizer_checkpoint_from(resumed, resumed_optimizer, out_dir, 'test')
        config.optimizer = "muon_plus" if kind == "muon" else "muon"
        config.muon_adjust_lr_fn = "paper"
        switched, switched_optimizer = build()
        manager.load_distributed_model_checkpoint_from(switched, out_dir, 'test')
        manager.load_distributed_optimizer_checkpoint_from(switched, switched_optimizer, out_dir, 'test')
        group = switched_optimizer.param_groups[0]
        assert group.get("muon_plus_normalization") == ("row_col" if kind == "muon" else None)
        assert group["muon_lr_scaling"] == "paper"
        for a, b in zip(resumed.parameters(), switched.parameters()):
            for key, value in resumed_optimizer.state[a].items():
                torch.testing.assert_close(switched_optimizer.state[b][key], value, atol=0, rtol=0)
        run(switched, switched_optimizer, range(2, 3))
        run(resumed, resumed_optimizer, range(2, 4))
        torch.save((full_params(model), full_params(resumed)), os.path.join(out_dir, f'result_{rank}.pt'))
    finally:
        dist.destroy_process_group()


class SimpleConfig:
    ignore_last_checkpoint_backup = True


@pytest.mark.parametrize("kind", ["muon", "muon_plus"])
def test_fsdp2_matches_single_process_and_resumes_from_dcp(tmp_path, kind):
    mp.start_processes(_fsdp2_worker, args=(2, _free_port(), str(tmp_path), kind), nprocs=2,
                       join=True, start_method='spawn')
    results = [torch.load(tmp_path / f'result_{rank}.pt', weights_only=True) for rank in range(2)]

    torch.manual_seed(0)
    reference = TinyLM(hidden=6)
    optimizer = configure_optimizer(reference, make_config(optimizer=kind), 'cpu')
    for step in range(4):
        tiny_loss(reference, step).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    for sharded, resumed in results:
        for expected, actual, actual_resumed in zip(reference.parameters(), sharded, resumed):
            torch.testing.assert_close(actual, expected.detach(), rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(actual_resumed, actual, rtol=0, atol=0)


@pytest.mark.parametrize("direction", ["col", "row", "col_row", "row_col"])
def test_muon_plus_matches_algorithm_1(direction):
    from torch.optim._muon import _zeropower_via_newtonschulz

    torch.manual_seed(7)
    model = TinyLM()
    config = make_config(optimizer="muon_plus", muon_plus_normalization=direction, muon_nesterov=False,
                         muon_plus_preserve_norm=False, muon_adjust_lr_fn="paper")
    optimizer = configure_optimizer(model, config, "cpu")
    group = optimizer.param_groups[0]
    expected = []
    for weight in (model.up.weight, model.down.weight):
        weight.grad = torch.randn_like(weight)
        momentum = torch.zeros_like(weight).lerp_(weight.grad, 1 - config.muon_momentum)
        update = _zeropower_via_newtonschulz(momentum, group["ns_coefficients"], 5, group["eps"])
        for axis in direction.split("_"):
            dim = {"row": 1, "col": 0}[axis]
            denom = (update.float().square().sum(dim, keepdim=True) + 1e-8).sqrt()
            update = (update / denom).to(update.dtype)
        m, n = weight.shape
        expected.append(weight.detach() * (1 - config.learning_rate * config.weight_decay)
                        - config.learning_rate * (m / n) ** 0.5 * update.float())
    optimizer.step()
    for weight, target in zip((model.up.weight, model.down.weight), expected):
        torch.testing.assert_close(weight, target, atol=1e-6, rtol=1e-5)


def test_muon_plus_zero_gradient_and_invalid_direction():
    model = TinyLM()
    config = make_config(optimizer="muon_plus", weight_decay=0)
    optimizer = configure_optimizer(model, config, "cpu")
    before = model.up.weight.detach().clone()
    model.up.weight.grad = torch.zeros_like(before)
    optimizer.step()
    torch.testing.assert_close(model.up.weight, before)
    config.muon_plus_normalization = "unknown"
    with pytest.raises(ValueError, match="muon_plus_normalization"):
        config.validate_configuration()


@pytest.mark.parametrize("scaling", ["match_rms_adamw", "original"])
@pytest.mark.parametrize("direction", ["row_col", "col_row"])
def test_muon_plus_preserves_muon_step_norm(scaling, direction):
    torch.manual_seed(42)
    model = TinyLM()
    model.up = torch.nn.Linear(8, 32, bias=False)
    model.down = torch.nn.Linear(32, 8, bias=False)
    reference = copy.deepcopy(model)
    config = make_config(weight_decay=0, muon_adjust_lr_fn=scaling)
    plain = configure_optimizer(reference, config, "cpu")
    config.optimizer = "muon_plus"
    assert config.muon_plus_normalization == "row_col"
    config.muon_plus_normalization = direction
    plus = configure_optimizer(model, config, "cpu")
    originals = [model.up.weight.detach().clone(), model.down.weight.detach().clone()]
    for a, b in [(model.up, reference.up), (model.down, reference.down)]:
        a.weight.grad = b.weight.grad = torch.randn_like(a.weight)
    plain.step()
    plus.step()
    for initial, a, b in zip(originals, (model.up, model.down), (reference.up, reference.down)):
        actual, expected = initial - a.weight, initial - b.weight
        # The normalized update is rounded to bf16 before being applied.
        torch.testing.assert_close(actual.norm(), expected.norm(), rtol=0.005, atol=0)
        assert not torch.allclose(actual, expected)


@pytest.mark.parametrize("source", ["muon", "muon_plus"])
@pytest.mark.parametrize("target", ["muon", "muon_plus"])
def test_resume_keeps_buffers_and_uses_current_muon_config(source, target):
    model = TinyLM()
    old = configure_optimizer(model, make_config(optimizer=source, muon_adjust_lr_fn="paper"), "cpu")
    tiny_loss(model, 1).backward()
    old.step()
    saved = copy.deepcopy(old.state_dict())
    config = make_config(optimizer=target, muon_momentum=0.8, muon_nesterov=False, muon_ns_steps=3,
                         muon_plus_normalization="col", muon_plus_preserve_norm=False,
                         muon_adjust_lr_fn="original", muon_weight_decay=0.02)
    new = configure_optimizer(model, config, "cpu")
    expected = new.state_dict()["param_groups"]
    new.load_state_dict(saved)
    assert new.state_dict()["param_groups"] == expected
    torch.testing.assert_close(new.state_dict()["state"], saved["state"], atol=0, rtol=0)
    assert saved["param_groups"][0]["muon_lr_scaling"] == "paper"


def test_muon_none_scaling_is_original_even_with_normalization():
    from allamo.optimizer.muon import Muon

    grad = torch.randn(4, 16)
    results = []
    for scaling in (None, "original", "paper"):
        param = torch.nn.Parameter(torch.zeros_like(grad))
        group = dict(params=[param], muon_plus_normalization="row_col")
        if scaling == "paper":
            group["muon_lr_scaling"] = "paper"
        optimizer = Muon([group], adjust_lr_fn="original" if scaling == "original" else None)
        param.grad = grad
        optimizer.step()
        results.append(param.detach())
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    torch.testing.assert_close(results[2], results[0] / 2, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["muon", "muon_plus"])
def test_bf16_momentum_survives_orthogonalization_without_nesterov(kind):
    from allamo.optimizer.muon import Muon

    weight = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))
    group = {"params": [weight]}
    if kind == "muon_plus":
        group["muon_plus_normalization"] = "row_col"
    momentum = 0.5
    optimizer = Muon([group], momentum=momentum, nesterov=False)
    expected = torch.zeros_like(weight)
    for i in range(2):
        grad = torch.zeros_like(weight)
        grad[i, i] = 1
        weight.grad = grad
        expected = momentum * expected + (1 - momentum) * grad
        optimizer.step()
        torch.testing.assert_close(optimizer.state[weight]["momentum_buffer"], expected, rtol=0, atol=0)
