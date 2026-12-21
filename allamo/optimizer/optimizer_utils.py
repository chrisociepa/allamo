import inspect
import math
import torch
from torch.distributed.fsdp import FullyShardedDataParallel

from allamo.configuration import AllamoConfiguration
from allamo.model.modeling_utils import BaseModel
from allamo.training_context import TrainingContext
from allamo.logging import logger

def is_weight_decay_forbidden(param_name):
    return param_name.endswith('.bias') or param_name.endswith('_norm.weight') or param_name == 'norm.weight'

def configure_optimizer(model: BaseModel, config: AllamoConfiguration, device_type: str):
    if config.optimizer == 'adamw':
        return configure_adamw_optimizer(model, config, device_type)
    if config.optimizer in ('muon', 'muon_plus'):
        return configure_muon_optimizer(model, config, device_type)
    raise ValueError(f"Unsupported optimizer: {config.optimizer}")

def get_fused_adamw_args(device_type: str):
    fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and device_type == 'cuda'
    logger.info(f"Using fused AdamW: {use_fused}")
    return dict(fused=True) if use_fused else dict()

def configure_adamw_optimizer(model: BaseModel, config: AllamoConfiguration, device_type: str):
    # start with all of the candidate parameters
    param_dict = {param_name: p for param_name, p in model.named_parameters()}
    # filter out those that do not require grad
    param_dict = {param_name: p for param_name, p in param_dict.items() if p.requires_grad}
    # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
    # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
    decay_params = [p for n, p in param_dict.items() if not is_weight_decay_forbidden(n)]
    nodecay_params = [p for n, p in param_dict.items() if is_weight_decay_forbidden(n)]
    optim_groups = [
        {'params': decay_params, 'weight_decay': config.weight_decay},
        {'params': nodecay_params, 'weight_decay': 0.0}
    ]
    num_decay_params = sum(p.numel() for p in decay_params)
    num_nodecay_params = sum(p.numel() for p in nodecay_params)
    logger.info(f"Decayed parameter tensors: {len(decay_params):,}, with {num_decay_params:,} parameters")
    logger.info(f"Non-decayed parameter tensors: {len(nodecay_params):,}, with {num_nodecay_params:,} parameters")
    # Create AdamW optimizer and use the fused version if it is available
    extra_args = get_fused_adamw_args(device_type)
    optimizer = torch.optim.AdamW(optim_groups, lr=config.learning_rate, betas=(config.beta1, config.beta2), **extra_args)
    return optimizer

def get_muon_param_ids(model: torch.nn.Module):
    """
    Muon is meant for hidden-layer matrices: weights of nn.Linear modules except lm_head.
    Embeddings, lm_head, norms, biases and other parameters (e.g. codebooks or
    activation coefficients stored as nn.Parameter) are optimized with AdamW.
    """
    model = getattr(model, '_orig_mod', model) # unwrap torch.compile
    excluded = set()
    lm_head = model.get_lm_head() if hasattr(model, 'get_lm_head') else None
    if lm_head is not None:
        excluded.update(id(p) for p in lm_head.parameters())
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            excluded.update(id(p) for p in module.parameters())
    return {
        id(module.weight) for module in model.modules()
        if isinstance(module, torch.nn.Linear)
        and module.weight.requires_grad
        and module.weight.ndim == 2
        and min(module.weight.shape) > 1
        and id(module.weight) not in excluded
    }

def configure_muon_optimizer(model: BaseModel, config: AllamoConfiguration, device_type: str):
    # imported lazily: torch.optim.Muon requires PyTorch 2.9+, AdamW training works with older versions
    from allamo.optimizer.muon import MuonWithAuxAdamW

    if any(isinstance(m, FullyShardedDataParallel) for m in model.modules()):
        raise ValueError(
            "Muon needs whole weight matrices and does not support FSDP1 flat parameters. "
            "Use FSDP2 (--distributed_checkpoint) or single-GPU/DDP training"
        )
    if config.enable_cpu_offload:
        raise ValueError("Muon does not support FSDP CPU offload")

    muon_param_ids = get_muon_param_ids(model)
    muon_params, decay_params, nodecay_params = [], [], []
    muon_names = []
    for param_name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in muon_param_ids:
            muon_params.append(p)
            muon_names.append(param_name)
        elif is_weight_decay_forbidden(param_name):
            nodecay_params.append(p)
        else:
            decay_params.append(p)

    muon_weight_decay = config.weight_decay if config.muon_weight_decay is None else config.muon_weight_decay
    optim_groups = [
        {'params': muon_params, 'weight_decay': muon_weight_decay, 'use_muon': True},
        {'params': decay_params, 'weight_decay': config.weight_decay, 'use_muon': False},
        {'params': nodecay_params, 'weight_decay': 0.0, 'use_muon': False},
    ]
    optim_groups = [g for g in optim_groups if g['params']]
    if muon_params and config.optimizer == 'muon_plus':
        optim_groups[0]['muon_plus_normalization'] = config.muon_plus_normalization
        optim_groups[0]['muon_plus_preserve_norm'] = config.muon_plus_preserve_norm
        logger.info(f"Muon+ normalization: {config.muon_plus_normalization}, "
                    f"preserve norm: {config.muon_plus_preserve_norm}, LR scaling: {config.muon_adjust_lr_fn}")
    logger.info(f"Muon parameter tensors: {len(muon_params):,}, with {sum(p.numel() for p in muon_params):,} parameters")
    logger.info(f"AdamW decayed parameter tensors: {len(decay_params):,}, with {sum(p.numel() for p in decay_params):,} parameters")
    logger.info(f"AdamW non-decayed parameter tensors: {len(nodecay_params):,}, with {sum(p.numel() for p in nodecay_params):,} parameters")
    logger.debug(f"Muon parameters: {muon_names}")
    if not muon_params:
        logger.warning("No parameters selected for Muon. All parameters are optimized with AdamW")

    muon_kwargs = dict(
        lr=get_muon_learning_rate(config.learning_rate, config),
        weight_decay=muon_weight_decay,
        momentum=config.muon_momentum,
        nesterov=config.muon_nesterov,
        ns_steps=config.muon_ns_steps,
        adjust_lr_fn=config.muon_adjust_lr_fn,
    )
    adamw_kwargs = dict(lr=config.learning_rate, betas=(config.beta1, config.beta2), **get_fused_adamw_args(device_type))
    logger.info(f"Using Muon with auxiliary AdamW. Muon settings: {muon_kwargs}")
    if config.muon_adjust_lr_fn == 'paper':
        # PyTorch 2.9 does not accept spectral_unclamped in the constructor.
        muon_kwargs.pop('adjust_lr_fn')
        if muon_params:
            optim_groups[0]['muon_lr_scaling'] = 'paper'
    return MuonWithAuxAdamW(optim_groups, muon_kwargs=muon_kwargs, adamw_kwargs=adamw_kwargs)

def get_muon_learning_rate(lr: float, config: AllamoConfiguration):
    """ Muon follows the same schedule as AdamW, scaled by muon_learning_rate / learning_rate """
    if config.muon_learning_rate is None:
        return lr
    return lr * config.muon_learning_rate / config.learning_rate

def apply_learning_rate(optimizer: torch.optim.Optimizer, lr: float, config: AllamoConfiguration):
    """ Sets the learning rate in all param groups and returns the one used for Muon groups """
    muon_lr = get_muon_learning_rate(lr, config)
    for param_group in optimizer.param_groups:
        param_group['lr'] = muon_lr if param_group.get('use_muon', False) else lr
    return muon_lr

def calculate_learning_rate(train_ctx: TrainingContext, config: AllamoConfiguration):
    """ learning rate decay scheduler (cosine with warmup) """
    if train_ctx.iter_num < config.warmup_iters:
        return config.learning_rate * train_ctx.iter_num / config.warmup_iters
        
    if config.decay_lr:   
        if train_ctx.iter_num >= config.lr_decay_iters:
            return config.min_lr
        if config.lr_decay_reset_iters is not None and config.lr_decay_reset_iters > 0:
            decay_ratio = (train_ctx.iter_num % config.lr_decay_reset_iters) / config.lr_decay_reset_iters
        else:
            decay_ratio = (train_ctx.iter_num - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
        return config.min_lr + coeff * (config.learning_rate - config.min_lr)
    else:
        return config.learning_rate