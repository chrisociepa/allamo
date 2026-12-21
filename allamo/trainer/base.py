import gc
import os
import time
import math
import datetime
import pprint
import subprocess
import torch
import torch.distributed as dist
import torch.nn.functional as F
from contextlib import nullcontext
from dataclasses import dataclass

from allamo.checkpoint.checkpoint_manager import CheckpointManager
from allamo.configuration import AllamoConfiguration
from allamo.model.modeling_utils import get_model_spec, BaseModel
from allamo.dataset.data_loader import AllamoDataLoader
from allamo.metrics.metrics_logger import MetricsLogger
from allamo.logging import configure_logger, logger
from allamo.model.attentions import attention_version
from allamo.optimizer.optimizer_utils import apply_learning_rate, calculate_learning_rate, get_muon_learning_rate
from allamo.parallelisms.fsdp2_utils import build_world_mesh
from allamo.torch_utils import init_torch
from allamo.train_utils import (
    format_seconds_as_time,
    estimate_mfu,
    get_model_checkpoint_path,
    get_config_checkpoint_path,
    create_model_config,
    get_log_prob,
)
from allamo.training_context import TrainingContext

@dataclass
class ModelOutput:
    loss: torch.Tensor
    accuracy: float
    unmasked_labels: int
    draft_loss: torch.Tensor = None
    draft_accuracy: float = 0.0
    draft_unmasked_labels: int = 0
    draft_ignored_groups: int = 0
    draft_accepted_groups: int = 0
    draft_acceptance_length: float = 0.0
    selector_accuracy: float = 0.0
    candidate_recall: float = 0.0
    # local (this micro-batch, this rank) normalizer of the main loss, e.g. number of
    # unmasked target tokens; used to compute a token-weighted validation loss
    loss_denominator: torch.Tensor = None
    accuracy_denominator: int = None

class BaseTrainer:
    
    def __init__(self, config: AllamoConfiguration, train_ctx: TrainingContext):       
        self.config = config
        self.train_ctx = train_ctx
        self.init_torch()
        logger.info(f"Torch initialized for run {self.train_ctx.run_uuid}")
        
        # DCP activates FSDP2
        if self.distributed() and self.config.distributed_checkpoint:
            assert self.config.dtype != 'float16', "GradScaler is not functioning properly with FSDP2"
            self.world_mesh = build_world_mesh(self.train_ctx, self.device_type)
        else:
            self.world_mesh = None
        
        if self.world_mesh is None:
            self.dp_world_size = self.train_ctx.world_size
            self.dp_rank = self.train_ctx.rank
            self.tp_rank = 0
        else:
            dp_mesh = self.world_mesh["dp"]
            tp_mesh = self.world_mesh["tp"]
            self.dp_world_size = dp_mesh.size()
            self.dp_rank = dp_mesh.get_local_rank()
            self.tp_rank = tp_mesh.get_local_rank()
        
        self.init_dataloaders()
        self.init_training()
        self.init_metrics_logger()

    def distributed(self):
        raise NotImplementedError("Not implemented")

    def init_torch(self):
        self.device_type = 'cuda' if 'cuda' in self.config.device else 'cpu'
        init_torch(self.train_ctx, self.config, distributed=self.distributed())
    
    def init_dataloaders(self):
        self.train_dataloader = None if self.config.eval_only else AllamoDataLoader(
            config=self.config,
            rank=self.dp_rank,
            world_size=self.dp_world_size,
            train_split=True
        )

        has_validation_data = self.config.dataset_validation_files or self.config.dataset_validation_dir
        if self.config.eval_only or (self.config.eval_interval > 0 and (has_validation_data or self.config.eval_iters > 0)):
            self.val_dataloader = AllamoDataLoader(
                config=self.config,
                rank=self.dp_rank,
                world_size=self.dp_world_size,
                train_split=False
            )
        else:
            self.val_dataloader = None

    def init_training(self):
        attention_version.configure(self.config)
        self.model_spec = get_model_spec(self.config.model_type)
        self.checkpoint_manager = CheckpointManager(self.config, self.train_ctx, self.train_dataloader, self.model_spec)
        self.checkpoint_manager.init_checkpoint()
        if self.train_dataloader:
            self.train_dataloader.load_datasets()
        self.model_config = create_model_config(self.config, self.model_spec)
        self.model_ctx = nullcontext()
        self.log_init_learning_rate()

        self.draft_loss_scaling_factor = 0.0
        self.selector_loss_weight = 0.0
        if self.config.dflash_config:
            self.draft_loss_scaling_factor = self.config.dflash_config.get("loss_scaling_factor", 0.1)
            self.draft_block_size = self.config.dflash_config["block_size"]
            if self.config.dflash_config.get("dflash2", False) and self.config.dflash_config.get("selector_enabled", True):
                self.selector_loss_weight = self.config.dflash_config.get("selector_loss_weight", 0.2)
    
    def init_metrics_logger(self):
        self.metrics_logger = MetricsLogger(self.config, self.train_ctx)

    def freeze_model_params(self, model: BaseModel):
        model.freeze_model_params(
            self.config.freeze_embeddings,
            self.config.freeze_lm_head,
            self.config.freeze_layers,
            self.config.keep_layers_trainable
        )
        
    def log_init_learning_rate(self):
        if self.config.decay_lr:
            lr = calculate_learning_rate(self.train_ctx, self.config)
            logger.info(f"Cosing decay learning rate enabled. Currect learning rate: {lr}")
        else:
            logger.info(f"Using constant learning rate: {self.config.learning_rate}")
        if self.config.optimizer in ('muon', 'muon_plus'):
            logger.info(f"Muon learning rate: {get_muon_learning_rate(self.config.learning_rate, self.config)} (peak), scheduled like AdamW")
    
    def trigger_gc(self):
        gc.collect()
        torch.cuda.empty_cache()
    
    def should_evaluate(self):
        return self.val_dataloader is not None and self.config.eval_interval > 0 and self.train_ctx.iter_num % self.config.eval_interval == 0

    def should_save_last_checkpoint(self):
        return self.config.checkpoint_interval > 0 and self.train_ctx.iter_num > self.start_iter and self.train_ctx.iter_num % self.config.checkpoint_interval == 0
    
    def should_log_metrics(self):
        return self.config.log_interval > 0 and self.train_ctx.iter_num % self.config.log_interval == 0 and self.train_ctx.master_process
    
    def clip_grad_norm(self):
        return torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip).item()
    
    def has_next_iter_to_perform(self):
        if self.config.num_train_epochs is not None and self.train_dataloader.epoch >= self.config.num_train_epochs:
            return False
        return self.train_ctx.iter_num <= self.config.max_iters
    
    def calculate_eta(self):
        # Measured from the end of the second step, so the initial evaluation and warmup steps
        # (e.g. torch.compile) are excluded, while later periodic evaluations are included
        remaining = self.config.max_iters - self.train_ctx.iter_num
        if remaining <= 0:
            return '0:00:00'
        measured = self.train_ctx.iter_num - self.start_iter - 1
        if measured <= 0 or self.eta_start is None:
            return 'N/A'
        seconds_per_step = (time.monotonic() - self.eta_start) / measured
        return format_seconds_as_time(math.ceil(seconds_per_step * remaining))

    @staticmethod
    def get_num_samples(batch):
        if "chosen_input_ids" in batch:
            return batch["chosen_input_ids"].size(0) + batch["rejected_input_ids"].size(0)
        return batch["input_ids"].size(0)
        
    def run_checkpoint_hook_program(self, hook_program, current_epoch, ckpt_file_name): 
        env_variables = {
            "ALLAMO_EPOCH_HOOK_RUN_UUID": self.train_ctx.run_uuid,
            "ALLAMO_EPOCH_HOOK_TRAINING_UUID": self.train_ctx.training_uuid,
            "ALLAMO_EPOCH_HOOK_EPOCH": str(current_epoch),
            "ALLAMO_EPOCH_HOOK_ITERATION": str(self.train_ctx.iter_num),
            "ALLAMO_EPOCH_HOOK_MODEL_CKPT_PATH": str(os.path.abspath(get_model_checkpoint_path(ckpt_file_name, self.config.out_dir))),
            "ALLAMO_EPOCH_HOOK_CONFIG_CKPT_PATH": str(os.path.abspath(get_config_checkpoint_path(ckpt_file_name, self.config.out_dir)))
        }
        try:
            process = subprocess.Popen(hook_program, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env_variables)
            return process.pid
        except Exception as err:
            return f"n/a - Error: {err}"
    
    def dist_all_reduce(self, x: torch.Tensor, op: dist.ReduceOp):
        if self.distributed():
            dist.all_reduce(x, op=op)
        return x

    def uses_weighted_loss(self, batch):
        return "target_weights" in batch and batch["target_weights"] is not None

    def get_local_loss_denominator(self, batch) -> torch.Tensor:
        """
        Normalizer of the main supervised loss for a single micro-batch on this rank:
        - unweighted loss: number of unmasked target tokens
        - weighted loss ('allamo'): number of tokens with a positive weight
        - weighted loss ('openchat'): sum of token weights
        Returned as a float64 scalar tensor on the batch device (no CPU sync).
        """
        if self.uses_weighted_loss(batch):
            if self.config.weighted_loss_method == 'openchat':
                return batch["target_weights"].sum(dtype=torch.float64)
            return (batch["target_weights"] > 0).sum().to(torch.float64)
        return (batch["target_ids"] != self.config.ignore_index).sum().to(torch.float64)

    def compute_global_loss_denominator(self, micro_batches):
        """
        Sum of loss normalizers over ALL micro-batches of the current optimizer step
        (all gradient accumulation steps) and ALL data-parallel ranks.

        Dividing every micro-batch's summed loss by this single global value (instead of by
        its own local token count) makes the accumulated gradient equal to the gradient of
        the true global per-token mean, independently of how answer tokens are distributed
        between packed windows, micro-batches and ranks.
        """
        if self.config.training_type not in ('pre', 'sft'):
            return None
        denominator = torch.zeros(1, dtype=torch.float64, device=micro_batches[0]["target_ids"].device)
        for batch in micro_batches:
            denominator += self.get_local_loss_denominator(batch)
        denominator = self.dist_all_reduce(denominator, op=dist.ReduceOp.SUM)
        return denominator.squeeze(0)

    def normalize_summed_loss(self, loss_sum, global_denominator):
        """
        Turn a summed (not averaged) loss into a contribution to the global mean.

        DDP/FSDP average gradients across data-parallel ranks (divide by dp_world_size),
        so we multiply by dp_world_size to cancel that out. Gradient accumulation sums
        gradients over micro-steps, so no further division by gradient_accumulation_steps
        is needed: sum over micro-steps and ranks of loss_sum / global_denominator is exactly
        the global mean.
        """
        scale = self.dp_world_size / global_denominator.clamp(min=1e-12)
        return loss_sum * scale.to(loss_sum.dtype)

    def normalize_auxiliary_loss(self, loss_sum, local_denominator, across_ranks):
        """
        Normalization for auxiliary (DFlash draft / selector) losses, whose denominators depend
        on the model's own predictions and therefore cannot be computed before the forward pass.
        With across_ranks=True the denominator is summed over all data-parallel ranks, so tokens
        on different ranks get equal weight (exact global mean within a micro step).
        """
        denominator = local_denominator.to(torch.float64).reshape(1)
        if across_ranks:
            denominator = self.dist_all_reduce(denominator, op=dist.ReduceOp.SUM)
            scale = self.dp_world_size / denominator.clamp(min=1)
        else:
            scale = 1.0 / denominator.clamp(min=1)
        return loss_sum * scale.squeeze(0).to(loss_sum.dtype)

    def compute_logits_and_loss(self, batch, last_gas_step):
        with self.model_ctx:
            return self.model(**batch)
    
    def model_forward_step(self, batch, last_gas_step):
        with self.model_ctx:
            return self.model(**batch)
    
    @torch.no_grad()
    def evaluate_val_loss(self):
        self.model.eval()
        validation_metrics = torch.zeros(5, dtype=torch.float64, device=self.config.device)
        try:
            for batch, sample_count in self.val_dataloader.iter_validation_batches():
                model_output = self.forward_step(batch, 1, False)
                if not sample_count:
                    continue

                # Supervised loss is a token mean, DPO loss is a mean over pairs.
                loss_weight = sample_count if model_output.loss_denominator is None else model_output.loss_denominator.item()
                accuracy_weight = model_output.accuracy_denominator
                if accuracy_weight is None:
                    accuracy_weight = model_output.unmasked_labels
                validation_metrics[0] += model_output.loss.item() * loss_weight
                validation_metrics[1] += model_output.unmasked_labels
                validation_metrics[2] += model_output.accuracy * accuracy_weight
                validation_metrics[3] += accuracy_weight
                validation_metrics[4] += loss_weight
            validation_metrics = self.dist_all_reduce(validation_metrics, op=dist.ReduceOp.SUM)
            if validation_metrics[4].item() <= 0:
                raise ValueError("Validation split contains no targets with positive weight")
            val_loss = (validation_metrics[0] / validation_metrics[4]).float()
            val_acc = validation_metrics[2] / validation_metrics[3].clamp(min=1)
            return val_loss, validation_metrics[1], val_acc
        finally:
            self.model.train()

    def evaluate(self):
        eval_time = time.time()
        val_loss_t, unmasked_labels_t, val_acc_t = self.evaluate_val_loss()
        eval_time = time.time() - eval_time

        val_loss = val_loss_t.item()

        if not self.config.eval_only and self.train_ctx.iter_num > self.start_iter and val_loss < self.train_ctx.best_val_loss:
            self.train_ctx.best_val_loss = val_loss
            if self.config.save_best_checkpoint:
                self.save_checkpoint('ckpt')
                
        if self.train_ctx.master_process:
            val_acc = val_acc_t.item()
            unmasked_labels = int(unmasked_labels_t.item())
            val_ppl = torch.exp(val_loss_t).item()
            diff_best_losses = self.train_ctx.best_val_loss - self.train_ctx.best_train_loss
            logger.info(
                f"iter {self.train_ctx.iter_num:,}: val loss={val_loss:.4f} ppl={val_ppl:.4f} acc={val_acc:.4f} "
                f"(best loss={self.train_ctx.best_val_loss:.4f}, diff={diff_best_losses:.4f}), tokens {unmasked_labels:,}"
            )
            if self.config.log_metrics:
                self.metrics_logger.log_metrics({
                    "eval/time": eval_time*1000,
                    "eval/loss": val_loss,
                    "eval/ppl": val_ppl,
                    "eval/acc": val_acc,
                    "eval/tokens": unmasked_labels,
                    "eval/best_loss": self.train_ctx.best_val_loss,
                    "eval/diff_best_losses": diff_best_losses
                })
        self.trigger_gc()

    def prepare_dflash_anchor_positions(
        self,
        target_ids: torch.Tensor,
        A: int,
    ) -> torch.Tensor:
        """
        Prepare A anchor positions per sample from target_ids (B, T).

        Anchor positions are selected exclusively from valid (non-ignore_index) token
        positions whenever possible. Two selection strategies are supported depending
        on the random_sampling flag in dflash_config:

        - evenly-spaced (default): A positions are spread uniformly across the valid
            block, maximising the distance between consecutive anchors.
        - random (random_sampling=True): A positions are drawn without replacement
            from the valid block, with random spacing between anchors.

        When valid_count >= A: A positions are selected from valid tokens only,
                            using the active strategy (evenly-spaced or random).
        When valid_count < A:  all valid positions are taken and the remainder is
                            padded with ignore_index positions to reach A.
                            No index repetitions occur in either case.

        Args:
            target_ids:  (B, T) int tensor of token labels; may contain ignore_index
            A:           number of anchor positions to select per sample

        Returns:
            anchor_pos:  (B, A) long tensor of selected positions along dim T
        """
        device = target_ids.device
        B, T = target_ids.shape

        valid_mask  = target_ids != self.config.ignore_index
        valid_count = valid_mask.sum(dim=1) # (B,)

        # Stable descending argsort puts all valid positions first, 
        # invalid ones after, preserving their original relative order within each group
        sort_order = valid_mask.long().argsort(dim=1, descending=True, stable=True) # (B, T)

        # Path A: valid_count >= A
        random_sampling = self.config.dflash_config.get("random_sampling", False)
        if random_sampling:
            # Shuffle only within the valid block of each sample to guarantee that
            # the first A columns remain exclusively valid indices.
            scores = torch.rand(B, T, device=device) # (B, T) uniform in [0, 1)

            # Build a position mask: True for slots that belong to the valid block
            col_idx = torch.arange(T, device=device).unsqueeze(0) # (1, T)
            valid_block_mask = col_idx < valid_count.unsqueeze(1) # (B, T)

            # Clamp invalid block scores to 1.0 so they always sort after valid block scores
            scores = torch.where(valid_block_mask, scores, torch.ones_like(scores))

            # Argsort over the modified scores: valid positions (score < 1.0) come first
            # in random order; invalid positions (score == 1.0) follow in arbitrary order
            shuffled = sort_order.gather(1, scores.argsort(dim=1)) # (B, T)
            indices_a = shuffled[:, :A] # (B, A)
        else:
            # Linspace over [0, valid_count - 1] produces exactly A unique local indices
            # into the valid block - no repetitions since we map A slots onto >= A points
            end_a   = (valid_count.clamp(min=1) - 1).float().unsqueeze(1) # (B, 1)
            t       = torch.linspace(0, 1, A, device=device).unsqueeze(0) # (1, A)
            local_a = (t * end_a).round().long() # (B, A)
            indices_a = sort_order.gather(1, local_a) # (B, A)

        # Path B: valid_count < A
        # sort_order[:, :A] already contains all valid indices followed by unique
        # invalid ones - no linspace needed, no repetitions by construction
        indices_b = sort_order[:, :A] # (B, A)

        use_a = (valid_count >= A).unsqueeze(1)
        anchor_pos = torch.where(use_a, indices_a, indices_b) # (B, A)
        
        return anchor_pos

    def supervised_forward_step(self, batch, gradient_accumulation_steps, last_gas_step, global_loss_denominator=None):
        """
        global_loss_denominator:
            - training: output of compute_global_loss_denominator() for the whole optimizer step;
              the loss is summed over tokens and divided by this global value
            - None (e.g. evaluation): the loss is a local mean over this micro-batch
        """
        if self.config.dflash_config:
            eos_token_id = self.config.dflash_config.get("eos_token_id")
            num_anchors = self.config.dflash_config.get("anchor_count", batch["target_ids"].size(1) // self.draft_block_size)
            masked_target_ids = batch["target_ids"][:, :-(self.draft_block_size-1)].clone()
            if eos_token_id is not None:
                masked_target_ids[masked_target_ids == eos_token_id] = self.config.ignore_index

            anchor_pos = self.prepare_dflash_anchor_positions(masked_target_ids, num_anchors)
            batch["anchor_pos"] = anchor_pos

        logits, draft_logits, draft_hidden = self.model_forward_step(batch, last_gas_step)
        per_token_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            batch["target_ids"].view(-1),
            ignore_index=self.config.ignore_index,
            reduction="none"
        )
        if self.uses_weighted_loss(batch):
            assert draft_logits is None, "Draft logits are not supported for weighted loss"
            per_token_loss = batch["target_weights"].view(-1) * per_token_loss
        # accumulate in fp32 so the loss value is not degraded by low-precision logits
        loss_sum = per_token_loss.float().sum()
        local_loss_denominator = self.get_local_loss_denominator(batch)

        if global_loss_denominator is not None:
            # sum / (global number of tokens over all micro-steps and ranks) -> true global mean,
            # already accounts for gradient accumulation, so it is NOT divided by it again below
            loss = self.normalize_summed_loss(loss_sum, global_loss_denominator)
        else:
            loss = loss_sum / local_loss_denominator.clamp(min=1e-12).to(loss_sum.dtype)
            if gradient_accumulation_steps > 1:
                loss = loss / gradient_accumulation_steps
        
        unmasked_labels = torch.sum(batch["target_ids"].view(-1) != self.config.ignore_index).item()
        accuracy = (logits.argmax(dim=-1) == batch["target_ids"]).sum().item() / unmasked_labels if unmasked_labels > 0 else 0

        draft_loss = None
        draft_accuracy = 0.0
        draft_unmasked_labels = 0
        draft_ignored_groups = 0
        draft_accepted_groups = 0
        draft_acceptance_length = 0.0
        selector_accuracy = 0.0
        candidate_recall = 0.0
        if draft_logits is not None:
            B = batch["target_ids"].size(0)

            with torch.no_grad():
                target_predicted_ids = logits.argmax(dim=-1)  # (B, T)
                target_predicted_ids[batch["target_ids"] == self.config.ignore_index] = self.config.ignore_index

            padded = F.pad(
                target_predicted_ids,
                (1, self.draft_block_size),
                value=self.config.ignore_index,
            )
            draft_labels = padded[:, 1:].unfold(1, self.draft_block_size, 1) # (B, T, draft_block_size)

            # Select only the anchor positions
            anchor_idx = anchor_pos.unsqueeze(-1).expand(-1, -1, self.draft_block_size)
            draft_labels = draft_labels.gather(1, anchor_idx) # (B, A, draft_block_size)

            # Mask groups containing EOS - tokens after EOS are unpredictable
            if eos_token_id is not None:
                group_has_eos = (draft_labels == eos_token_id).any(dim=-1, keepdim=True)
                draft_labels = draft_labels.masked_fill(group_has_eos, self.config.ignore_index)

            # If any label in a group is ignore_index, mask the entire group
            group_has_ignore = (draft_labels == self.config.ignore_index).any(dim=-1, keepdim=True)
            draft_labels = draft_labels.masked_fill(group_has_ignore, self.config.ignore_index)

            draft_labels[:, :, 0] = self.config.ignore_index
            draft_labels = draft_labels.contiguous().view(B, num_anchors * self.draft_block_size)

            draft_ignored_groups = group_has_ignore.squeeze(-1).sum().item()
            draft_total_groups = B * num_anchors
            draft_accepted_groups = draft_total_groups - draft_ignored_groups

            gamma = self.config.dflash_config.get("loss_decay_gamma", self.draft_block_size / math.log(10))
            k = torch.arange(self.draft_block_size, device=draft_logits.device)
            position_weights = torch.exp(-k / gamma)  # (draft_block_size,)

            weight_map = position_weights.unsqueeze(0).unsqueeze(0).expand(B, num_anchors, -1)
            weight_map = weight_map.reshape(B, num_anchors * self.draft_block_size)
            weight_map = weight_map * (draft_labels != self.config.ignore_index).float()

            per_token_loss = F.cross_entropy(
                draft_logits.view(-1, draft_logits.size(-1)),
                draft_labels.view(-1),
                ignore_index=self.config.ignore_index,
                reduction="none",
            )
            draft_loss = self.normalize_auxiliary_loss(
                (per_token_loss.float() * weight_map.view(-1)).sum(),
                weight_map.sum(dtype=torch.float64),
                across_ranks=global_loss_denominator is not None,
            )

            draft_unmasked_labels = torch.sum(draft_labels.view(-1) != self.config.ignore_index).item()
            draft_predictions = draft_logits.view(-1, draft_logits.size(-1)).argmax(1)
            draft_accuracy = (
                (draft_predictions == draft_labels.view(-1)).sum().item()
                / draft_unmasked_labels
                if draft_unmasked_labels > 0 else 0.0
            )

            draft_labels_grouped = draft_labels.view(B, num_anchors, self.draft_block_size)
            draft_preds_grouped = draft_predictions.view(B, num_anchors, self.draft_block_size)
            active_mask = (draft_labels_grouped != self.config.ignore_index)
            has_active = active_mask.any(dim=-1)
            if has_active.any():
                correct = (draft_preds_grouped == draft_labels_grouped) & active_mask
                breaks_prefix = active_mask & ~correct
                no_break_so_far = (~breaks_prefix).cumprod(dim=-1)
                acceptance_length_per_group = (no_break_so_far & active_mask).sum(dim=-1).float()
                draft_acceptance_length = acceptance_length_per_group[has_active].mean().item()

            if draft_hidden is not None and self.selector_loss_weight > 0:
                selector = self.model.get_dflash().candidate_selector
                C = draft_hidden.size(-1)
                V = draft_logits.size(-1)

                hidden_grouped = draft_hidden.view(B, num_anchors, self.draft_block_size, C)
                logits_grouped = draft_logits.view(B, num_anchors, self.draft_block_size, V)

                # position 0 of every block is the anchor's own (real) token, so
                # positions 1..block_size-1 are the ones with an in-block predecessor
                pred_ids = draft_labels_grouped[:, :, :-1]      # (B, A, block-1) ground-truth predecessor
                target_ids_t = draft_labels_grouped[:, :, 1:]   # (B, A, block-1) ground-truth token at t
                hidden_t = hidden_grouped[:, :, 1:]             # (B, A, block-1, C)
                logits_t = logits_grouped[:, :, 1:]             # (B, A, block-1, V)

                valid_pred = pred_ids != self.config.ignore_index
                safe_pred_ids = pred_ids.clamp(min=0)  # avoid an embedding lookup on ignore_index

                top_vals, top_ids = logits_t.topk(selector.top_k, dim=-1)      # (B, A, block-1, k)
                scores = selector(hidden_t, safe_pred_ids, top_ids, top_vals)  # (B, A, block-1, k)

                match = top_ids == target_ids_t.unsqueeze(-1)
                has_target = match.any(dim=-1)
                target_idx = match.float().argmax(dim=-1)
                valid_mask = has_target & valid_pred & (target_ids_t != self.config.ignore_index)

                per_pos_ce = F.cross_entropy(
                    scores.reshape(-1, selector.top_k),
                    target_idx.reshape(-1),
                    reduction="none",
                ).view_as(target_idx)

                selector_denom = valid_mask.sum().clamp(min=1)
                selector_loss = self.normalize_auxiliary_loss(
                    (per_pos_ce.float() * valid_mask.float()).sum(),
                    valid_mask.sum(dtype=torch.float64),
                    across_ranks=global_loss_denominator is not None,
                )
                draft_loss = draft_loss + self.selector_loss_weight * selector_loss

                recall_denom = valid_pred.sum().clamp(min=1)
                candidate_recall = (has_target & valid_pred).float().sum().item() / recall_denom.item()
                with torch.no_grad():
                    selector_pred_idx = scores.argmax(dim=-1)
                    selector_correct = (selector_pred_idx == target_idx) & valid_mask
                    selector_accuracy = selector_correct.sum().item() / selector_denom.item()

        if gradient_accumulation_steps > 1 and draft_loss is not None:
            # the main loss is already normalized for gradient accumulation (see above);
            # the draft loss depends on the model's predictions, so its global denominator
            # over all micro-steps is unknown before backward - scale it per micro step
            draft_loss = draft_loss / gradient_accumulation_steps
        
        return ModelOutput(
            loss=loss,
            loss_denominator=local_loss_denominator,
            accuracy=accuracy,
            unmasked_labels=unmasked_labels,
            draft_loss=draft_loss,
            draft_accuracy=draft_accuracy,
            draft_unmasked_labels=draft_unmasked_labels,
            selector_accuracy=selector_accuracy,
            candidate_recall=candidate_recall,
            draft_ignored_groups=draft_ignored_groups,
            draft_accepted_groups=draft_accepted_groups,
            draft_acceptance_length=draft_acceptance_length,
        )

    def dpo_forward_step(self, batch, gradient_accumulation_steps, last_gas_step):
        policy_chosen_logits, _, _ = self.model_forward_step({"input_ids": batch["chosen_input_ids"], "target_ids": batch["chosen_target_ids"]}, last_gas_step)
        policy_rejected_logits, _, _ = self.model_forward_step({"input_ids": batch["rejected_input_ids"], "target_ids": batch["rejected_target_ids"]}, last_gas_step)
        policy_chosen_logps = get_log_prob(policy_chosen_logits, batch["chosen_target_ids"], self.config.ignore_index)
        policy_rejected_logps = get_log_prob(policy_rejected_logits, batch["rejected_target_ids"], self.config.ignore_index)
        
        assert "reference_chosen_logps" in batch and batch["reference_chosen_logps"] is not None
        reference_chosen_logps = batch["reference_chosen_logps"]
        reference_rejected_logps = batch["reference_rejected_logps"]
        
        # calculate DPO loss
        chosen_rewards = self.config.dpo_chosen_beta * (policy_chosen_logps - reference_chosen_logps)
        rejected_rewards = self.config.dpo_rejected_beta * (policy_rejected_logps - reference_rejected_logps)
        reward_penalty = self.config.dpo_penalty_lambda * torch.maximum(torch.zeros_like(policy_chosen_logps), reference_chosen_logps - policy_chosen_logps)
        dpo_loss = -F.logsigmoid(chosen_rewards - rejected_rewards - reward_penalty).mean()
        
        if gradient_accumulation_steps > 1:
            dpo_loss = dpo_loss / gradient_accumulation_steps # scale the loss to account for micro steps
            
        chosen_unmasked_labels = torch.sum(batch["chosen_target_ids"].view(-1) != self.config.ignore_index).item()
        rejected_unmasked_labels = torch.sum(batch["rejected_target_ids"].view(-1) != self.config.ignore_index).item()
        unmasked_labels = chosen_unmasked_labels + rejected_unmasked_labels
        
        accuracy = (policy_chosen_logits.max(2).indices == batch["chosen_target_ids"]).sum().item() / chosen_unmasked_labels if chosen_unmasked_labels > 0 else 0
        
        if last_gas_step and self.config.log_interval > 0 and self.train_ctx.iter_num % self.config.log_interval == 0:
            chosen_rewards = chosen_rewards.detach() 
            rejected_rewards = rejected_rewards.detach()
            reward_accuracies = (chosen_rewards > rejected_rewards).float().mean()
            reward_margins = (chosen_rewards - rejected_rewards).mean()
            chosen_rewards = chosen_rewards.mean()
            rejected_rewards = rejected_rewards.mean()
            reward_penalty = reward_penalty.mean()

            policy_chosen_logps = policy_chosen_logps.detach()
            policy_rejected_logps = policy_rejected_logps.detach()
            policy_accuracies = (policy_chosen_logps > policy_rejected_logps).float().mean()
            policy_chosen_logps = policy_chosen_logps.mean()
            policy_rejected_logps = policy_rejected_logps.mean()
            
            metrics = torch.tensor([
                1,
                reward_accuracies.item(),
                reward_margins.item(),
                chosen_rewards.item(),
                rejected_rewards.item(),
                reward_penalty.item(),
                policy_accuracies.item(),
                policy_chosen_logps.item(),
                policy_rejected_logps.item()
            ]).to(self.config.device)
            metrics = self.dist_all_reduce(metrics, op=dist.ReduceOp.SUM)
            
            if self.train_ctx.master_process:
                cnt = metrics[0].item()
                reward_accuracies = metrics[1].item() / cnt
                reward_margins = metrics[2].item() / cnt
                chosen_rewards = metrics[3].item() / cnt
                rejected_rewards = metrics[4].item() / cnt
                reward_penalty = metrics[5].item() / cnt
                policy_accuracies = metrics[6].item() / cnt
                policy_chosen_logps = metrics[7].item() / cnt
                policy_rejected_logps = metrics[8].item() / cnt
                if self.config.log_metrics:
                    self.metrics_logger.log_metrics({
                        "dpo/rewards/accuracies": reward_accuracies,
                        "dpo/rewards/margins": reward_margins,
                        "dpo/rewards/chosen": chosen_rewards,
                        "dpo/rewards/rejected": rejected_rewards,
                        "dpo/rewards/penalty": reward_penalty,
                        "dpo/logps/chosen": policy_chosen_logps,
                        "dpo/logps/rejected": policy_rejected_logps,
                        "dpo/logps/accuracies": policy_accuracies
                    })
                else:
                    logger.info(
                        f"iter {self.train_ctx.iter_num:,}: "
                        f"reward_acc={reward_accuracies:.4f} reward_marg={reward_margins:.4f} "
                        f"reward_chosen={chosen_rewards:.4f} reward_rejected={rejected_rewards:.4f} "
                        f"reward_penalty={reward_penalty:.4f}"
                    )
        
        return ModelOutput(
            loss=dpo_loss,
            accuracy_denominator=chosen_unmasked_labels,
            accuracy=accuracy,
            unmasked_labels=unmasked_labels
        )
        
    def forward_step(self, batch, gradient_accumulation_steps, last_gas_step, global_loss_denominator=None):
        if self.config.training_type == 'pre' or self.config.training_type == 'sft':
            return self.supervised_forward_step(batch, gradient_accumulation_steps, last_gas_step, global_loss_denominator)
        elif self.config.training_type == 'dpo':
            return self.dpo_forward_step(batch, gradient_accumulation_steps, last_gas_step)
        else:
            raise ValueError(f"Unknown training type: {self.config.training_type}")
    
    def train(self):
        self.trigger_gc()
        logger.info(f"Training configuration:\n{pprint.pformat(self.config)}")
        total_batch_size = self.config.batch_size * self.config.gradient_accumulation_steps * self.dp_world_size
        total_tokens_per_iter = self.config.block_size * total_batch_size
        logger.info(f"Starting training (run id: {self.train_ctx.run_uuid}, world size: {self.train_ctx.world_size}, total batch size: {total_batch_size})")
        self.start_iter = self.train_ctx.iter_num
        self.start_timestamp = datetime.datetime.now()
        self.eta_start = None
        current_epoch = self.train_dataloader.epoch
        current_num_loaded_files = self.train_dataloader.get_num_loaded_files()
        iter_metrics = torch.zeros(12).to(self.config.device)
        next_batch = self.train_dataloader.get_train_batch() # fetch the very first batch
        while next_batch is not None and self.has_next_iter_to_perform():
            if current_epoch < self.train_dataloader.epoch:
                ckpt_file_name = f'epoch_{current_epoch}'
                self.save_checkpoint(ckpt_file_name, model_only=True, epoch_ckpt=True)
                if self.config.epoch_completion_hook_program and self.train_ctx.master_process:
                    pid = self.run_checkpoint_hook_program(self.config.epoch_completion_hook_program, current_epoch, ckpt_file_name)
                    logger.info(f"Epoch completion hook program started with pid {pid}")
                current_epoch = self.train_dataloader.epoch
                current_num_loaded_files = self.train_dataloader.get_num_loaded_files()
            elif self.config.save_checkpoint_on_dataset_reload and current_num_loaded_files != self.train_dataloader.get_num_loaded_files():
                ckpt_file_name = f'ds_reload_{current_epoch}-{current_num_loaded_files}'
                self.save_checkpoint(ckpt_file_name, model_only=True, epoch_ckpt=False)
                current_num_loaded_files = self.train_dataloader.get_num_loaded_files()
            elif self.config.should_override_config(self.train_ctx.iter_num):
                self.config.override_config_properties()
            

            # evaluate the loss on train/val sets and write best checkpoint
            if self.should_evaluate():
                self.evaluate()
                
            if self.should_save_last_checkpoint():
                ckpt_file_name = 'last_eval_ckpt'
                self.save_checkpoint(ckpt_file_name)
                if self.config.regular_checkpoint_hook_program and self.train_ctx.master_process:
                    pid = self.run_checkpoint_hook_program(self.config.regular_checkpoint_hook_program, current_epoch, ckpt_file_name)
                    logger.info(f"Regular checkpoint hook program started with pid {pid}")
            
            accuracy = 0
            iter_metrics.zero_()
            batch_mfu_excluded_time = 0
            timer = time.time()
            fwdbwd_time = time.time()

            # Collect all micro-batches of this optimizer step up front, so the loss can be
            # normalized by the GLOBAL number of tokens (all micro-steps and all DP ranks)
            # before the first backward pass. Only the first micro-batch of the next step is
            # prefetched ahead (below), which keeps the checkpointed dataloader offset unchanged.
            mfu_excluded_time = time.time()
            micro_batches = [next_batch]
            for _ in range(self.config.gradient_accumulation_steps - 1):
                micro_batch = self.train_dataloader.get_train_batch()
                if micro_batch is None:
                    break # the last step of the last epoch can be shorter
                micro_batches.append(micro_batch)
            gas = len(micro_batches)
            # Count sequences per rank for throughput and MFU, including both sides of each DPO pair.
            step_samples = sum(self.get_num_samples(b) for b in micro_batches)
            next_batch = None
            global_loss_denominator = self.compute_global_loss_denominator(micro_batches)
            batch_mfu_excluded_time += time.time() - mfu_excluded_time

            # forward backward update, with optional gradient accumulation to simulate larger batch size
            for micro_step in range(gas):
                last_gas_step = (micro_step == gas - 1)
                batch = micro_batches[micro_step]
                micro_batches[micro_step] = None # release the reference as soon as possible
                model_output = self.forward_step(batch, gas, last_gas_step, global_loss_denominator)
                del batch
                
                mfu_excluded_time = time.time()
                loss = model_output.loss
                iter_metrics[0] += model_output.loss.item()
                iter_metrics[1] += model_output.unmasked_labels
                iter_metrics[2] += model_output.accuracy
                iter_metrics[3] += 1

                if model_output.draft_loss is not None:
                    loss += model_output.draft_loss * self.draft_loss_scaling_factor
                    iter_metrics[5] += model_output.draft_loss.item()
                    iter_metrics[6] += model_output.draft_accuracy
                    iter_metrics[7] += model_output.draft_ignored_groups
                    iter_metrics[8] += model_output.draft_accepted_groups
                    iter_metrics[9] += model_output.draft_acceptance_length
                    iter_metrics[10] += model_output.selector_accuracy
                    iter_metrics[11] += model_output.candidate_recall
                
                if last_gas_step:
                    # immediately async prefetch next batch while model is doing the forward pass on the GPU
                    next_batch = self.train_dataloader.get_train_batch()
                batch_mfu_excluded_time += time.time() - mfu_excluded_time
                
                # backward pass, with gradient scaling
                self.scaler.scale(loss).backward()
                
            # clip the gradient
            if self.config.grad_clip != 0.0:
                self.scaler.unscale_(self.optimizer)
                iter_metrics[4] += self.clip_grad_norm()
            
            mfu_excluded_time = time.time()
            # sync loss and acc over all processes
            iter_metrics = self.dist_all_reduce(iter_metrics, op=dist.ReduceOp.SUM)
            
            # adjust learning rate
            lr = calculate_learning_rate(self.train_ctx, self.config)
            if self.config.adaptive_learning_rate:
                lr = lr * math.sqrt(iter_metrics[1].item() / total_tokens_per_iter)
            muon_lr = apply_learning_rate(self.optimizer, lr, self.config)
            
            if self.train_ctx.master_process:
                # FIXME: CPU-GPU sync point, could be done when logging metrics
                self.train_ctx.processed_tokens += int(iter_metrics[1])
            batch_mfu_excluded_time += time.time() - mfu_excluded_time
            
            # step the optimizer and scaler
            self.scaler.step(self.optimizer)
            self.scaler.update()
            # flush the gradients as soon as we can, no need for this memory anymore
            self.optimizer.zero_grad(set_to_none=True)
            fwdbwd_time = time.time() - fwdbwd_time - batch_mfu_excluded_time

            if self.train_ctx.iter_num == self.start_iter + 1:
                self.eta_start = time.monotonic()
            if self.device_type == 'cuda' and self.train_ctx.master_process and self.train_ctx.iter_num == self.start_iter + 4:
                logger.info(
                    f"CUDA peak memory after 5 steps: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
                    f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved"
                )

            if self.should_log_metrics():
                iter_time = time.time() - timer
                iter_metrics_cpu = iter_metrics.cpu()
                lossf = iter_metrics_cpu[0].item() / self.dp_world_size
                ppl = torch.exp(torch.tensor(lossf)).item()
                accuracy = iter_metrics_cpu[2].item() / iter_metrics_cpu[3].item()
                draft_lossf = iter_metrics_cpu[5].item() / self.dp_world_size
                draft_accuracy = iter_metrics_cpu[6].item() / iter_metrics_cpu[3].item()
                draft_ignored_groups = iter_metrics_cpu[7].item() / iter_metrics_cpu[3].item()
                draft_accepted_groups = iter_metrics_cpu[8].item() / iter_metrics_cpu[3].item()
                draft_acceptance_length = iter_metrics_cpu[9].item() / iter_metrics_cpu[3].item()
                selector_accuracy = iter_metrics_cpu[10].item() / iter_metrics_cpu[3].item()
                candidate_recall = iter_metrics_cpu[11].item() / iter_metrics_cpu[3].item()
                dflash_metrics = draft_accepted_groups + draft_ignored_groups > 0
                selector_metrics = self.selector_loss_weight > 0 and dflash_metrics
                total_loss = lossf + draft_lossf * self.draft_loss_scaling_factor
                grad_norm = iter_metrics[4].item() / self.dp_world_size
                if self.config.mfu_flops_peak > 0 and self.train_ctx.iter_num > self.start_iter:
                    mfu = estimate_mfu(self.model_num_params, self.config, step_samples, fwdbwd_time)
                    mfu_str = f'{mfu*100:.2f}%'
                else:
                    mfu = -1.0
                    mfu_str = 'n/a'
                mtu = fwdbwd_time/iter_time # model time utilization
                step_tokens = self.config.block_size * step_samples * self.dp_world_size
                iter_time_ms = iter_time * 1000
                logger.info(
                    f"iter {self.train_ctx.iter_num:,}: loss {lossf:.4f}, ppl {ppl:.4f}, acc {accuracy:.4f}, "
                    f"iter time {iter_time_ms:.2f}ms, tokens {self.train_ctx.processed_tokens:,}, lr {lr:.8f}, "
                    + (f"muon lr {muon_lr:.8f}, " if self.config.optimizer in ('muon', 'muon_plus') else "") +
                    f"mfu {mfu_str}, mtu {mtu*100:.2f}%, epoch {self.train_dataloader.epoch}, "
                    f"ETA: {self.calculate_eta()}"
                )
                if dflash_metrics:
                    logger.info(
                        f"[dflash] iter {self.train_ctx.iter_num:,}: total loss {total_loss:.4f}, "
                        f"dLoss {draft_lossf:.4f}, dAcc {draft_accuracy:.4f}, "
                        f"groups accepted={draft_accepted_groups:.4f} ignored={draft_ignored_groups:.4f}, "
                        f"avg acceptance length={draft_acceptance_length:.2f}"
                    )
                if selector_metrics:
                    logger.info(
                        f"[dflash2] iter {self.train_ctx.iter_num:,}: selector acc {selector_accuracy:.4f}, "
                        f"candidate recall {candidate_recall:.4f}"
                    )

                if lossf < self.train_ctx.best_train_loss:
                    self.train_ctx.best_train_loss = lossf

                if self.config.log_metrics:
                    metrics = {
                        "train/loss": lossf,
                        "train/acc": accuracy,
                        "train/ppl": ppl,
                        "train/grad_norm": grad_norm,
                        "train/lr": lr,
                        "train/mtu": mtu,
                        "train/tokens_per_sec": (step_tokens/iter_time),
                        "train/tokens_per_gpu_per_sec": (step_tokens/self.train_ctx.world_size/iter_time),
                        "train/tokens": self.train_ctx.processed_tokens,
                        "train/epoch": self.train_dataloader.epoch,
                        "train/best_loss": self.train_ctx.best_train_loss,
                        "train/ds_offset": self.train_dataloader.dataset_offset,
                        "train/iter_time": iter_time_ms,
                    }
                    if mfu > 0:
                        metrics['train/mfu'] = mfu
                    if self.config.optimizer in ('muon', 'muon_plus'):
                        metrics['train/muon_lr'] = muon_lr
                    if dflash_metrics:
                        metrics['train/draft_loss'] = draft_lossf
                        metrics['train/draft_acc'] = draft_accuracy
                        metrics['train/total_loss'] = total_loss
                        metrics['train/draft_ignored_groups'] = draft_ignored_groups
                        metrics['train/draft_accepted_groups'] = draft_accepted_groups
                        metrics['train/draft_acceptance_length'] = draft_acceptance_length
                    if selector_metrics:
                        metrics['train/selector_acc'] = selector_accuracy
                        metrics['train/candidate_recall'] = candidate_recall
                    self.metrics_logger.log_metrics(metrics)
            self.train_ctx.iter_num += 1
            
        training_time = format_seconds_as_time((datetime.datetime.now() - self.start_timestamp).total_seconds())
        logger.info(f"Training finished in {training_time}")
        
        ckpt_file_name = 'final_ckpt'
        self.save_checkpoint(ckpt_file_name, model_only=True, epoch_ckpt=True)
        if self.config.epoch_completion_hook_program and self.train_ctx.master_process:
            pid = self.run_checkpoint_hook_program(self.config.epoch_completion_hook_program, current_epoch, ckpt_file_name)
            logger.info(f"Epoch completion hook program started with pid {pid}")
