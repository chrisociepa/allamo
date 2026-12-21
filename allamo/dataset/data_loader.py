import threading
import time
import torch
from allamo.configuration import AllamoConfiguration
from allamo.dataset.dataset import AllamoDataset
from allamo.logging import logger

class AllamoDataLoader:

    def __init__(self, config: AllamoConfiguration, train_split=True, rank=None, world_size=None):
        self.config = config
        self.batch_size = config.batch_size
        self.train_split = train_split
        self.rank = rank if rank is not None else 0
        self.world_size = world_size if world_size is not None else 1
        self.dataset_offset = 0
        self.epoch = 0
        self.pin_memory = True
        self.buffer = None
        self.buffer_lock = threading.Lock()
        self.buffer_thread = None
        self.init_datasets()
    
    def init_datasets(self):
        self.dataset = AllamoDataset(self.config, self.train_split, self.rank, self.world_size)
        self.split_name = 'train' if self.train_split else 'val'
        if not self.dataset.dataset_files:
            raise ValueError(f"No dataset files found for {self.split_name} split")
        logger.info(f"Dataset {self.split_name} split initialized with files: {','.join(self.dataset.dataset_files)}")
        
    def load_datasets(self):
        timer = time.time()
        self.dataset.load_next_dataset()
        dt = time.time() - timer
        logger.info(f"{(len(self.dataset)*self.world_size):,} samples loaded in {dt:.2f} secs")
    
    def prepare_dpo_samples(self, samples):
        chosen_input_ids = torch.stack([sample['chosen_input_ids'] for sample in samples]).to(torch.int64)
        chosen_target_ids = torch.stack([sample['chosen_target_ids'] for sample in samples]).to(torch.int64)
        rejected_input_ids = torch.stack([sample['rejected_input_ids'] for sample in samples]).to(torch.int64)
        rejected_target_ids = torch.stack([sample['rejected_target_ids'] for sample in samples]).to(torch.int64)
        reference_chosen_logps = torch.stack([sample['reference_chosen_logps'] for sample in samples]).to(torch.float32) if 'reference_chosen_logps' in samples[0] else None
        reference_rejected_logps = torch.stack([sample['reference_rejected_logps'] for sample in samples]).to(torch.float32) if 'reference_rejected_logps' in samples[0] else None
        
        if 'cuda' in self.config.device and self.pin_memory:
            chosen_input_ids = chosen_input_ids.pin_memory().to(self.config.device, non_blocking=True)
            chosen_target_ids = chosen_target_ids.pin_memory().to(self.config.device, non_blocking=True)
            rejected_input_ids = rejected_input_ids.pin_memory().to(self.config.device, non_blocking=True)
            rejected_target_ids = rejected_target_ids.pin_memory().to(self.config.device, non_blocking=True)
            if reference_chosen_logps is not None:
                reference_chosen_logps = reference_chosen_logps.pin_memory().to(self.config.device, non_blocking=True)
            if reference_rejected_logps is not None:
                reference_rejected_logps = reference_rejected_logps.pin_memory().to(self.config.device, non_blocking=True)
        else:
            chosen_input_ids = chosen_input_ids.to(self.config.device)
            chosen_target_ids = chosen_target_ids.to(self.config.device)
            rejected_input_ids = rejected_input_ids.to(self.config.device)
            rejected_target_ids = rejected_target_ids.to(self.config.device)
            if reference_chosen_logps is not None:
                reference_chosen_logps = reference_chosen_logps.to(self.config.device)
            if reference_rejected_logps is not None:
                reference_rejected_logps = reference_rejected_logps.to(self.config.device)
        return {
            "chosen_input_ids": chosen_input_ids,
            "chosen_target_ids": chosen_target_ids,
            "rejected_input_ids": rejected_input_ids,
            "rejected_target_ids": rejected_target_ids,
            "reference_chosen_logps": reference_chosen_logps,
            "reference_rejected_logps": reference_rejected_logps
        }
    
    def prepare_samples(self, samples):
        if self.config.training_type == 'dpo':
            return self.prepare_dpo_samples(samples)
        
        if isinstance(samples[0], dict):
            input_ids = torch.stack([sample['input_ids'] for sample in samples]).to(torch.int64)
            target_ids = torch.stack([sample['target_ids'] for sample in samples]).to(torch.int64)
            target_weights = torch.stack([sample['target_weights'] for sample in samples]).to(torch.float32) if 'target_weights' in samples[0] else None
            attn_mask = torch.stack([sample['attn_mask'] for sample in samples]) if 'attn_mask' in samples[0] else None
            input_pos = torch.stack([sample['input_pos'] for sample in samples]) if 'input_pos' in samples[0] else None
            seq_lens = [sample["seq_lens"] for sample in samples] if 'seq_lens' in samples[0] else None
        else:
            # The last window of a continuous validation file can be short.
            # Pad inputs with a valid token and exclude the padding from metrics.
            missing = self.dataset.sample_size - len(samples[-1]) if self.dataset.full_validation else 0
            if missing > 0:
                samples[-1] = torch.nn.functional.pad(samples[-1], (0, missing), value=0)
            input_ids = torch.stack([sample[:-1] for sample in samples]).to(torch.int64)
            target_ids = torch.stack([sample[1:] for sample in samples]).to(torch.int64)
            if missing > 0:
                target_ids[-1, -missing:] = self.config.ignore_index
            target_weights = None
            attn_mask = None
            input_pos = None
            seq_lens = None
        
        if 'cuda' in self.config.device and self.pin_memory:
            input_ids = input_ids.pin_memory().to(self.config.device, non_blocking=True)
            target_ids = target_ids.pin_memory().to(self.config.device, non_blocking=True)
            if target_weights is not None:
                target_weights = target_weights.pin_memory().to(self.config.device, non_blocking=True)
            if attn_mask is not None:
                attn_mask = attn_mask.pin_memory().to(self.config.device, non_blocking=True)
            if input_pos is not None:
                input_pos = input_pos.pin_memory().to(self.config.device, non_blocking=True)
        else:
            input_ids = input_ids.to(self.config.device)
            target_ids = target_ids.to(self.config.device)
            if target_weights is not None:
                target_weights = target_weights.to(self.config.device)
            if attn_mask is not None:
                attn_mask = attn_mask.to(self.config.device)
            if input_pos is not None:
                input_pos = input_pos.to(self.config.device)
        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
            "target_weights": target_weights,
            "attn_mask": attn_mask,
            "input_pos": input_pos,
            "seq_lens": seq_lens
        }
        
    def update_buffer(self, dataset):
        with self.buffer_lock:
            self.buffer = {
                "batch": self.prepare_samples(dataset[self.dataset_offset:self.dataset_offset+self.batch_size]),
                "offset": self.dataset_offset + self.batch_size
            }
    
    def reload_buffer(self, dataset):
        self.buffer = None
        if self.config.dataset_buffer and self.dataset_offset + self.batch_size <= len(dataset):
            self.buffer_thread = threading.Thread(target=self.update_buffer, args=(dataset,))
            self.buffer_thread.start()
        else:
            self.buffer_thread = None
            
    def get_batch_from_buffer(self, dataset):
        with self.buffer_lock:
            batch = self.buffer["batch"]
            self.dataset_offset = self.buffer["offset"]
        assert self.buffer_thread is None or not self.buffer_thread.is_alive()
        self.reload_buffer(dataset)
        return batch
        
    def get_train_batch(self):
        """
        Same as get_batch, but when num_train_epochs is set, the last epoch ends with
        a smaller batch instead of filling it with samples from the next epoch,
        and None is returned once all samples of the last epoch have been used.
        """
        limit = self.config.num_train_epochs
        if limit is not None and self.epoch + 1 == limit and self.get_num_loaded_files() == len(self.dataset.dataset_files):
            remaining = len(self.dataset) - self.dataset_offset
            if remaining == 0:
                return None
            if remaining < self.batch_size:
                samples = self.dataset[self.dataset_offset:len(self.dataset)]
                self.dataset_offset += remaining
                return self.prepare_samples(samples)
        return self.get_batch()

    def get_batch(self):
        if self.config.dataset_buffer and self.buffer_thread is not None:
            # get_batch may be called several times in a row (e.g. to collect all
            # micro-batches of an optimizer step); wait for the in-flight prefetch,
            # otherwise the same samples could be read twice or offsets could race
            self.buffer_thread.join()
        if self.config.dataset_buffer and self.buffer is not None:
            return self.get_batch_from_buffer(self.dataset)
        elif self.dataset_offset + self.batch_size <= len(self.dataset):
            samples = self.dataset[self.dataset_offset:self.dataset_offset+self.batch_size]
            self.dataset_offset += self.batch_size
        else:
            samples = []
            for _ in range(self.batch_size):
                if self.dataset_offset >= len(self.dataset):
                    self.reload_dataset(self.dataset)
                samples.append(self.dataset[self.dataset_offset])
                self.dataset_offset += 1
        self.reload_buffer(self.dataset)
        return self.prepare_samples(samples)
    
    def reload_dataset(self, dataset):
        if len(dataset.dataset_files) > 1:
            if dataset.load_next_dataset():
                # Epoch is not finished, we've just loaded next dataset file
                self.dataset_offset = 0
                return
            else:
                dataset.processed_files.clear()
                assert dataset.load_next_dataset(), 'Something very bad has happend and we are unable to reload dataset'
        self.dataset_offset = 0
        self.epoch += 1
        logger.info(f"Epoch {self.epoch} finished for {self.split_name} split")
    
    def get_num_loaded_files(self):
        return len(self.dataset.processed_files)
    
    def reset_offset(self):
        if self.buffer_thread is not None:
            self.buffer_thread.join()
        self.dataset_offset = 0
        self.buffer = None
        self.buffer_thread = None

    def iter_validation_batches(self):
        """Yield (batch, real sample count). Only limited evaluations keep a cursor."""
        # A runtime config override can switch between aligned and exact shards.
        if self.dataset.full_validation != (self.config.eval_iters <= 0):
            self.reset_offset()
            self.init_datasets()

        dataset = self.dataset
        if not dataset.full_validation:
            if not dataset.has_data():
                self.load_datasets()
                if not dataset.has_data():
                    raise ValueError("No usable validation samples found")
            for _ in range(self.config.eval_iters):
                yield self.get_batch(), self.batch_size
            return

        # A single file can stay in memory between evaluations.
        if len(dataset.dataset_files) == 1 and dataset.has_data():
            yield from self._validation_file_batches()
            return
        dataset.processed_files.clear()
        while dataset.load_next_dataset():
            yield from self._validation_file_batches()
            if len(dataset.processed_files) == len(dataset.dataset_files):
                break

    def _validation_file_batches(self):
        dataset = self.dataset
        for start in range(0, dataset.num_samples, self.batch_size * self.world_size):
            if start + self.rank >= dataset.num_samples:
                # Match the other ranks' forward count without counting a duplicate.
                yield self.prepare_samples(dataset[:1]), 0
            else:
                offset = start // self.world_size
                samples = dataset[offset:offset + self.batch_size]
                yield self.prepare_samples(samples), len(samples)
