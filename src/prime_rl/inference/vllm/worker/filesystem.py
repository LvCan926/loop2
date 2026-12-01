import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from prime_rl.inference.vllm.worker.weight_transfer import (
    WeightRPCMixin,
    checkpoint_weights,
    get_weight_model,
    load_weights_checkpoint_layerwise,
)

# This is to get type hints for the Worker class but not actually extend it at runtime as this is required by vLLM worker extension
if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

    Worker = Worker
else:
    Worker = object


class FileSystemWeightUpdateWorker(WeightRPCMixin, Worker):
    """vLLM worker extension for updating weights in-place using shared filesystem."""

    def liveness_probe(self) -> None:
        """Attach the opt-in Dory probe before the first validation request."""
        path = os.getenv("PRIME_DORY_INFER_PROBE")
        if path is None or getattr(self, "_dory_probe_active", False):
            return
        model = get_weight_model(self.model_runner, "model")
        backbone = model.backbone
        config = backbone.config
        first = backbone.layers[config.n_input_layers]
        loop_indices = []
        forwards = 0

        def record(_module, _args, kwargs):
            nonlocal forwards
            index = kwargs.get("loop_idx")
            if index is None:
                raise RuntimeError("First Dory recurrent block received no loop index")
            if index == 0:
                loop_indices.clear()
            loop_indices.append(index)
            if index == config.n_recurrent_loops - 1 and forwards < 40:
                entry = {
                    "pid": os.getpid(),
                    "configured_loops": config.n_recurrent_loops,
                    "executed_recurrent_block_calls": len(loop_indices),
                    "observed_loop_indices": list(loop_indices),
                    "kv_cache_mode": config.recurrent_kv_cache_mode,
                    "checkpoint": self.model_runner.model_config.model,
                }
                with Path(path).open("a") as out:
                    out.write(json.dumps(entry) + "\n")
                forwards += 1

        first.register_forward_pre_hook(record, with_kwargs=True)
        print(f"Dory probe enabled on worker {os.getpid()}, depth {config.n_recurrent_loops}", flush=True)
        self._dory_probe_active = True

    def update_weights_from_path(self, weight_path: str) -> None:
        """Update weights from a specified path in shared filesystem containing a HF-compatible checkpoint."""
        model = get_weight_model(self.model_runner, "model")
        weights = checkpoint_weights(model, weight_path, self.load_config)
        load_weights_checkpoint_layerwise(model, weights, self.model_runner.model_config, self.vllm_config)
