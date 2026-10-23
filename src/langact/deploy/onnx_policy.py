"""ONNX Runtime adapter with the same interface as LanguagePolicy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


class OnnxPolicy:
    def __init__(self, model_path: Path, config: dict):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.obs_dim = int(config["obs_dim"])
        self.action_dim = int(config["action_dim"])
        self.chunk_size = int(config.get("chunk_size", 1))
        self.goal_dim = int(config.get("goal_dim", 0))
        self.prev_action_dim = int(config.get("prev_action_dim", 0))

    def act(
        self,
        obs: torch.Tensor,
        text: torch.Tensor,
        goal: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> torch.Tensor:
        feeds = {
            "obs": obs.detach().cpu().numpy().astype(np.float32),
            "text": text.detach().cpu().numpy().astype(np.float32),
        }
        if self.goal_dim:
            assert goal is not None
            feeds["goal"] = goal.detach().cpu().numpy().astype(np.float32)
        if self.prev_action_dim:
            assert prev_action is not None
            feeds["prev_action"] = prev_action.detach().cpu().numpy().astype(np.float32)
        output = self.session.run(None, feeds)[0]
        return torch.from_numpy(output).reshape(
            output.shape[0], self.chunk_size, self.action_dim
        )
