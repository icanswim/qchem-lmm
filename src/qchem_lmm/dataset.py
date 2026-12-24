"""Minimal data collation utilities for qchem-lmm."""

from typing import Any, Sequence

import torch
from torch_geometric.data import Batch


class GraphCollator:
    """Collate PyG Data objects with Llama 3.x chat prompt tokens and optional target labels."""

    def __init__(
        self,
        tokenizer: Any,
        labels: bool = True,
        prefix_str: str = (
            "The following is a molecular structure graph representation. "
            "Analyze its properties: "
        ),
        suffix_str: str = "Predict the internal energy U0 value of this molecule: ",
        label_fmt: str = "{:.4f}",
    ):
        self.tokenizer = tokenizer
        self.labels = labels
        self.label_fmt = label_fmt

        self.prefix_str = (
            f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prefix_str}"
        )
        self.suffix_str = (
            f"\n{suffix_str}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        self.prefix_ids = self.tokenizer.encode(self.prefix_str, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(self.suffix_str, add_special_tokens=False)

    def __call__(self, molecules: Sequence[Any]) -> dict[str, Any]:
        batch_obj = Batch.from_data_list(list(molecules))
        batch_size = batch_obj.num_graphs

        prefix_ids = (
            torch.tensor(self.prefix_ids, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .clone()
        )
        suffix_ids = (
            torch.tensor(self.suffix_ids, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .clone()
        )

        labels = None
        y = getattr(batch_obj, "y", None)
        if self.labels and y is not None:
            label_strs = [f"{self.label_fmt.format(val)}<|eot_id|>" for val in y.reshape(-1).tolist()]
            encoded = self.tokenizer(label_strs, padding=False, add_special_tokens=False)["input_ids"]
            labels = [torch.tensor(ids, dtype=torch.long) for ids in encoded]

        if hasattr(batch_obj, "y"):
            del batch_obj.y

        return {
            "batch_obj": batch_obj,
            "prefix_ids": prefix_ids,
            "suffix_ids": suffix_ids,
            "labels": labels,
        }