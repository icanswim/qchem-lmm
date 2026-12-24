"""Minimal multimodal graph-LLM architectures (Llama, GLMM) for qchem-lmm."""

import logging
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    LlamaForCausalLM,
)

logger = logging.getLogger(__name__)


class Llama(nn.Module):
    """LoRA-wrapped Llama causal LM with optional 4-bit quantization and dummy test mode."""

    def __init__(
        self,
        model_id: str = "meta-llama/Llama-3.2-1B-Instruct",
        use_dummy: bool = False,
        load_in_4bit: bool = False,
        use_bf16: bool = False,
        gradient_checkpointing: bool = False,
        dummy_dir: str | Path = ".data/dummy",
        cache_dir: str | Path | None = "./model/huggingface",
        device: str | torch.device | None = None,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: Sequence[str] = ("q_proj", "v_proj", "k_proj", "o_proj"),
    ):
        super().__init__()
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_dummy = use_dummy
        self.load_in_4bit = load_in_4bit and not use_dummy
        self.model_id = str(self._build_dummy_model(model_id, Path(dummy_dir))) if use_dummy else model_id

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.compute_dtype = (
            torch.bfloat16
            if use_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float32
        )

        load_kwargs: dict[str, Any] = {
            "dtype": self.compute_dtype,
            "attn_implementation": "sdpa",
        }
        if not self.use_dummy and cache_dir:
            load_kwargs["cache_dir"] = str(cache_dir)

        if self.load_in_4bit:
            load_kwargs["device_map"] = {"": str(self.device)}
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self.compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=False,
            )
            base_model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
            base_model = prepare_model_for_kbit_training(
                base_model,
                use_gradient_checkpointing=gradient_checkpointing,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs).to(self.device)
            if gradient_checkpointing:
                base_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )

        base_model.config.use_cache = False
        self._sanitize_non_finite_weights(base_model)
        base_model.enable_input_require_grads()

        self.lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=list(target_modules),
            lora_dropout=lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        self.model = get_peft_model(base_model, self.lora_config)
        logger.info("Llama (%s) ready on %s (dtype=%s)", self.model_id, self.device, self.compute_dtype)

    @staticmethod
    def _sanitize_non_finite_weights(model: nn.Module, max_threshold: float = 100.0) -> None:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if not p.is_floating_point():
                    continue
                bad = ~torch.isfinite(p) | (p.abs() > max_threshold)
                if bad.any():
                    logger.warning("Sanitizing %d corrupted values in %s", bad.sum().item(), name)
                    p[bad] = 0.0

    @staticmethod
    def _build_dummy_model(source_id: str, dummy_dir: Path) -> Path:
        """Create and cache a tiny 2-layer Llama model for fast local testing."""
        if not dummy_dir.exists():
            dummy_dir.mkdir(parents=True, exist_ok=True)
            tokenizer = AutoTokenizer.from_pretrained(source_id)
            config = AutoConfig.from_pretrained(source_id)
            config.hidden_size = 64
            config.intermediate_size = 128
            config.num_hidden_layers = 2
            config.num_attention_heads = 4
            config.num_key_value_heads = 2

            dummy_model = LlamaForCausalLM(config).to(torch.bfloat16)
            dummy_model.save_pretrained(dummy_dir)
            tokenizer.save_pretrained(dummy_dir)
            logger.info("Saved dummy Llama model to %s", dummy_dir)
        return dummy_dir

    def forward(self, **kwargs: Any) -> Any:
        return self.model(**kwargs)

    def generate(self, **kwargs: Any) -> torch.Tensor:
        return self.model.generate(**kwargs)

    def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
        self.model.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self) -> None:
        self.model.gradient_checkpointing_disable()

    @property
    def is_gradient_checkpointing(self) -> bool:
        return bool(getattr(self.model, "is_gradient_checkpointing", False))

    def enable_input_require_grads(self) -> None:
        self.model.enable_input_require_grads()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()


class GLMM(nn.Module):
    """Graph Large Multimodal Model: encodes molecular graphs via a GNN and projects into an LLM."""

    def __init__(
        self,
        gnn: nn.Module,
        llm: Llama,
        out_dim: int = 256,
        llm_dim: int | None = None,
        device: str | torch.device | None = None,
    ):
        super().__init__()
        self.device = torch.device(
            device if device is not None else getattr(llm, "device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.llm = llm
        self.tokenizer = llm.tokenizer
        self.gnn = gnn.to(self.device)

        actual_llm_dim = llm_dim or self.llm.get_input_embeddings().embedding_dim
        self.projection_layer = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, actual_llm_dim),
        ).to(self.device)
        nn.init.normal_(self.projection_layer[1].weight, std=0.02)
        nn.init.zeros_(self.projection_layer[1].bias)

    def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
        self.llm.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self) -> None:
        self.llm.gradient_checkpointing_disable()

    def build_input(
        self,
        batch_obj: Any,
        prefix_ids: torch.Tensor,
        suffix_ids: torch.Tensor,
        labels: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        embed_layer = self.llm.get_input_embeddings()
        prefix_embed = embed_layer(prefix_ids.to(self.device))
        suffix_embed = embed_layer(suffix_ids.to(self.device))
        embed_dtype = prefix_embed.dtype

        label_embeds = None
        if labels is not None:
            labels = [lbl.to(self.device) for lbl in labels]
            label_embeds = [embed_layer(lbl) for lbl in labels]

        batch_obj = batch_obj.to(self.device)
        batch_size, ptr = batch_obj.num_graphs, batch_obj.ptr

        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            batch_gnn_embed = self.gnn(batch_obj)

        proj_dtype = self.projection_layer[1].weight.dtype
        batch_embed: list[torch.Tensor] = []
        batch_mask: list[torch.Tensor] = []
        batch_labels: list[torch.Tensor] = []

        for i in range(batch_size):
            gnn_embed = batch_gnn_embed[ptr[i] : ptr[i + 1]].to(proj_dtype)
            gnn_proj = self.projection_layer(gnn_embed).to(embed_dtype)

            segs = [prefix_embed[i], gnn_proj, suffix_embed[i]]
            if label_embeds is not None:
                segs.append(label_embeds[i])

            embed = torch.cat(segs, dim=0)
            seq_len = embed.size(0)
            batch_embed.append(embed)
            batch_mask.append(torch.ones(seq_len, dtype=torch.long, device=self.device))

            if labels is not None:
                lbl_ids = labels[i]
                ignore = torch.full((seq_len - lbl_ids.size(0),), -100, dtype=torch.long, device=self.device)
                batch_labels.append(torch.cat((ignore, lbl_ids), dim=0))

        padding_side = "right" if labels is not None else "left"
        padded_embed = pad_sequence(batch_embed, batch_first=True, padding_side=padding_side, padding_value=0.0)
        padded_mask = pad_sequence(batch_mask, batch_first=True, padding_side=padding_side, padding_value=0)
        padded_labels = (
            pad_sequence(batch_labels, batch_first=True, padding_side=padding_side, padding_value=-100)
            if labels is not None
            else None
        )
        return padded_embed, padded_mask, padded_labels

    def forward(
        self,
        batch_obj: Any = None,
        prefix_ids: torch.Tensor | None = None,
        suffix_ids: torch.Tensor | None = None,
        labels: list[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor | None]:
        batch_embed, batch_mask, batch_labels = self.build_input(
            batch_obj, prefix_ids, suffix_ids, labels=labels
        )
        outputs = self.llm(
            inputs_embeds=batch_embed,
            attention_mask=batch_mask,
            use_cache=False,
            return_dict=True,
        )

        loss = None
        if batch_labels is not None:
            shift_logits = outputs.logits[:, :-1, :]
            shift_labels = batch_labels[:, 1:]
            valid = shift_labels != -100
            loss = F.cross_entropy(shift_logits[valid].float(), shift_labels[valid])
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss={loss} | logits_max={shift_logits[valid].abs().max()}"
                )

        return {"loss": loss, "logits": outputs.logits}

    @torch.inference_mode()
    def generate(
        self,
        batch_obj: Any,
        prefix_ids: torch.Tensor,
        suffix_ids: torch.Tensor,
        **gen_kwargs: Any,
    ) -> torch.Tensor:
        batch_embed, batch_mask, _ = self.build_input(batch_obj, prefix_ids, suffix_ids, labels=None)
        return self.llm.generate(
            inputs_embeds=batch_embed,
            attention_mask=batch_mask,
            use_cache=True,
            **gen_kwargs,
        )