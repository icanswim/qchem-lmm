"""Minimal training, checkpointing, inference, and stability diagnostics for qchem-lmm."""

import fnmatch
import gc
import json
import logging
from pathlib import Path
from typing import Any

from peft import PeftModel
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import Trainer as HFTrainer, TrainerCallback, TrainingArguments

from qchem_lmm.dataset import GraphCollator
from qchem_lmm.model import GLMM

logger = logging.getLogger(__name__)


class GlmmSaveCallback(TrainerCallback):
    """Saves GNN, projector, and LoRA weights on checkpoint and tracks best eval_loss."""

    def __init__(self, trainer: "GlmmTrainer"):
        self.trainer = trainer
        self.best_eval_loss = float("inf")

    def on_save(self, args, state, control, **kwargs) -> None:
        ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        self.trainer.save_checkpoint(ckpt_dir, step=state.global_step)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs) -> None:
        if not metrics or "eval_loss" not in metrics:
            return
        current_loss = metrics["eval_loss"]
        if current_loss < self.best_eval_loss:
            self.best_eval_loss = current_loss
            best_dir = Path(args.output_dir) / "best_model"
            self.trainer.save_checkpoint(best_dir, metrics=metrics, step=state.global_step)
            logger.info("[Step %d] New best eval_loss: %.4f -> %s", state.global_step, current_loss, best_dir)


class GlmmTrainer:
    """Dependency-injected trainer for GLMM, consistent with cosmosis.learning.Trainer."""

    def __init__(
        self,
        model: GLMM,
        collator: GraphCollator,
        output_dir: str | Path = "./checkpoints/glmm",
    ):
        self.model = model
        self.collator = collator
        self.device = model.device
        self.output_dir = Path(output_dir)

    def fit(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset | None = None,
        epochs: int = 1,
        learning_rate: float = 1e-4,
        gradient_accumulation_steps: int = 2,
        batch_size: int = 8,
        eval_batch_size: int | None = None,
        warmup_steps: int | None = None,
        warmup_ratio: float = 0.05,
        eval_steps: int | float | None = None,
        save_steps: int | float | None = None,
        logging_steps: int | None = None,
        save_total_limit: int = 3,
        num_workers: int = 2,
    ) -> None:
        """Train GLMM using HuggingFace Trainer with custom multimodal checkpointing."""
        self.model.llm.enable_input_require_grads()

        is_dummy = getattr(self.model.llm, "use_dummy", False)
        has_cuda = torch.cuda.is_available()
        use_bf16 = getattr(self.model.llm, "compute_dtype", torch.float32) == torch.bfloat16
        has_val = val_dataset is not None

        eff_batch = batch_size * gradient_accumulation_steps
        steps_per_epoch = max(1, (len(train_dataset) + eff_batch - 1) // eff_batch)
        total_steps = max(1, steps_per_epoch * epochs)

        resolved_eval = eval_steps if eval_steps is not None else (1 if is_dummy else 0.2)
        resolved_save = save_steps if save_steps is not None else (1 if is_dummy else 0.2)
        resolved_log = (
            logging_steps if logging_steps is not None else (1 if is_dummy else max(1, min(50, total_steps // 20)))
        )
        resolved_warmup = (
            int(warmup_steps) if warmup_steps is not None else (0 if is_dummy else int(total_steps * warmup_ratio))
        )

        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=eval_batch_size or batch_size,
            eval_accumulation_steps=4,
            gradient_accumulation_steps=gradient_accumulation_steps,
            optim="adamw_torch_fused" if has_cuda else "adamw_torch",
            gradient_checkpointing=False,  # managed on base_model in Llama.__init__
            learning_rate=learning_rate,
            max_grad_norm=1.0,
            lr_scheduler_type="cosine",
            eval_strategy="steps" if has_val else "no",
            eval_steps=resolved_eval,
            save_strategy="steps",
            save_steps=resolved_save,
            save_total_limit=save_total_limit,
            load_best_model_at_end=False,
            prediction_loss_only=True,
            logging_steps=resolved_log,
            num_train_epochs=epochs,
            bf16=use_bf16,
            fp16=False,
            dataloader_num_workers=0 if is_dummy else num_workers,
            dataloader_pin_memory=has_cuda,
            report_to="none",
            remove_unused_columns=False,
            label_names=["labels"],
            warmup_steps=resolved_warmup,
        )

        hf_trainer = HFTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=self.collator,
            callbacks=[GlmmSaveCallback(self)],
        )

        def _save_args_only(output_dir: str | None = None, _internal_call: bool = False) -> None:
            out = Path(output_dir or hf_trainer.args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            torch.save(hf_trainer.args, out / "training_args.bin")

        hf_trainer.save_model = _save_args_only
        hf_trainer.train()
        self.cleanup()

    @torch.inference_mode()
    def predict(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        max_new_tokens: int = 32,
    ) -> list[str]:
        """Generate decoded text predictions for a dataset of molecular graphs."""
        prev_labels = self.collator.labels
        was_training = self.model.training
        had_grad_ckpt = self.model.llm.is_gradient_checkpointing

        self.collator.labels = False
        self.model.eval()
        if had_grad_ckpt:
            self.model.gradient_checkpointing_disable()

        eot_id = self.model.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        eos_ids = list({self.model.tokenizer.eos_token_id, eot_id} - {None})
        predictions: list[str] = []

        try:
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=self.collator)
            for batch in loader:
                batch.pop("labels", None)
                gen_ids = self.model.generate(
                    **batch,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    eos_token_id=eos_ids,
                    pad_token_id=self.model.tokenizer.pad_token_id,
                )
                predictions.extend(
                    self.model.tokenizer.batch_decode(
                        gen_ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                )
        finally:
            self.collator.labels = prev_labels
            if had_grad_ckpt:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            self.model.train(was_training)

        return predictions

    def save_checkpoint(
        self,
        save_dir: str | Path,
        metrics: dict[str, Any] | None = None,
        step: int | None = None,
    ) -> Path:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        self.model.llm.model.save_pretrained(save_path)
        self.model.tokenizer.save_pretrained(save_path)
        torch.save(self.model.gnn.state_dict(), save_path / "gnn.pt")
        torch.save(self.model.projection_layer.state_dict(), save_path / "projection_layer.pt")

        if step is not None or metrics:
            meta = {"step": step, **(metrics or {})}
            (save_path / "checkpoint_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        logger.info("Saved GLMM checkpoint to %s", save_path)
        return save_path

    def load_checkpoint(self, save_dir: str | Path) -> None:
        save_path = Path(save_dir)
        base_model = self.model.llm.model.unload()
        self.model.llm.model = PeftModel.from_pretrained(base_model, save_path, is_trainable=False)

        gnn_path = save_path / "gnn.pt"
        if gnn_path.exists():
            self.model.gnn.load_state_dict(
                torch.load(gnn_path, map_location=self.device, weights_only=True)
            )

        proj_path = save_path / "projection_layer.pt"
        if proj_path.exists():
            self.model.projection_layer.load_state_dict(
                torch.load(proj_path, map_location=self.device, weights_only=True)
            )

        self.model.eval()
        logger.info("Loaded GLMM checkpoint from %s", save_path)

    def cleanup(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


class StabilityHarness:
    """Context manager for auditing weights, activations, and gradients for NaN/Inf/explosions."""

    def __init__(
        self,
        model: nn.Module,
        enabled: bool = True,
        check_weights: bool = True,
        check_forward: bool = True,
        check_backward: bool = True,
        weight_max_threshold: float = 100.0,
        act_max_threshold: float = 1e4,
        grad_max_threshold: float = 1e4,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
        fail_fast: bool = True,
    ):
        self.model = model
        self.enabled = enabled
        self.check_weights = check_weights
        self.check_forward = check_forward
        self.check_backward = check_backward
        self.weight_max_threshold = weight_max_threshold
        self.act_max_threshold = act_max_threshold
        self.grad_max_threshold = grad_max_threshold
        self.include = include
        self.exclude = exclude or []
        self.fail_fast = fail_fast
        self._handles: list[Any] = []
        self.issues: list[str] = []

    def _matches(self, name: str) -> bool:
        if self.include and not any(fnmatch.fnmatch(name, pat) for pat in self.include):
            return False
        return not any(fnmatch.fnmatch(name, pat) for pat in self.exclude)

    def _record(self, msg: str) -> None:
        self.issues.append(msg)
        if self.fail_fast:
            raise RuntimeError(f"[StabilityHarness] {msg}")
        logger.warning("[StabilityHarness] %s", msg)

    def audit_weights(self, sanitize: bool = False) -> list[dict[str, Any]]:
        flagged: list[dict[str, Any]] = []
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if not self._matches(name) or p.numel() == 0 or not p.is_floating_point():
                    continue
                t = p.detach()
                n_nan = int(torch.isnan(t).sum().item())
                n_inf = int(torch.isinf(t).sum().item())
                finite = t[torch.isfinite(t)]
                max_abs = float(finite.abs().max().item()) if finite.numel() > 0 else float("inf")

                if n_nan > 0 or n_inf > 0 or max_abs > self.weight_max_threshold:
                    flagged.append({"name": name, "dtype": str(t.dtype), "nan": n_nan, "inf": n_inf, "max_abs": max_abs})
                    if sanitize:
                        bad = ~torch.isfinite(p) | (p.abs() > self.weight_max_threshold)
                        p[bad] = 0.0
                    else:
                        self._record(f"WEIGHT {name} | dtype={t.dtype} | nan={n_nan} | inf={n_inf} | max_abs={max_abs:.4g}")
        return flagged

    @classmethod
    def _iter_tensors(cls, obj: Any):
        if torch.is_tensor(obj):
            yield obj
        elif isinstance(obj, (tuple, list)):
            for x in obj:
                yield from cls._iter_tensors(x)
        elif isinstance(obj, dict):
            for x in obj.values():
                yield from cls._iter_tensors(x)

    def _attach_forward_hooks(self) -> None:
        for name, mod in self.model.named_modules():
            if not name or not self._matches(name) or len(list(mod.children())) > 0:
                continue

            def _fwd_hook(module, inp, out, n=name):
                for t in self._iter_tensors(out):
                    if not t.is_floating_point() or t.numel() == 0:
                        continue
                    if not torch.isfinite(t).all():
                        self._record(
                            f"FORWARD {n} ({type(module).__name__}) | dtype={t.dtype} | "
                            f"nan={torch.isnan(t).sum().item()} | inf={torch.isinf(t).sum().item()}"
                        )
                        return
                    max_abs = float(t.detach().abs().max().item())
                    if max_abs > self.act_max_threshold:
                        self._record(f"FORWARD {n} ({type(module).__name__}) | dtype={t.dtype} | max_abs={max_abs:.4g}")
                        return

            self._handles.append(mod.register_forward_hook(_fwd_hook))

    def _attach_backward_hooks(self) -> None:
        for name, p in self.model.named_parameters():
            if not p.requires_grad or not self._matches(name):
                continue

            def _bwd_hook(grad, n=name):
                if not torch.isfinite(grad).all():
                    self._record(
                        f"GRAD {n} | dtype={grad.dtype} | "
                        f"nan={torch.isnan(grad).sum().item()} | inf={torch.isinf(grad).sum().item()}"
                    )
                else:
                    max_abs = float(grad.detach().abs().max().item())
                    if max_abs > self.grad_max_threshold:
                        self._record(f"GRAD {n} | dtype={grad.dtype} | max_abs={max_abs:.4g}")
                return grad

            self._handles.append(p.register_hook(_bwd_hook))

    def attach(self) -> "StabilityHarness":
        if not self.enabled:
            return self
        if self.check_weights:
            self.audit_weights(sanitize=False)
        if self.check_forward:
            self._attach_forward_hooks()
        if self.check_backward:
            self._attach_backward_hooks()
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "StabilityHarness":
        return self.attach()

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.detach()
        return False