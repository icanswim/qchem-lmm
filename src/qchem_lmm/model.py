import os, fnmatch, json

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset


from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from torch_geometric.data import Batch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    LlamaForCausalLM,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


class Llama(nn.Module):
    def __init__(
        self,
        model_id="meta-llama/Llama-3.2-1B-Instruct",
        use_dummy=False,
        load_in_4bit=False,
        use_bf16=False,
        gradient_checkpointing=False,
        dummy_dir=".data/dummy",
        cache_dir="./model/huggingface",
        device="cuda:0",
    ):
        super().__init__()
        self.use_dummy = use_dummy
        self.load_in_4bit = load_in_4bit and not use_dummy
        self.model_id = self._build_dummy_model(model_id, dummy_dir) if use_dummy else model_id

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.compute_dtype = (
            torch.bfloat16
            if use_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float32
        )

        load_kwargs = {
            "dtype": self.compute_dtype,
            "attn_implementation": "sdpa",
        }
        if not self.use_dummy and cache_dir:
            load_kwargs["cache_dir"] = cache_dir

        if self.load_in_4bit:
            load_kwargs["device_map"] = {"": device}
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
            base_model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs).to(device)
            if gradient_checkpointing:
                base_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )

        self._sanitize_non_finite_weights(base_model)
        base_model.enable_input_require_grads()

        self.lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        self.model = get_peft_model(base_model, self.lora_config)

    @staticmethod
    def _sanitize_non_finite_weights(model: nn.Module, max_threshold: float = 100.0):
        with torch.no_grad():
            for name, p in model.named_parameters():
                if not p.is_floating_point():
                    continue
                bad = ~torch.isfinite(p) | (p.abs() > max_threshold)
                if bad.any():
                    print(f"Sanitizing {bad.sum().item()} corrupted values in {name}")
                    p[bad] = 0.0

    @staticmethod
    def _build_dummy_model(source_id: str, dummy_dir: str) -> str:
        """Creates and caches a tiny dummy model if it doesn't exist yet.
        source_id is for the huggingface model.tokenizer"""
        if not os.path.exists(dummy_dir):
            os.makedirs(dummy_dir, exist_ok=True)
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
            print(f"Saved dummy model to {dummy_dir}")

        return dummy_dir

    def forward(self, **kwargs):
        return self.model(**kwargs)

    def generate(self, **kwargs):
        return self.model.generate(**kwargs)

    def gradient_checkpointing_enable(self, **kwargs):
        self.model.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self):
        self.model.gradient_checkpointing_disable()

    @property
    def is_gradient_checkpointing(self):
        return getattr(self.model, "is_gradient_checkpointing", False)

    def enable_input_require_grads(self):
        self.model.enable_input_require_grads()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()


class GraphCollator:
    """Collates PyG Data objects with chat prompt tokens for GLMM.
    Formatted for Llama3.x-Instruct
    Creates a Batch object, a batch of chat prompt tokens and optionally 
    a batch of tokenized labels to be passed to the GNN and LLM.
    """

    def __init__(
        self,
        tokenizer,
        labels=True,
        prefix_str=(
            "The following is a molecular structure graph representation. "
            "Analyze its properties: "
        ),
        suffix_str="Predict the internal energy U0 value of this molecule: ",
        **kwargs,
    ):
        self.tokenizer = tokenizer
        self.labels = labels

        self.prefix_str = (
            f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prefix_str}"
        )
        self.prefix_ids = self.tokenizer.encode(self.prefix_str, add_special_tokens=False)

        self.suffix_str = (
            f"\n{suffix_str}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        self.suffix_ids = self.tokenizer.encode(self.suffix_str, add_special_tokens=False)

    def __call__(self, molecules):
        batch_obj = Batch.from_data_list(molecules)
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

        out = {
            "batch_obj": batch_obj,
            "prefix_ids": prefix_ids,
            "suffix_ids": suffix_ids,
            "labels": None,
        }

        if self.labels and hasattr(batch_obj, "y") and batch_obj.y is not None:
            targets = batch_obj.y.reshape(-1).tolist()
            label_strs = [f"{val:.4f}<|eot_id|>" for val in targets]
            label_ids = self.tokenizer(
                label_strs, padding=False, add_special_tokens=False
            )["input_ids"]
            out["labels"] = [torch.tensor(ids, dtype=torch.long) for ids in label_ids]

        if hasattr(batch_obj, "y"):
            del batch_obj.y

        return out


class GLMM(nn.Module):
    """Graph Large Multimodal Model.
    A model which encodes molecules with a Graph Neural Net and passes the encoding 
    with instructions to a Large Language Model"""

    def __init__(
        self,
        gnn,
        llm,
        out_dim=256,
        llm_dim=None,
        device="cuda:0",
    ):
        super().__init__()
        self.device = device
        self.llm = llm
        self.tokenizer = self.llm.tokenizer
        self.gnn = gnn

        actual_llm_dim = llm_dim or self.llm.get_input_embeddings().embedding_dim
        self.projection_layer = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, actual_llm_dim),
        ).to(device=self.device)
        nn.init.normal_(self.projection_layer[1].weight, std=0.02)
        nn.init.zeros_(self.projection_layer[1].bias)

    def gradient_checkpointing_enable(self, **kwargs):
        self.llm.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self):
        self.llm.gradient_checkpointing_disable()

    def build_input(self, batch_obj, prefix_ids, suffix_ids, labels=None):
        embed_layer = self.llm.get_input_embeddings()
        prefix_embed = embed_layer(prefix_ids.to(self.device))
        suffix_embed = embed_layer(suffix_ids.to(self.device))
        embed_dtype = prefix_embed.dtype

        if labels is not None:
            labels = [lbl.to(self.device) for lbl in labels]
            label_embed = [embed_layer(lbl) for lbl in labels]

        batch_obj = batch_obj.to(self.device)
        batch_size, ptr = batch_obj.num_graphs, batch_obj.ptr

        with torch.amp.autocast(device_type="cuda", enabled=False):
            batch_gnn_embed = self.gnn(batch_obj)

        proj_dtype = self.projection_layer[1].weight.dtype
        batch_embed, batch_mask, batch_labels = [], [], []

        for i in range(batch_size):
            gnn_embed = batch_gnn_embed[ptr[i] : ptr[i + 1]].to(proj_dtype)
            gnn_proj = self.projection_layer(gnn_embed).to(embed_dtype)

            embed_segs = [prefix_embed[i], gnn_proj, suffix_embed[i]]
            if labels is not None:
                embed_segs.append(label_embed[i])

            embed = torch.cat(embed_segs, dim=0)
            embed_len = embed.size(0)
            batch_embed.append(embed)
            batch_mask.append(torch.ones(embed_len, dtype=torch.long, device=self.device))

            if labels is not None:
                label_ids = labels[i]
                ignore = torch.full(
                    (embed_len - label_ids.size(0),),
                    -100,
                    dtype=torch.long,
                    device=self.device,
                )
                batch_labels.append(torch.cat((ignore, label_ids), dim=0))

        padding_side = "right" if labels is not None else "left"
        batch_embed = pad_sequence(
            batch_embed, batch_first=True, padding_side=padding_side, padding_value=0.0
        )
        batch_mask = pad_sequence(
            batch_mask, batch_first=True, padding_side=padding_side, padding_value=0
        )
        batch_labels = (
            pad_sequence(
                batch_labels, batch_first=True, padding_side=padding_side, padding_value=-100
            )
            if labels is not None
            else None
        )

        return batch_embed, batch_mask, batch_labels

    def forward(self, batch_obj=None, prefix_ids=None, suffix_ids=None, labels=None):
        batch_embed, batch_mask, batch_labels = self.build_input(
            batch_obj, prefix_ids, suffix_ids, labels=labels
        )

        outputs = self.llm(
            inputs_embeds=batch_embed,
            attention_mask=batch_mask,
            return_dict=True,
        )

        loss = None
        if batch_labels is not None:
            shift_logits = outputs.logits[:, :-1, :]
            shift_labels = batch_labels[:, 1:]
            valid = shift_labels != -100
            loss = F.cross_entropy(
                shift_logits[valid].float(),
                shift_labels[valid],
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss={loss} | logits_max={shift_logits[valid].abs().max()}"
                )

        return {"loss": loss, "logits": outputs.logits}

    @torch.inference_mode()
    def generate(self, batch_obj, prefix_ids, suffix_ids, **gen_kwargs):
        batch_embed, batch_mask, _ = self.build_input(
            batch_obj, prefix_ids, suffix_ids, labels=None
        )
        return self.llm.generate(
            inputs_embeds=batch_embed,
            attention_mask=batch_mask,
            use_cache=True,
            **gen_kwargs,
        )


class GlmmSaveCallback(TrainerCallback):
    def __init__(self, pipe):
        self.pipe = pipe
        self.best_eval_loss = float("inf")

    def _save_glmm_checkpoint(self, save_dir, metrics=None, step=None):
        os.makedirs(save_dir, exist_ok=True)
        
        # 1. Save LoRA adapter & tokenizer
        self.pipe.model.llm.model.save_pretrained(save_dir)
        self.pipe.model.tokenizer.save_pretrained(save_dir)

        # 2. Save GNN and multimodal projector weights
        torch.save(self.pipe.model.gnn.state_dict(), os.path.join(save_dir, "gnn.pt"))
        torch.save(
            self.pipe.model.projection_layer.state_dict(),
            os.path.join(save_dir, "projection_layer.pt"),
        )

        # 3. Record metadata so you know which step/loss produced this checkpoint
        meta = {"step": step, **(metrics or {})}
        with open(os.path.join(save_dir, "checkpoint_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        self._save_glmm_checkpoint(ckpt_dir, step=state.global_step)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or "eval_loss" not in metrics:
            return

        current_loss = metrics["eval_loss"]
        if current_loss < self.best_eval_loss:
            self.best_eval_loss = current_loss
            best_dir = os.path.join(args.output_dir, "best_model")
            self._save_glmm_checkpoint(best_dir, metrics=metrics, step=state.global_step)
            print(f"[Step {state.global_step}] New best eval_loss: {current_loss:.4f} -> Saved to {best_dir}")


class GlmmPipe:
    def __init__(
        self,
        Dataset,
        GNN,
        LLM,
        LMM,
        Collator,
        ds_param=None,
        gnn_param=None,
        llm_param=None,
        lmm_param=None,
        collator_param=None,
        max_samples=None,
        val_split=0.1,
        seed=42,
        device="cuda:0",
        output_dir="./data",
    ):
        self.device = device
        self.output_dir = output_dir

        ds_param = ds_param or {}
        gnn_param = gnn_param or {}
        llm_param = llm_param or {}
        lmm_param = lmm_param or {}
        collator_param = collator_param or {}

        full_dataset = Dataset(**ds_param)
        n_total = len(full_dataset)

        gen = torch.Generator().manual_seed(seed)
        indices = torch.randperm(n_total, generator=gen).tolist()

        if max_samples is not None:
            if isinstance(max_samples, float) and 0.0 < max_samples <= 1.0:
                n_subset = int(n_total * max_samples)
            else:
                n_subset = min(int(max_samples), n_total)
            indices = indices[:n_subset]

        if val_split and val_split > 0:
            n_val = int(len(indices) * val_split)
            n_train = len(indices) - n_val
            self.train_dataset = Subset(full_dataset, indices[:n_train])
            self.val_dataset = Subset(full_dataset, indices[n_train:])
        else:
            self.train_dataset = Subset(full_dataset, indices)
            self.val_dataset = None

        gnn = GNN(gnn_param).to(self.device)
        llm = LLM(**{"device": self.device, **llm_param})

        self.model = LMM(llm=llm, gnn=gnn, device=self.device, **lmm_param)
        self.collator = Collator(self.model.tokenizer, **{"labels": True, **collator_param})

    def train(
        self,
        num_train_epochs=1,
        learning_rate=1e-4,
        gradient_accumulation_steps=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=None,
        warmup_steps=None,
        warmup_ratio=0.05,
        eval_steps=None,
        save_steps=None,
        logging_steps=None,
        save_total_limit=3,
        dataloader_num_workers=2,
    ):
        self.model.llm.enable_input_require_grads()

        is_dummy = getattr(self.model.llm, "use_dummy", False)
        has_cuda = torch.cuda.is_available()
        use_bf16 = getattr(self.model.llm, "compute_dtype", torch.float32) == torch.bfloat16
        use_grad_ckpt = getattr(self.model.llm, "is_gradient_checkpointing", False)
        has_val = self.val_dataset is not None

        n_train = len(self.train_dataset)
        effective_batch = per_device_train_batch_size * gradient_accumulation_steps
        steps_per_epoch = max(1, (n_train + effective_batch - 1) // effective_batch)
        total_steps = max(1, steps_per_epoch * num_train_epochs)

        resolved_eval = eval_steps if eval_steps is not None else (1 if is_dummy else 0.2)
        resolved_save = save_steps if save_steps is not None else (1 if is_dummy else 0.2)
        resolved_logging = (
            logging_steps
            if logging_steps is not None
            else (1 if is_dummy else max(1, min(50, total_steps // 20)))
        )

        resolved_warmup = (
            warmup_steps
            if warmup_steps is not None
            else (0 if is_dummy else warmup_ratio)  # e.g., 0.05 = 5% of total steps
        )

        training_args = TrainingArguments(
            output_dir=self.output_dir,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size or per_device_train_batch_size,
            eval_accumulation_steps=4,
            gradient_accumulation_steps=gradient_accumulation_steps,
            optim="adamw_torch_fused" if has_cuda else "adamw_torch",
            gradient_checkpointing=use_grad_ckpt,
            gradient_checkpointing_kwargs={"use_reentrant": False} if use_grad_ckpt else None,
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
            logging_steps=resolved_logging,
            num_train_epochs=num_train_epochs,
            bf16=use_bf16,
            fp16=False,
            dataloader_num_workers=0 if is_dummy else dataloader_num_workers,
            dataloader_pin_memory=has_cuda,
            report_to="none",
            remove_unused_columns=False,
            label_names=["labels"],
            warmup_steps=resolved_warmup,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            data_collator=self.collator,
            callbacks=[GlmmSaveCallback(self)],
        )

        def _save_model(output_dir=None, _internal_call=False):
            out_dir = output_dir or trainer.args.output_dir
            os.makedirs(out_dir, exist_ok=True)
            torch.save(trainer.args, os.path.join(out_dir, "training_args.bin"))

        trainer.save_model = _save_model
        trainer.train()
        if has_cuda:
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def predict(self, molecules_dataset, batch_size=1, max_new_tokens=32):
        predictions = []
        prev_labels = self.collator.labels
        was_training = self.model.training
        had_grad_ckpt = getattr(self.model.llm, "is_gradient_checkpointing", False)

        self.collator.labels = False
        self.model.eval()
        if had_grad_ckpt and hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()

        eot_id = self.model.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        eos_ids = list({self.model.tokenizer.eos_token_id, eot_id} - {None})

        try:
            loader = DataLoader(
                molecules_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=self.collator,
            )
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

    def save_checkpoint(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)

        lora_dir = os.path.join(save_dir, "lora_adapters")
        self.model.llm.model.save_pretrained(lora_dir)
        self.model.tokenizer.save_pretrained(lora_dir)

        multimodal_path = os.path.join(save_dir, "gnn_and_proj.pt")
        torch.save(
            {
                "gnn": self.model.gnn.state_dict(),
                "projection_layer": self.model.projection_layer.state_dict(),
            },
            multimodal_path,
        )

    def load_checkpoint(self, save_dir):
        base_model = self.model.llm.model.unload()
        self.model.llm.model = PeftModel.from_pretrained(
            base_model,
            save_dir,
            is_trainable=False,
        )
    
        gnn_path = os.path.join(save_dir, "gnn.pt")
        if os.path.exists(gnn_path):
            self.model.gnn.load_state_dict(
                torch.load(gnn_path, map_location=self.device, weights_only=True)
            )
    
        proj_path = os.path.join(save_dir, "projection_layer.pt")
        if os.path.exists(proj_path):
            self.model.projection_layer.load_state_dict(
                torch.load(proj_path, map_location=self.device, weights_only=True)
            )
    
        self.model.eval()


class StabilityHarness:
    """Selectable diagnostic harness for auditing weights, activations, and gradients."""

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
        include: list[str] | None = None,   # e.g. ["*gnn*", "*lm_head*", "*norm*"]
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

        self._handles = []
        self.issues = []

    def _matches(self, name: str) -> bool:
        if self.include and not any(fnmatch.fnmatch(name, pat) for pat in self.include):
            return False
        if any(fnmatch.fnmatch(name, pat) for pat in self.exclude):
            return False
        return True

    def _record(self, msg: str):
        self.issues.append(msg)
        if self.fail_fast:
            raise RuntimeError(f"[StabilityHarness] {msg}")
        print(f"[StabilityHarness] {msg}")

    def audit_weights(self, sanitize: bool = False) -> list[dict]:
        """Scan parameters for NaN, Inf, or extreme magnitudes."""
        flagged = []
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if not self._matches(name) or p.numel() == 0 or not p.is_floating_point():
                    continue
                t = p.detach()
                n_nan = torch.isnan(t).sum().item()
                n_inf = torch.isinf(t).sum().item()
                finite_vals = t[torch.isfinite(t)]
                max_abs = finite_vals.abs().max().item() if finite_vals.numel() > 0 else float("inf")

                if n_nan > 0 or n_inf > 0 or max_abs > self.weight_max_threshold:
                    info = {
                        "name": name,
                        "dtype": str(t.dtype),
                        "nan": n_nan,
                        "inf": n_inf,
                        "max_abs": max_abs,
                    }
                    flagged.append(info)
                    if sanitize:
                        bad = ~torch.isfinite(p) | (p.abs() > self.weight_max_threshold)
                        p[bad] = 0.0
                    else:
                        self._record(
                            f"WEIGHT {name} | dtype={t.dtype} | nan={n_nan} | inf={n_inf} | max_abs={max_abs:.4g}"
                        )
        return flagged

    def _iter_tensors(self, obj):
        if torch.is_tensor(obj):
            yield obj
        elif isinstance(obj, (tuple, list)):
            for x in obj:
                yield from self._iter_tensors(x)
        elif isinstance(obj, dict):
            for x in obj.values():
                yield from self._iter_tensors(x)

    def _attach_forward_hooks(self):
        for name, mod in self.model.named_modules():
            if not name or not self._matches(name):
                continue
            # Hook leaf modules only so the first failing layer is pinpointed cleanly
            if len(list(mod.children())) > 0:
                continue

            def _fwd_hook(module, inp, out, n=name):
                for t in self._iter_tensors(out):
                    if not t.is_floating_point() or t.numel() == 0:
                        continue
                    if not torch.isfinite(t).all():
                        n_nan = torch.isnan(t).sum().item()
                        n_inf = torch.isinf(t).sum().item()
                        self._record(
                            f"FORWARD {n} ({type(module).__name__}) | dtype={t.dtype} | nan={n_nan} | inf={n_inf}"
                        )
                        return
                    max_abs = t.detach().abs().max().item()
                    if max_abs > self.act_max_threshold:
                        self._record(
                            f"FORWARD {n} ({type(module).__name__}) | dtype={t.dtype} | max_abs={max_abs:.4g}"
                        )
                        return

            self._handles.append(mod.register_forward_hook(_fwd_hook))

    def _attach_backward_hooks(self):
        for name, p in self.model.named_parameters():
            if not p.requires_grad or not self._matches(name):
                continue

            def _bwd_hook(grad, n=name):
                if not torch.isfinite(grad).all():
                    n_nan = torch.isnan(grad).sum().item()
                    n_inf = torch.isinf(grad).sum().item()
                    self._record(f"GRAD {n} | dtype={grad.dtype} | nan={n_nan} | inf={n_inf}")
                else:
                    max_abs = grad.detach().abs().max().item()
                    if max_abs > self.grad_max_threshold:
                        self._record(f"GRAD {n} | dtype={grad.dtype} | max_abs={max_abs:.4g}")
                return grad

            self._handles.append(p.register_hook(_bwd_hook))

    def attach(self):
        if not self.enabled:
            return self
        if self.check_weights:
            self.audit_weights(sanitize=False)
        if self.check_forward:
            self._attach_forward_hooks()
        if self.check_backward:
            self._attach_backward_hooks()
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self):
        return self.attach()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.detach()
        return False