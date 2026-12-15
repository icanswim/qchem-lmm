import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset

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
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from torch_geometric.data import Batch


class Llama(nn.Module):
    def __init__(
        self,
        model_id="meta-llama/Llama-3.2-1B-Instruct",
        use_dummy=False,
        dummy_dir=".data/dummy",
        device="cuda:0",
    ):
        super().__init__()
        self.use_dummy = use_dummy
        self.model_id = self._build_dummy_model(model_id, dummy_dir) if use_dummy else model_id

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs = {
            "dtype": torch.bfloat16,
            "device_map": {"": device},
            "attn_implementation": "sdpa",
        }

        if not self.use_dummy:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=False,
            )
            load_kwargs["cache_dir"] = "./model/huggingface"
            base_model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
            base_model = prepare_model_for_kbit_training(
                base_model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)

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
    def _build_dummy_model(source_id: str, dummy_dir: str) -> str:
        """Creates and caches a tiny dummy Storm-8B model if it doesn't exist yet."""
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
            print(f"Saved dummy Storm-8B model to {dummy_dir}")

        return dummy_dir

    def forward(self, **kwargs):
        return self.model(**kwargs)

    def generate(self, **kwargs):
        return self.model.generate(**kwargs)

    def gradient_checkpointing_enable(self, **kwargs):
        self.model.gradient_checkpointing_enable(**kwargs)

    def enable_input_require_grads(self):
        self.model.enable_input_require_grads()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()


class GraphCollator:
    """Collates PyG Data objects with chat prompt tokens for GLMM."""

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

        prefix_ids = torch.tensor(self.prefix_ids, dtype=torch.long).unsqueeze(0).expand(batch_size, -1).clone()
        suffix_ids = torch.tensor(self.suffix_ids, dtype=torch.long).unsqueeze(0).expand(batch_size, -1).clone()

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
    """Graph Large Multimodal Model."""

    def __init__(
        self,
        gnn,
        llm,
        in_dim=256,
        hidden_dim=512,
        out_dim=256,
        llm_dim=None,
        output_dir="./data",
        device="cuda:0",
    ):
        super().__init__()
        self.output_dir = output_dir
        self.device = device
        self.llm = llm
        self.tokenizer = self.llm.tokenizer
        self.gnn = gnn

        actual_llm_dim = llm_dim or self.llm.get_input_embeddings().embedding_dim
        self.projection_layer = nn.Linear(out_dim, actual_llm_dim).to(
            device=self.device, dtype=torch.bfloat16
        )
        self.proj_dim = out_dim

    def gradient_checkpointing_enable(self, **kwargs):
        self.llm.gradient_checkpointing_enable(**kwargs)

    def build_input(self, batch_obj, prefix_ids, suffix_ids, labels=None):
        embed_layer = self.llm.get_input_embeddings()
        prefix_embed = embed_layer(prefix_ids.to(self.device)).to(torch.bfloat16)
        suffix_embed = embed_layer(suffix_ids.to(self.device)).to(torch.bfloat16)

        if labels is not None:
            labels = [lbl.to(self.device) for lbl in labels]
            label_embed = [embed_layer(lbl).to(torch.bfloat16) for lbl in labels]

        batch_obj = batch_obj.to(self.device)
        batch_size, ptr = batch_obj.num_graphs, batch_obj.ptr
        batch_gnn_embed = self.gnn(batch_obj)

        batch_embed, batch_mask, batch_labels = [], [], []

        for i in range(batch_size):
            gnn_embed = batch_gnn_embed[ptr[i] : ptr[i + 1]].to(torch.bfloat16)
            gnn_proj = self.projection_layer(gnn_embed)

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
                    (embed_len - label_ids.size(0),), -100, dtype=torch.long, device=self.device
                )
                batch_labels.append(torch.cat((ignore, label_ids), dim=0))

        if labels is not None:
            padding_side = "right"
            batch_labels = pad_sequence(
                batch_labels, batch_first=True, padding_side=padding_side, padding_value=-100
            )
        else:
            padding_side = "left"
            batch_labels = None

        batch_embed = pad_sequence(
            batch_embed, batch_first=True, padding_side=padding_side, padding_value=0.0
        )
        batch_mask = pad_sequence(
            batch_mask, batch_first=True, padding_side=padding_side, padding_value=0
        )

        return batch_embed, batch_mask, batch_labels

    def forward(self, batch_obj=None, prefix_ids=None, suffix_ids=None, labels=None):
        batch_embed, batch_mask, batch_labels = self.build_input(
            batch_obj, prefix_ids, suffix_ids, labels=labels
        )
        outputs = self.llm(
            inputs_embeds=batch_embed,
            attention_mask=batch_mask,
            labels=batch_labels,
            return_dict=True,
        )
        return {"loss": outputs.loss, "logits": outputs.logits}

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
    """Saves LoRA adapters, GNN, and projection weights at every Trainer checkpoint."""

    def __init__(self, pipe):
        self.pipe = pipe

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        self.pipe.save_checkpoint(ckpt_dir)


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

        if val_split and val_split > 0:
            n_val = int(n_total * val_split)
            n_train = n_total - n_val
            gen = torch.Generator().manual_seed(seed)
            indices = torch.randperm(n_total, generator=gen).tolist()

            self.train_dataset = Subset(full_dataset, indices[:n_train])
            self.val_dataset = Subset(full_dataset, indices[n_train:])
        else:
            self.train_dataset = full_dataset
            self.val_dataset = None

        gnn = GNN(gnn_param).to(self.device)
        llm = LLM(**{"device": self.device, **llm_param})

        self.model = LMM(llm=llm, gnn=gnn, device=self.device, **lmm_param)
        self.collator = Collator(self.model.tokenizer, **{"labels": True, **collator_param})

    def train(self):
        self.model.llm.enable_input_require_grads()

        is_dummy = getattr(self.model.llm, "use_dummy", False)
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        has_val = self.val_dataset is not None

        training_args = TrainingArguments(
            output_dir=self.output_dir,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            optim="adamw_torch" if is_dummy else "paged_adamw_8bit",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            learning_rate=5e-5,
            warmup_steps=1 if is_dummy else 20,
            max_grad_norm=1.0,
            lr_scheduler_type="cosine",
            eval_strategy="steps" if has_val else "no",
            eval_steps=1 if is_dummy else 100,
            save_strategy="steps",
            save_steps=1 if is_dummy else 100,
            load_best_model_at_end=False,
            prediction_loss_only=True,
            logging_steps=1 if is_dummy else 10,
            num_train_epochs=1,
            bf16=use_bf16,
            fp16=False,
            report_to="none",
            remove_unused_columns=False,
            label_names=["labels"],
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
            sd = {
                k: v.detach().cpu()
                for k, v in trainer.model.state_dict().items()
                if isinstance(v, torch.Tensor)
            }
            torch.save(sd, os.path.join(out_dir, "pytorch_model.bin"))
            torch.save(trainer.args, os.path.join(out_dir, "training_args.bin"))

        trainer.save_model = _save_model
        trainer.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def predict(self, molecules_dataset, batch_size=1, max_new_tokens=32):
        predictions = []
        prev_labels = self.collator.labels
        was_training = self.model.training
        self.collator.labels = False
        self.model.eval()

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
                        gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                )
        finally:
            self.collator.labels = prev_labels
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
        lora_dir = os.path.join(save_dir, "lora_adapters")
        multimodal_path = os.path.join(save_dir, "gnn_and_proj.pt")

        base_model = self.model.llm.model.unload()
        self.model.llm.model = PeftModel.from_pretrained(
            base_model,
            lora_dir,
            is_trainable=False,
        )

        state = torch.load(multimodal_path, map_location=self.device, weights_only=True)
        self.model.gnn.load_state_dict(state["gnn"])
        self.model.projection_layer.load_state_dict(state["projection_layer"])
        self.model.gnn.to(self.device)
        self.model.projection_layer.to(self.device)
        self.model.eval()