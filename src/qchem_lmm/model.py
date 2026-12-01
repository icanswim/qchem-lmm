import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
from torch.utils.data import Dataset, Subset
from torch.nn.utils.rnn import pad_sequence

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers import Trainer, TrainingArguments, TrainerCallback

from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

from torch_geometric.data import Batch

from qchem.model import GModel, GraphNet
from qchem.dataset import PGDS

from cosmosis.model import CModel


        
class Llama(nn.Module):
    def __init__(self, model_id="akjindal53244/Llama-3.1-Storm-8B"):
        super().__init__()
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16, 
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )    
        
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            cache_dir='./model/huggingface'
        )

        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
        base_model.enable_input_require_grads()
        
        self.lora_config = LoraConfig(
            r=16,                                 
            lora_alpha=32,                          
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], 
            lora_dropout=0.05,                      
            bias="none",                             
            task_type=TaskType.CAUSAL_LM             
        )

        self.model = get_peft_model(base_model, self.lora_config)

    def forward(self, **kwargs):
        return self.model(**kwargs)

    def generate(self, **kwargs):
        return self.model.generate(**kwargs)

    def gradient_checkpointing_enable(self, **kwargs):
        self.model.gradient_checkpointing_enable()
        
    def get_input_embeddings(self):
        return self.model.get_input_embeddings()


class GraphCollator():

    """
    takes the molecule dataset and input strings and returns LMM model inputs
    output dictionary must match the model.forward() inputs
    """

    def __init__(
        self,
        tokenizer,
        labels=True,
        prefix_str=(
            "The following is a molecular structure graph representation. "
            "Analyze its properties: "),
        suffix_str=("Predict the internal energy U0 value of this molecule: ")):
        self.tokenizer = tokenizer
        self.labels = labels  # False = inference / generate

        self.prefix_str = (
            f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prefix_str}")
        self.prefix_ids = self.tokenizer.encode(self.prefix_str, add_special_tokens=False)

        self.suffix_str = (
            f"\n{suffix_str}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n")
        self.suffix_ids = self.tokenizer.encode(self.suffix_str, add_special_tokens=False)
        
    def __call__(self, molecules):
        """
        molecules = [Data, Data, ...]
        """
        batch_obj = Batch.from_data_list(molecules)
        batch_size = batch_obj.num_graphs

        prefix_ids = torch.tensor(self.prefix_ids, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        suffix_ids = torch.tensor(self.suffix_ids, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        # matches the input for model.forward() 
        out = {"batch_obj": batch_obj,
               "prefix_ids": prefix_ids,
               "suffix_ids": suffix_ids,
               "labels": None}
        
        if self.labels and hasattr(batch_obj, "y") and batch_obj.y is not None:
            target = batch_obj.y.squeeze(-1).tolist()
            # if batch size is 1, unsqueeze
            if isinstance(target, float):
                target = [target]
                
            label_str = [f"{val:.4f}<|eot_id|>" for val in target]
            label_ids = self.tokenizer(label_str,padding=False,add_special_tokens=False,)["input_ids"]
            # [[label_id,label_id,...],[label_id,label_id,...],...]
            out["labels"] = [torch.tensor(label, dtype=torch.long) for label in label_ids]
            
        if hasattr(batch_obj, "y"):
            del batch_obj.y

        return out        

        
class GLMM(nn.Module): 

    """
    Graph Large Multimodal Model
    
    training_input = [prefix_embed + graph_embed + suffix_embed + label_embed + padding]
    labels = [-100 + -100 + -100 + label_ids + -100]
    mask = [1 + 1 + 1 + 1 + 0]
    
    inference_input = [padding + prefix_embed + graph_embed + suffix_embed]
    labels = None
    mask = [0 + 1 + 1 + 1]
    """
    def __init__(self,
                 gnn,
                 llm, 
                 in_dim=256,            
                 hidden_dim=512, 
                 out_dim=256, 
                 llm_dim=4096, 
                 output_dir='./data', 
                 device='cuda:0'):

        super().__init__()
        self.output_dir = output_dir
        self.device = device
        
        self.llm = llm
        self.tokenizer = self.llm.tokenizer
        
        self.gnn = gnn

        self.projection_layer = nn.Linear(out_dim, llm_dim).to(device=self.device, dtype=torch.bfloat16)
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
        batch_size, ptr = graph_obj.num_graphs, graph_obj.ptr

        batch_gnn_embed = self.gnn(batch_obj)
        batch_embed, batch_mask, batch_labels = [], [], []
        
        for i in range(batch_size):
            gnn_embed = batch_gnn_embed[ptr[i]:ptr[i + 1]].to(torch.bfloat16) # [n_atoms, d_embedding]
            gnn_proj = self.projection_layer(gnn_embed) # [n_atoms, d_projection]
            
            embed_segs = [prefix_embed, gnn_proj, suffix_embed]
            if labels is not None: 
                embed_segs.append(label_embed[i])
                
            embed = torch.cat(embed_segs, dim=0)
            embed_len = embed.size(0)
            mask = torch.ones(embed_len, dtype=torch.long, device=self.device)
            
            batch_embed.append(torch.cat(embed, dim=0))
            batch_mask.append(torch.cat(mask, dim=0))
            
            if labels is not None:
                label_ids = labels[i]
                label_len = label_ids.size(0)
                ignore = torch.full(
                    (embed_len - label_len, ), -100, dtype=torch.long, device=self.device)
                batch_labels.append(torch.cat((ignore, label_ids), dim=0))
        
        if labels is not None:
            padding_side = 'right'
            batch_labels = pad_sequence(batch_labels, batch_first=True, 
                                            padding_side=padding_side , padding_value=-100)
        else:
            padding_side = 'left'
        batch_embed = pad_sequence(batch_embed, batch_first=True, 
                                       padding_side=padding_side, padding_value=0.0)
        batch_mask = pad_sequence(batch_mask, batch_first=True, 
                                      padding_side=padding_side, padding_value=0)

        return batch_embed, batch_mask, batch_labels
        
    def forward(self, batch_obj=None, prefix_ids=None, suffix_ids=None, labels=None):
        
        batch_embed, batch_mask, batch_labels = self.build_input(
                                batch_object, prefix_ids, suffix_ids, labels=labels)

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
            **gen_kwargs,
        )

class GlmmSaveCallback(TrainerCallback):
    """Automatically saves LoRA adapters, GNN, and projection weights at every Trainer checkpoint."""
    def __init__(self, pipe):
        self.pipe = pipe

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        self.pipe.save_checkpoint(ckpt_dir)


class GlmmPipe:
    """
    Dataset.__getitem__() --> GraphCollator.__call__() --> GLMM.forward() --> 
    GNN.forward() --> LLM.forward() --> Trainer.train()
    """

    def __init__(
            self,
            Dataset,
            GNN,
            LLM,
            Collator,
            ds_param={},
            gnn_param={},
            llm_param={},
            lmm_param={},
            collator_param={},
            val_split=0.1,
            seed=42,
            device="cuda:0",
            output_dir="./data",
    ):
        
            self.device = device
            self.output_dir = output_dir
    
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
    
            gnn = GNN(**gnn_param).to(self.device)
            llm = LLM(**llm_param)
    
            self.model = GLMM(llm=llm, gnn=gnn, device=self.device, **lmm_param)
            self.collator = Collator(self.model.tokenizer, labels=True, **collator_param)
        
    def train(self):
        if hasattr(self.model.llm, "enable_input_require_grads"):
            self.model.llm.enable_input_require_grads()

        training_args = TrainingArguments(
            output_dir=self.output_dir,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=4,
            gradient_accumulation_steps=4,
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            learning_rate=5e-5,
            warmup_steps=20,
            max_grad_norm=1.0,
            lr_scheduler_type="cosine",
            eval_strategy="steps" if has_val else "no",
            eval_steps=100,
            save_strategy="steps",
            save_steps=100,
            load_best_model_at_end=False,
            prediction_loss_only=True,
            save_safetensors=False,
            logging_steps=10,
            num_train_epochs=1,
            bf16=True,
            fp16=False,
            report_to="none",
            remove_unused_columns=False,
            label_names=["labels"],
        )

        trainer = Trainer(
            model=self.model, 
            args=training_args,
            train_dataset=self.dataset,
            data_collator=self.collator,
            callbacks=[GlmmSaveCallback(self)],
        )

        trainer.train()

    @torch.inference_mode()
    def predict(self, molecules_dataset, batch_size=4, max_new_tokens=32):
        predictions = []
        prev_labels = self.collator.labels
        self.collator.labels = False
        self.model.eval()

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
                    eos_token_id=self.model.tokenizer.eos_token_id,
                    pad_token_id=self.model.tokenizer.eos_token_id,
                )
                texts = self.model.tokenizer.batch_decode(
                    gen_ids, skip_special_tokens=True
                )
                predictions.extend(texts)
        finally:
            self.collator.labels = prev_labels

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

        base_model = self.model.llm.model.get_base_model()
        self.model.llm.model = PeftModel.from_pretrained(
            base_model,
            lora_dir,
            is_trainable=False,
        )

        state = torch.load(multimodal_path, map_location=self.device, weights_only=True)
        self.model.gnn.load_state_dict(state["gnn"])
        self.model.projection_layer.load_state_dict(state["projection_layer"])
        self.model.to(self.device)
        self.model.eval()

