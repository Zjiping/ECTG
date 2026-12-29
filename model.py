import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, AutoModel
from peft import LoraConfig, TaskType, get_peft_model
from layer import TimeHead, TimePositionalEncoding, EventConditionedTextGate
from utils import compute_type_loss, compute_time_rmse, compute_type_acc
from logger import ProjectLogger

logger = ProjectLogger(__name__).get_logger()


class EventPredictionModel(nn.Module):
    def __init__(self, model_config, data_config, type_embeddings_path: str):
        super().__init__()
        model_path = model_config.model_path + model_config.model_name
        type_embed = torch.load(type_embeddings_path, weights_only=True)
        self.type_embeddings = {k: v.to(torch.bfloat16) for k, v in type_embed.items()}
        self.embed_dim = self._resolve_active_embedding_dim(data_config.keys())

        llm = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            ) if model_config.use_quantization else None,
            torch_dtype=torch.bfloat16,
            device_map={"": model_config.gpu}
        )

        if model_config.peft_type == 'lora':
            peft_config = LoraConfig(
                r=model_config.lora_rank,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj", "k_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )
            self.llm = get_peft_model(llm, peft_config)
            logger.info("Use lora to finetune LLM.")
        elif model_config.peft_type == 'freeze':
            self.llm = llm
            logger.info("Freeze LLM.")
        else:
            raise ValueError(f"Unsupported peft_type='{model_config.peft_type}'")

        self.hidden_size = self.llm.config.hidden_size
        self.device = next(self.llm.parameters()).device

        self.gate_mode = getattr(model_config, "gate_mode", "full")
        text_encoder_path = getattr(model_config, "text_encoder_path", "./bert")
        self.text_encoder = AutoModel.from_pretrained(text_encoder_path).to(torch.bfloat16).to(self.device)
        self.text_tokenizer = AutoTokenizer.from_pretrained(text_encoder_path)
        text_hidden_size = getattr(self.text_encoder.config, "hidden_size", 768)
        self.text_proj = nn.Linear(text_hidden_size, self.embed_dim).to(torch.bfloat16).to(self.device)
        for param in self.text_encoder.parameters():
            param.requires_grad = False

        self.dynamic_gate_reg_ratio = float(model_config.dynamic_gate_reg_ratio)
        self.innov_loss_weight = float(getattr(model_config, "innov_loss_weight", 1.0))
        self.text_aux_loss_weight = float(model_config.text_aux_loss_weight)

        self.text_gate = EventConditionedTextGate(
            embed_dim=self.embed_dim,
            gate_mode=self.gate_mode,
            init_bias=float(model_config.dynamic_gate_init_bias),
            init_residual_scale=float(model_config.type_modal_residual_scale),
            use_ct_history=getattr(model_config, "use_ct_history", None),
            use_innovation=getattr(model_config, "use_innovation", None),
        ).to(self.device)
        logger.info(
            "Initialized EventConditionedTextGate(mode=%s, ct_history=%s, innovation=%s)",
            self.text_gate.gate_mode,
            self.text_gate.use_ct_history,
            self.text_gate.use_innovation,
        )

        llm_event_dim = self.embed_dim * 2
        self.time_modal_enc = TimePositionalEncoding(self.embed_dim).to(self.device)
        self.emb_up = nn.Linear(llm_event_dim, self.hidden_size).to(self.device)

        self.type_loss_weight = float(model_config.type_loss_weight)
        self.time_loss_weight = float(model_config.time_loss_weight)

        dataset_num_event_types = {}
        for name, spec in data_config.items():
            if hasattr(spec, "num_event_types"):
                dataset_num_event_types[name] = spec.num_event_types
            else:
                dataset_num_event_types[name] = self.type_embeddings[name].shape[0]

        self.type_head = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(self.hidden_size, 128), nn.ReLU(), nn.Linear(128, num_event_types)).to(self.device)
            for name, num_event_types in dataset_num_event_types.items()
        })
        self.text_aux_head = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(self.embed_dim, 128), nn.ReLU(), nn.Linear(128, num_event_types)).to(self.device)
            for name, num_event_types in dataset_num_event_types.items()
        })
        self.time_head = nn.ModuleDict({
            name: TimeHead(self.hidden_size).to(self.device)
            for name in data_config.keys()
        })

    def _resolve_active_embedding_dim(self, dataset_names):
        active_dims = {}
        for name in dataset_names:
            if name not in self.type_embeddings:
                available = ", ".join(sorted(k for k in self.type_embeddings.keys() if k != "prompt"))
                raise KeyError(f"Missing type embeddings for active dataset '{name}'. Available datasets: {available}")
            active_dims[name] = self.type_embeddings[name].shape[1]
        if not active_dims:
            raise ValueError("At least one active dataset is required to resolve type embedding dimension.")
        if len(set(active_dims.values())) != 1:
            raise ValueError(f"Active datasets must use the same type embedding dimension, got {active_dims}.")
        return next(iter(active_dims.values()))

    def _build_llm_kwargs(self, event_emb, attention_mask):
        return {
            "inputs_embeds": event_emb,
            "output_hidden_states": True,
            "attention_mask": attention_mask,
        }

    def encode_texts(self, texts_list):
        """
        Encode event text into a tensor of shape [batch, sequence, embedding].

        Empty strings are represented by zero vectors.
        """
        B, S = len(texts_list), len(texts_list[0])
        text_emb = torch.zeros(B, S, self.embed_dim, dtype=torch.bfloat16, device=self.device)

        if self.text_gate.no_text:
            return text_emb

        for i in range(B):
            valid_text_idx = [j for j, t in enumerate(texts_list[i]) if t.strip() != ""]
            valid_texts = [texts_list[i][j] for j in valid_text_idx]

            if not valid_texts:
                continue

            inputs = self.text_tokenizer(
                valid_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)
            with torch.no_grad():
                outputs = self.text_encoder(**inputs)
            last_hidden = outputs.last_hidden_state
            attention_mask = inputs.attention_mask
            mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
            pooled_emb = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            proj_emb = self.text_proj(pooled_emb.to(self.text_proj.weight.dtype))

            for idx, j in enumerate(valid_text_idx):
                text_emb[i, j] = proj_emb[idx].to(text_emb.dtype)

        return text_emb

    def _encode_sequence(self, batch, force_disable_text: bool = False):
        time_delta_seqs = batch['time_delta_seqs']
        event_embeddings = batch['event_embeddings']
        batch_non_pad_mask = batch['batch_non_pad_mask']
        attention_mask = batch['attention_mask']

        time_embeddings = self.time_modal_enc(time_delta_seqs)
        if force_disable_text or self.text_gate.no_text:
            bsz, seq_len = time_delta_seqs.shape
            text_emb = torch.zeros(bsz, seq_len, self.embed_dim, dtype=torch.bfloat16, device=self.device)
        else:
            text_emb = self.encode_texts(batch['texts'])

        fused_embeddings, gate_info = self.text_gate(
            event_embeddings=event_embeddings,
            time_embeddings=time_embeddings,
            text_emb=text_emb,
            time_delta_seqs=time_delta_seqs,
            non_pad_mask=batch_non_pad_mask,
            force_disable_text=force_disable_text,
        )
        event_emb = self.emb_up(fused_embeddings.to(self.emb_up.weight.dtype))
        llm_kwargs = self._build_llm_kwargs(event_emb, attention_mask)
        outputs = self.llm(**llm_kwargs)
        last_hidden = outputs.hidden_states[-1]  # [B, S, hidden_size]
        return last_hidden, text_emb, gate_info

    def forward(self, batch):
        """Compute type, time, valid-masked text-auxiliary, innovation, and gate losses."""
        time_delta_seqs = batch['time_delta_seqs']
        type_seqs = batch['type_seqs']
        batch_non_pad_mask = batch['batch_non_pad_mask']
        dataset_ids = batch['dataset_id']
        bsz = time_delta_seqs.shape[0]

        last_hidden, text_emb, gate_info = self._encode_sequence(batch, force_disable_text=False)
        valid_text_mask = gate_info["valid_mask"]

        total_loss = 0.0
        for i, did in enumerate(dataset_ids):
            step_mask = batch_non_pad_mask[i:i+1, :-1]
            pred_next_hidden = last_hidden[i:i+1, :-1, :]

            type_head = self.type_head[did]
            type_logits = type_head(pred_next_hidden.to(type_head[0].weight.dtype))
            type_loss = compute_type_loss(type_logits, type_seqs[i:i+1, 1:], step_mask)

            time_head = self.time_head[did]
            pred_dt = time_head(pred_next_hidden.to(time_head.linear.weight.dtype))
            time_loss = F.mse_loss(
                pred_dt * step_mask.float(),
                time_delta_seqs[i:i+1, 1:] * step_mask.float(),
                reduction='sum'
            )

            prediction_loss = self.type_loss_weight * type_loss + self.time_loss_weight * time_loss

            if not self.text_gate.no_text and self.text_aux_loss_weight > 0.0:
                valid_aux_mask = step_mask & valid_text_mask[i:i+1, :-1]
                if valid_aux_mask.any():
                    aux_head = self.text_aux_head[did]
                    aux_type_logits = aux_head(text_emb[i:i+1, :-1, :].to(aux_head[0].weight.dtype))
                    text_aux_loss = compute_type_loss(aux_type_logits, type_seqs[i:i+1, 1:], valid_aux_mask)
                    prediction_loss = prediction_loss + self.text_aux_loss_weight * text_aux_loss

            total_loss = total_loss + prediction_loss

        total_loss = total_loss / bsz
        active_gate_mask = batch_non_pad_mask[:, :-1] & valid_text_mask[:, :-1]
        if active_gate_mask.any() and not self.text_gate.no_text and not self.text_gate.fixed_fusion:
            active_gate_vals = gate_info["gate"].squeeze(-1)[:, :-1]
            gate_reg_loss = (active_gate_vals * active_gate_mask.float()).sum() / float(max(bsz, 1))
        else:
            gate_reg_loss = gate_info["gate_reg_loss"]
        total_loss = (
            total_loss
            + self.dynamic_gate_reg_ratio * gate_reg_loss
            + self.innov_loss_weight * gate_info["innov_loss"]
        )
        return total_loss

    @torch.no_grad()
    def predict(self, batch, force_disable_text: bool = False):
        time_delta_seqs = batch['time_delta_seqs']
        type_seqs = batch['type_seqs']
        batch_non_pad_mask = batch['batch_non_pad_mask']
        dataset_ids = batch['dataset_id']

        last_hidden, _, _ = self._encode_sequence(batch, force_disable_text=force_disable_text)

        total_l2 = 0.0
        total_correct = 0
        total_events = 0
        for i, did in enumerate(dataset_ids):
            step_mask = batch_non_pad_mask[i:i+1, :-1]
            pred_next_hidden = last_hidden[i:i+1, :-1, :]

            type_head = self.type_head[did]
            type_logits = type_head(pred_next_hidden.to(type_head[0].weight.dtype))
            c, t = compute_type_acc(type_logits, type_seqs[i:i+1, 1:], step_mask)
            total_correct += c
            total_events += t

            time_head = self.time_head[did]
            pred_dt = time_head(pred_next_hidden.to(time_head.linear.weight.dtype))

            l2, _ = compute_time_rmse(pred_dt, time_delta_seqs[i:i+1, 1:], step_mask)
            total_l2 += l2

        return total_l2, total_correct, total_events

    @torch.no_grad()
    def predict_detailed(self, batch, force_disable_text: bool = False):
        """
        Return per-sequence predictions, targets, gate values, and innovation norms
        for post-hoc analysis (calibration, same-text dispersion, and corruption tests).
        """
        time_delta_seqs = batch['time_delta_seqs']
        type_seqs = batch['type_seqs']
        batch_non_pad_mask = batch['batch_non_pad_mask']
        dataset_ids = batch['dataset_id']
        texts_batch = batch['texts']

        last_hidden, _, gate_info = self._encode_sequence(batch, force_disable_text=force_disable_text)
        gate_vals = gate_info["gate"].squeeze(-1)  # [B, S]
        innov_norm = gate_info["innov_norm"]        # [B, S]
        valid_mask = gate_info["valid_mask"]        # [B, S]

        results = []
        for i, did in enumerate(dataset_ids):
            step_mask = batch_non_pad_mask[i, :-1]  # [S-1]
            valid_indices = torch.nonzero(step_mask, as_tuple=False).squeeze(-1)
            if valid_indices.numel() == 0:
                continue

            pred_next_hidden = last_hidden[i:i+1, :-1, :]
            type_head = self.type_head[did]
            type_logits = type_head(pred_next_hidden.to(type_head[0].weight.dtype)).squeeze(0).float()

            time_head = self.time_head[did]
            pred_dt = time_head(pred_next_hidden.to(time_head.linear.weight.dtype)).squeeze(0).float()

            prev_types = []
            seq_types_cpu = type_seqs[i].cpu().tolist()
            seq_mask_cpu = batch_non_pad_mask[i].cpu().tolist()
            idx_list = valid_indices.cpu().tolist()
            for pos in idx_list:
                if pos > 0 and seq_mask_cpu[pos - 1]:
                    prev_types.append(seq_types_cpu[pos - 1])
                else:
                    prev_types.append(-1)

            results.append({
                "dataset_id": did,
                "pred_logits": type_logits[valid_indices].cpu(),
                "pred_dt": pred_dt[valid_indices].cpu(),
                "target_type": type_seqs[i, 1:][valid_indices].cpu(),
                "target_dt": time_delta_seqs[i, 1:][valid_indices].float().cpu(),
                "curr_type": type_seqs[i, :-1][valid_indices].cpu(),
                "prev_type": torch.tensor(prev_types, dtype=torch.long),
                "curr_dt": time_delta_seqs[i, :-1][valid_indices].float().cpu(),
                "gate": gate_vals[i, :-1][valid_indices].float().cpu(),
                "innov_norm": innov_norm[i, :-1][valid_indices].float().cpu(),
                "valid_text": valid_mask[i, :-1][valid_indices].bool().cpu(),
                "texts": [texts_batch[i][pos] for pos in idx_list],
            })
        return results
