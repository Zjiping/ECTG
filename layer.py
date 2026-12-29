import math
from typing import Dict
import torch
from torch import nn
import torch.nn.functional as F


class Time2Vec(nn.Module):
    """
    Time2Vec encoding with learnable frequencies.

    tau = [sin(omega_1 dt), cos(omega_1 dt), ..., sin(omega_k dt), cos(omega_k dt)]
    """
    def __init__(self, hidden_dim: int, k: int = 32):
        super().__init__()
        self.k = k // 2

        self.freq = nn.Parameter(torch.randn(self.k) * 0.01)

    def forward(self, delta_times: torch.Tensor):
        """
        Args:
            delta_times: Time differences with shape [batch_size, sequence_length].
        Returns:
            time_embeddings: Encodings with shape [batch_size, sequence_length, 2 * k].
        """
        dt = delta_times.unsqueeze(-1).to(delta_times.device)  # [B, S, 1]
        freq = self.freq.to(delta_times.device)

        angles = dt * freq.unsqueeze(0).unsqueeze(0)  # [B, S, k]
        sin_comp = torch.sin(angles)
        cos_comp = torch.cos(angles)

        time_vec = torch.cat([sin_comp, cos_comp], dim=-1)  # [B, S, 2k]

        return time_vec


class TimePositionalEncoding(nn.Module):
    """Temporal encoding in THP, ICML 2020."""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        i = torch.arange(0, d_model, 1)
        div_term = (2 * torch.div(i, 2, rounding_mode='trunc').float() * -(math.log(10000.0) / d_model)).exp()
        self.register_buffer('div_term', div_term)

    def forward(self, x):
        """Compute time positional encoding defined in Equation (2) in THP model.

        Args:
            x (tensor): time_seqs, [batch_size, seq_len]

        Returns:
            temporal encoding vector, [batch_size, seq_len, model_dim]
        """
        result = x.unsqueeze(-1) * self.div_term
        result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
        return result


class TypeHead(nn.Module):
    """
    Parameter-free event-type prediction head.

    logits = h @ E_type.T
    """
    def __init__(self, type_embeddings: Dict[str, torch.Tensor], temperature: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(temperature))
        for name, emb in type_embeddings.items():
            self.register_buffer(f"type_emb_{name}", emb)
        self.type_names = list(type_embeddings.keys())

    def forward(self, hidden_states: torch.Tensor, dataset_id: str):
        """
        Args:
            hidden_states: [batch, seq_len, hidden_dim]
            dataset_id: Dataset name.
        Returns:
            logits: [batch, seq_len, num_types]
        """
        type_emb = getattr(self, f"type_emb_{dataset_id}")

        logits = torch.matmul(hidden_states, type_emb.T) / self.temperature
        return logits


class TimeHead(nn.Module):
    """
    Event-time prediction head with one linear layer.

    pred_dt = linear_time(h)
    """
    def __init__(self, hid_dim: int):
        super().__init__()
        self.linear = nn.Linear(hid_dim, 1, bias=True)
        nn.init.xavier_normal_(self.linear.weight)

    def forward(self, hidden_states: torch.Tensor):
        """
        Args:
            hidden_states: [batch, seq_len, hidden_dim]
        Returns:
            pred_dt: [batch, seq_len]
        """
        return self.linear(hidden_states).squeeze(-1)  # [B, S]


class TimeHeadMLP(nn.Module):
    """MLP event-time prediction head."""
    def __init__(self, hid_dim: int):
        super().__init__()
        self.linear1 = nn.Linear(hid_dim, 128, bias=True)
        self.linear2 = nn.Linear(128, 1, bias=True)
        self.relu = nn.ReLU()
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.xavier_normal_(self.linear2.weight)

    def forward(self, hidden_states: torch.Tensor):
        """
        Args:
            hidden_states: [batch, seq_len, hidden_dim]
        Returns:
            pred_dt: [batch, seq_len]
        """
        return self.linear2(self.relu(self.linear1(hidden_states))).squeeze(-1)  # [B, S]


class ContinuousTimeHistoryEncoder(nn.Module):
    """
    Causal multi-scale Hawkes exponential-decay encoder over structured event states.

    For each valid event position i:
        m_i = exp(-gamma * log(1 + max(dt_i, 0))) * m_{i-1} + W_h q_{i-1},  m_1 = 0
        h_i^{struct} = LayerNorm(q_i + m_i)
    Right-aligned padding positions are masked out so the first valid event in every
    sequence always initializes m = 0 with zero leakage.
    """

    def __init__(self, state_dim: int):
        super().__init__()
        self.state_dim = state_dim
        # Initialize multi-scale decay rates across slow and fast temporal horizons.
        init_logits = torch.linspace(-1.0, 1.5, steps=state_dim)
        self.decay_logit = nn.Parameter(init_logits)
        self.history_proj = nn.Linear(state_dim, state_dim)
        nn.init.normal_(self.history_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.history_proj.bias)
        self.out_norm = nn.LayerNorm(state_dim)

    def forward(
        self,
        structured_state: torch.Tensor,
        time_delta_seqs: torch.Tensor,
        non_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = structured_state.dtype
        proj_dtype = self.history_proj.weight.dtype
        q = structured_state.to(proj_dtype)
        mask = non_pad_mask.to(proj_dtype).unsqueeze(-1)  # [B, S, 1]
        q_masked = q * mask
        proj_q = self.history_proj(q_masked) * mask  # [B, S, D]

        dt_scaled = torch.log1p(time_delta_seqs.clamp_min(0.0).float())  # [B, S]
        gamma = F.softplus(self.decay_logit.float()).view(1, 1, -1)  # [1, 1, D]
        decay = torch.exp(-gamma * dt_scaled.unsqueeze(-1))  # [B, S, D]

        batch_size, seq_len, state_dim = q.shape
        m_prev = torch.zeros(batch_size, state_dim, device=q.device, dtype=torch.float32)
        proj_q_f32 = proj_q.float()
        mask_f32 = non_pad_mask.float().unsqueeze(-1)

        mem_steps = []
        for t in range(seq_len):
            if t == 0:
                m_t = m_prev
            else:
                prev_valid = mask_f32[:, t - 1]
                curr_valid = mask_f32[:, t]
                m_t = (decay[:, t] * m_prev + proj_q_f32[:, t - 1]) * prev_valid * curr_valid
            mem_steps.append(m_t)
            m_prev = m_t

        mem = torch.stack(mem_steps, dim=1).to(proj_dtype)
        h_struct = self.out_norm(q_masked + mem) * mask
        return h_struct.to(orig_dtype)


GATE_MODE_PRESETS = {
    "full": dict(
        use_ct_history=True,
        use_innovation=True,
        fixed_fusion=False,
    ),
    "ct_history": dict(
        use_ct_history=True,
        use_innovation=False,
        fixed_fusion=False,
    ),
    "innovation_only": dict(
        use_ct_history=False,
        use_innovation=True,
        fixed_fusion=False,
    ),
    "linear_scalar": dict(
        use_ct_history=False,
        use_innovation=False,
        fixed_fusion=False,
    ),
    "fixed_add": dict(
        use_ct_history=False,
        use_innovation=False,
        fixed_fusion=True,
    ),
    "no_text": dict(
        use_ct_history=False,
        use_innovation=False,
        fixed_fusion=False,
    ),
}


class EventConditionedTextGate(nn.Module):
    """
    History-Aware Text Innovation and Scalar Residual Gating (Simplified Upgraded ECTRG).

    Retains strictly the two essential upgrades over vanilla ECTRG:
      1. History awareness (`use_ct_history`): continuous-time Hawkes exponential-decay
         history state h_i^{struct} over preceding type-time events.
      2. Information innovation (`use_innovation`): filtration-conditioned text innovation
         d_i = x_i - sg(x_hat_i(h_i^{struct})) subtracting history-predictable redundancy.

    Presets via `gate_mode`:
      - `full`: history awareness + text innovation + scalar residual gate
      - `ct_history`: history awareness only + scalar residual gate
      - `innovation_only`: single-step state + text innovation + scalar residual gate
      - `linear_scalar`: vanilla ECTRG (single-step q_i, raw text, scalar residual gate)
      - `fixed_add`: fixed additive text residual without gating
      - `no_text`: structured type-time backbone bypass only
    """

    def __init__(
        self,
        embed_dim: int,
        gate_mode: str = "full",
        init_bias: float = -1.0,
        init_residual_scale: float = 1.0,
        use_ct_history=None,
        use_innovation=None,
    ):
        super().__init__()
        if gate_mode not in GATE_MODE_PRESETS:
            raise ValueError(
                f"Unsupported gate_mode='{gate_mode}'. Choose from {list(GATE_MODE_PRESETS.keys())}."
            )

        preset = dict(GATE_MODE_PRESETS[gate_mode])
        if use_ct_history is not None:
            preset["use_ct_history"] = bool(use_ct_history)
        if use_innovation is not None:
            preset["use_innovation"] = bool(use_innovation)

        self.embed_dim = embed_dim
        self.state_dim = embed_dim * 2
        self.gate_mode = gate_mode
        self.use_ct_history = preset["use_ct_history"]
        self.use_innovation = preset["use_innovation"]
        self.fixed_fusion = preset["fixed_fusion"]
        self.no_text = gate_mode == "no_text"

        if self.use_ct_history:
            self.history_encoder = ContinuousTimeHistoryEncoder(self.state_dim)
        else:
            self.history_encoder = None

        if self.use_innovation:
            self.text_predictor = nn.Linear(self.state_dim, embed_dim)
        else:
            self.text_predictor = None

        self.residual_proj = nn.Sequential(
            nn.Linear(embed_dim, self.state_dim),
            nn.GELU(),
            nn.LayerNorm(self.state_dim),
        )

        # Clean scalar residual gate conditioned on [h_struct; r_tilde]
        self.gate = nn.Linear(self.state_dim * 2, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, float(init_bias))

        init_logit = self._inverse_softplus_scalar(init_residual_scale)
        self.residual_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))

    @staticmethod
    def _inverse_softplus_scalar(value: float) -> float:
        value = max(float(value), 1e-4)
        return math.log(math.expm1(value))

    def forward(
        self,
        event_embeddings: torch.Tensor,
        time_embeddings: torch.Tensor,
        text_emb: torch.Tensor,
        time_delta_seqs: torch.Tensor,
        non_pad_mask: torch.Tensor,
        force_disable_text: bool = False,
    ):
        sequence_embeddings = torch.cat([event_embeddings, time_embeddings], dim=-1)  # [B, S, 2d]
        orig_dtype = sequence_embeddings.dtype
        batch_size, seq_len, _ = sequence_embeddings.shape

        valid_mask = (text_emb.abs().sum(dim=-1) > 1e-5) & non_pad_mask
        if self.no_text or force_disable_text:
            valid_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        valid_float = valid_mask.float().unsqueeze(-1)  # [B, S, 1]

        zero_scalar = sequence_embeddings.new_zeros((), dtype=torch.float32)
        zero_gate = torch.zeros(batch_size, seq_len, 1, device=sequence_embeddings.device, dtype=torch.float32)
        zero_norm = torch.zeros(batch_size, seq_len, device=sequence_embeddings.device, dtype=torch.float32)

        if self.no_text or force_disable_text:
            return sequence_embeddings, {
                "gate": zero_gate,
                "valid_mask": valid_mask,
                "innov_loss": zero_scalar,
                "gate_reg_loss": zero_scalar,
                "innov_norm": zero_norm,
                "rel_innov": zero_norm,
            }

        # Step 1: Causal continuous-time structured history state h_i^{struct}
        if self.history_encoder is not None:
            h_struct = self.history_encoder(sequence_embeddings, time_delta_seqs, non_pad_mask)
        else:
            h_struct = sequence_embeddings

        # Step 2: Filtration-conditioned text innovation d_i = x_i - sg(x_hat_i)
        innov_loss = zero_scalar
        if self.text_predictor is not None:
            pred_dtype = self.text_predictor.weight.dtype
            pred_text = self.text_predictor(h_struct.detach().to(pred_dtype))
            target_text = text_emb.detach().to(pred_dtype)
            if valid_mask.any():
                sq_err = ((pred_text.float() - target_text.float()) ** 2).mean(dim=-1)
                innov_loss = (sq_err * valid_mask.float()).sum() / valid_mask.float().sum().clamp_min(1.0)
            raw_innovation = (text_emb - pred_text.detach().to(text_emb.dtype)) * valid_mask.to(text_emb.dtype).unsqueeze(-1)
            d_norm = (raw_innovation.float().pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
            x_norm = (text_emb.float().pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
            rel_innov = (d_norm / (x_norm + 1e-6)).clamp(0.0, 1.0).detach() * valid_float
        else:
            raw_innovation = text_emb
            rel_innov = valid_float

        innov_norm = (raw_innovation.float().norm(dim=-1) / math.sqrt(self.embed_dim)) * valid_mask.float()

        proj_dtype = self.residual_proj[0].weight.dtype
        r_tilde = self.residual_proj(raw_innovation.to(proj_dtype))  # [B, S, 2d]
        r_tilde = (r_tilde.float() * rel_innov).to(proj_dtype)

        if self.fixed_fusion:
            fused = sequence_embeddings + (valid_float.to(orig_dtype) * r_tilde.to(orig_dtype))
            return fused, {
                "gate": valid_float,
                "valid_mask": valid_mask,
                "innov_loss": innov_loss,
                "gate_reg_loss": zero_scalar,
                "innov_norm": innov_norm,
                "rel_innov": rel_innov.squeeze(-1),
            }

        # Step 3: Scalar residual gate preserving exact structured bypass q_i
        gate_input = torch.cat([h_struct.to(proj_dtype), r_tilde], dim=-1)
        g_raw = torch.sigmoid(self.gate(gate_input.to(self.gate.weight.dtype))).float()
        g = g_raw * valid_float
        scale = F.softplus(self.residual_logit).float()

        fused = (sequence_embeddings.float() + scale * g * r_tilde.float()).to(orig_dtype)

        if valid_mask.any():
            gate_reg_loss = (g.squeeze(-1) * valid_mask.float()).sum() / float(max(batch_size, 1))
        else:
            gate_reg_loss = zero_scalar

        return fused, {
            "gate": g,
            "valid_mask": valid_mask,
            "innov_loss": innov_loss,
            "gate_reg_loss": gate_reg_loss,
            "innov_norm": innov_norm,
            "rel_innov": rel_innov.squeeze(-1),
        }
