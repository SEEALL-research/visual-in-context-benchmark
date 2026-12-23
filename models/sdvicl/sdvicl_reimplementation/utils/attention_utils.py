import math
import torch

from models.sdvicl.sdvicl_reimplementation.constants import OUT_INDEX


def should_mix_keys_and_values(model, hidden_states: torch.Tensor) -> bool:
    """ Verify whether we should perform the mixing in the current timestep. """
    is_in_32_timestep_range = (
            model.config.cross_attn_32_range.start <= model.step < model.config.cross_attn_32_range.end
    )
    is_in_64_timestep_range = (
            model.config.cross_attn_64_range.start <= model.step < model.config.cross_attn_64_range.end
    )
    is_hidden_states_32_square = (hidden_states.shape[1] == 32 ** 2)
    is_hidden_states_64_square = (hidden_states.shape[1] == 64 ** 2)
    should_mix = (is_in_32_timestep_range and is_hidden_states_32_square) or \
                 (is_in_64_timestep_range and is_hidden_states_64_square)
    return should_mix


def compute_scaled_dot_product_attention(Q, K, V, edit_map=False, is_cross=False, contrast_strength=1.0, temperature=1.0):
    """Compute the scale dot product attention, potentially with our contrasting operation."""
    attn_weight = torch.softmax(
        (Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))), dim=-1)

    attn_result = attn_weight @ V

    if edit_map and not is_cross:
        K_context_in = torch.cat([K[i].transpose(-2, -1) for i in range(1, K.shape[0] - 1, 2)], dim=-1)
        iwpe_attn = torch.softmax((Q[OUT_INDEX] @ K_context_in / (temperature * math.sqrt(Q.size(-1)))), dim=-1)

        iwpe_attn = torch.stack([
            torch.clip(enhance_tensor(iwpe_attn[head_idx], contrast_factor=contrast_strength), min=0.0, max=1.0)
            for head_idx in range(attn_weight.shape[1])
        ])

        V_context_out = torch.cat([V[i] for i in range(2, V.shape[0], 2)], dim=1)
        attn_result[OUT_INDEX] = iwpe_attn @ V_context_out

    return attn_result, attn_weight


def enhance_tensor(tensor: torch.Tensor, contrast_factor: float = 1.67) -> torch.Tensor:
    """ Compute the attention map contrasting. """
    adjusted_tensor = (tensor - tensor.mean(dim=-1).unsqueeze(-1)) * contrast_factor + tensor.mean(dim=-1).unsqueeze(-1)
    return adjusted_tensor
