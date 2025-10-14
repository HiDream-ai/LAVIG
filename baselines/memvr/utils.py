import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model, Qwen3MLP
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


class AdaptQwen3Model(Qwen3Model):
    def __init__(self, config: Qwen3Config, gamma, uncertainty_n):
        super().__init__(config)
        self.gamma = gamma
        self.uncertainty_n = uncertainty_n

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # Prepare mask arguments
            mask_kwargs = {
                "config": self.config,
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            # The sliding window alternating layers are not always activated depending on the config
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        lm_head = kwargs["lm_head"]
        
        trigger = torch.zeros(hidden_states.size(0), dtype=torch.bool, device=hidden_states.device)
        alpha = torch.zeros(hidden_states.size(0), dtype=torch.float, device=hidden_states.device)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                alpha=alpha,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            norm_hidden_states = self.norm(hidden_states)
            logits = lm_head(norm_hidden_states)
            logits = logits[:, -1, :]

            top_k_scores, _ = torch.topk(logits, self.uncertainty_n)
            probabilities = F.softmax(top_k_scores, dim=-1)
            entropy = torch.sum((-probabilities[:self.uncertainty_n] * torch.log(probabilities[:self.uncertainty_n])) / np.log(self.uncertainty_n), dim=-1)
            alpha = 2 * torch.clamp(entropy - self.gamma, min=0) * (~trigger) 
            trigger = trigger | (alpha > 0)

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class AdaptQwen3MLP(Qwen3MLP):
    def __init__(self, config):
        super().__init__(config)

    def forward(self, x, **kwargs):
        vision_features = kwargs["vision_features"]
        alpha = kwargs["alpha"][:, None, None]

        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        vis_inject_proj = torch.matmul(self.act_fn(torch.matmul(x, vision_features.T)) * torch.matmul(x, vision_features.T), vision_features)
        final_proj = (1 - alpha) * down_proj + alpha * vis_inject_proj
        return final_proj


def memvr_renew(model, **kwargs):
    gamma = kwargs.get("gamma") if kwargs.get("gamma") is not None else 0.75
    uncertainty_n = kwargs.get("uncertainty_n") if kwargs.get("uncertainty_n") is not None else 10
    llm_adap = AdaptQwen3Model(model.model.language_model.config, gamma, uncertainty_n)
    llm_adap.load_state_dict(model.model.language_model.state_dict())
    model.model.language_model = llm_adap

    for layer in model.model.language_model.layers:
        mlp_adap = AdaptQwen3Model(layer.mlp.config)
        mlp_adap.load_state_dict(layer.mlp.state_dict())
        layer.mlp = mlp_adap
    
    return model