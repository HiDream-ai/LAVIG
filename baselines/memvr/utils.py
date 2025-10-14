import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model, Qwen3DecoderLayer, Qwen3MLP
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


class AdaptQwen3DecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, **kwargs)
        hidden_states = residual + hidden_states
        return hidden_states


class AdaptQwen3MLP(Qwen3MLP):
    def __init__(self, config):
        super().__init__(config)

    def forward(self, x, **kwargs):
        vision_features = kwargs["vision_features"]
        alpha = kwargs["alpha"][:, None, None]
        
        adap_gatew = (torch.mean(torch.abs(self.gate_proj.weight)) / (torch.mean(torch.abs(vision_features)))) * vision_features
        adap_upw = (torch.mean(torch.abs(self.up_proj.weight)) / (torch.mean(torch.abs(vision_features)))) * vision_features
        adap_downw = (torch.mean(torch.abs(self.down_proj.weight)) / (torch.mean(torch.abs(vision_features)))) * vision_features

        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        vis_inject_proj = torch.matmul(self.act_fn(torch.matmul(x, adap_gatew.T)) * torch.matmul(x, adap_upw.T), adap_downw)
        norm_vis_inject_proj = (torch.mean(torch.abs(down_proj)) / torch.mean(torch.abs((vis_inject_proj)))) * vis_inject_proj
        final_proj = (1 - alpha) * down_proj + alpha * norm_vis_inject_proj
        return final_proj


def memvr_renew(model, **kwargs):
    gamma = kwargs.get("gamma") if kwargs.get("gamma") is not None else 0.75
    uncertainty_n = kwargs.get("uncertainty_n") if kwargs.get("uncertainty_n") is not None else 10
    llm_adap = AdaptQwen3Model(model.model.language_model.config, gamma, uncertainty_n).to(torch.bfloat16).to(model.device)
    llm_adap.load_state_dict(model.model.language_model.state_dict())
    model.model.language_model = llm_adap
    print("Successfully Update Qwen3Model for MemVR!")

    for i, layer in enumerate(model.model.language_model.layers):
        decoder_adap = AdaptQwen3DecoderLayer(layer.mlp.config, i).to(torch.bfloat16).to(model.device)
        decoder_adap.load_state_dict(layer.state_dict())
        layer = decoder_adap
        print(f"Successfully Update Qwen3DecoderLayer {i} for MemVR!")
        mlp_adap = AdaptQwen3MLP(layer.mlp.config).to(torch.bfloat16).to(model.device)
        mlp_adap.load_state_dict(layer.mlp.state_dict())
        layer.mlp = mlp_adap
        print(f"Successfully Update Qwen3MLP {i} for MemVR!")
    
    return model