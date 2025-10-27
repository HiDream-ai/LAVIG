import math
import torch
import torch.nn.functional as F
from torch import nn
from typing import Optional, Unpack, Union
from transformers.utils import TransformersKwargs
from transformers.utils.generic import check_model_inputs
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model, Qwen3Attention, repeat_kv, apply_rotary_pos_emb
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel, Qwen3VLTextAttention
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


# Adaptation for InternVL3.5
class AdaptQwen3Model4InternVL35(Qwen3Model):

    def __init__(self, config: Qwen3Config, alpha: float):
        super().__init__(config)
        self.alpha = alpha

    @check_model_inputs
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
        past_key_values_cd = kwargs.get("past_key_values_cd")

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
        hidden_states_cd = inputs_embeds.clone()
        sys_lens = kwargs.get("system_prompt_length").tolist()
        img_lens = kwargs.get("image_prompt_length").tolist()  

        if hidden_states.size(1) != 1:
            for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                hidden_states_cd[id, sys_len:sys_len+img_len, :] = torch.randn(
                    (img_len, hidden_states.size(-1)), 
                    dtype=hidden_states.dtype, device=hidden_states.device
                )
        prob_gap = None

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        position_embeddings_cd = self.rotary_emb(hidden_states_cd, position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states_temp = self.norm(hidden_states)[:, -1, :]
            hidden_states_cd_temp = self.norm(hidden_states_cd)[:, -1, :]
            logits_temp = self.lm_head(hidden_states_temp)
            logits_cd_temp = self.lm_head(hidden_states_cd_temp)
            prob_gap = (F.softmax(logits_temp, dim=-1).to(torch.float32) * F.softmax(logits_cd_temp, dim=-1).to(torch.float32)).sum(-1).to(hidden_states.dtype)
            prob_gap = 1 - prob_gap

            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                prob_gap=prob_gap,
                no_image=False,
                **kwargs,
            )

            hidden_states_cd = decoder_layer(
                hidden_states_cd,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                position_ids=position_ids,
                past_key_values=past_key_values_cd,
                cache_position=cache_position,
                position_embeddings=position_embeddings_cd,
                prob_gap=None,
                no_image=True,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        hidden_states_cd = self.norm(hidden_states_cd)
        hidden_states = (1 + self.alpha) * hidden_states - self.alpha * hidden_states_cd
        
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class AttnAdapter4InternVL35(Qwen3Attention):

    def __init__(self, config: Qwen3Config, layer_idx: int, global_enh: float, ema_beta: float):
        super().__init__(config, layer_idx)
        self.global_enh = global_enh
        self.ema_beta = ema_beta

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        q_len = hidden_states.size(1)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        sys_lens = kwargs.get("system_prompt_length").tolist()
        img_lens = kwargs.get("image_prompt_length").tolist()
        no_image = kwargs.get("no_image")   
        prob_gap = kwargs.get("prob_gap")

        if not no_image: 
            if q_len != 1:
                for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                    gap_weight = 0 if prob_gap is None else prob_gap[id]
                    seq_length = attn_weights.size(-2)
                    attn_weights[id, :, sys_len+img_len:seq_length-1, sys_len:sys_len+img_len] *= 1 + self.global_enh
                    attn_weights[id, :, -1, sys_len:sys_len+img_len] *= 1 + self.global_enh * gap_weight
            else:
                for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                    gap_weight = 0 if prob_gap is None else prob_gap[id]
                    attn_weights[id, :, :, sys_len:sys_len+img_len] *= 1 + self.global_enh * gap_weight
                curr_attn_vis_scores = kwargs.get("curr_attn_vis_scores")
                if curr_attn_vis_scores is not None:
                    attn_weights_temp = attn_weights + attention_mask
                    attn_weights_temp = nn.functional.softmax(attn_weights_temp, dim=-1, dtype=torch.float32).to(query_states.dtype)
                    for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                        attn_weights_temp_id = attn_weights_temp[id, :, :, sys_len:sys_len+img_len].sum(-1)  # H, 1
                        drop_rate = torch.clamp(1 - attn_weights_temp_id / curr_attn_vis_scores[self.layer_idx, id, ...], 0)
                        local_enh = drop_rate * (1 - self.ema_beta)
                        attn_weights[id, :, :, sys_len:sys_len+img_len] *= 1 + local_enh.unsqueeze(-1)

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights


def vluh_renew_internvl(model, **kwargs):
    global_enh = kwargs.get("global_enh") if kwargs.get("global_enh") is not None else 0.1
    alpha = kwargs.get("alpha") if kwargs.get("alpha") is not None else 0.5
    ema_beta = kwargs.get("ema_beta") if kwargs.get("ema_beta") is not None else 0.9
    llm_adap = AdaptQwen3Model4InternVL35(model.model.language_model.config, alpha).to(torch.bfloat16).to(model.device)
    llm_adap.load_state_dict(model.model.language_model.state_dict())
    llm_adap.lm_head = model.lm_head
    model.model.language_model = llm_adap
    print("Successfully Update Qwen3Model for VLUH - InternVL35!")

    for i, layer in enumerate(model.model.language_model.layers):
        attn_adap = AttnAdapter4InternVL35(layer.self_attn.config, i, global_enh, ema_beta).to(torch.bfloat16).to(model.device)
        attn_adap.load_state_dict(layer.self_attn.state_dict())
        layer.self_attn = attn_adap
        print(f"Successfully Update Qwen3Attention {i} for VLUH - InternVL35!")
            
    return model


# Adaptation for Qwen3-VL
class AdaptQwen3Model4Qwen3VL(Qwen3VLTextModel):
    def __init__(self, config: Qwen3VLTextConfig, alpha: float):
        super().__init__(config)
        self.alpha = alpha

    @check_model_inputs
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # args for deepstack
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[tuple, BaseModelOutputWithPast]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)
        past_key_values_cd = kwargs.get("past_key_values_cd")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        attention_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )

        hidden_states = inputs_embeds
        hidden_states_cd = inputs_embeds.clone()
        sys_lens = kwargs.get("system_prompt_length").tolist()
        img_lens = kwargs.get("image_prompt_length").tolist()  

        if hidden_states.size(1) != 1:
            for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                hidden_states_cd[id, sys_len:sys_len+img_len, :] = torch.randn(
                    (img_len, hidden_states.size(-1)), 
                    dtype=hidden_states.dtype, device=hidden_states.device
                )
        prob_gap = None

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        position_embeddings_cd = self.rotary_emb(hidden_states_cd, position_ids)

        # decoder layers
        for layer_idx, decoder_layer in enumerate(self.layers):
            hidden_states_temp = self.norm(hidden_states)[:, -1, :]
            hidden_states_cd_temp = self.norm(hidden_states_cd)[:, -1, :]
            logits_temp = self.lm_head(hidden_states_temp)
            logits_cd_temp = self.lm_head(hidden_states_cd_temp)
            prob_gap = (F.softmax(logits_temp, dim=-1).to(torch.float32) * F.softmax(logits_cd_temp, dim=-1).to(torch.float32)).sum(-1).to(hidden_states.dtype)
            prob_gap = 1 - prob_gap

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                prob_gap=prob_gap,
                no_image=False,
                **kwargs,
            )
            hidden_states = layer_outputs

            layer_outputs_cd = decoder_layer(
                hidden_states_cd,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values_cd,
                cache_position=cache_position,
                position_embeddings=position_embeddings_cd,
                prob_gap=None,
                no_image=True,
                **kwargs,
            )
            hidden_states_cd = layer_outputs_cd

            # add visual features to the hidden states of first several layers
            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )
                hidden_states_cd = self._deepstack_process(
                    hidden_states_cd,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

        hidden_states = self.norm(hidden_states)
        hidden_states_cd = self.norm(hidden_states_cd)
        hidden_states = (1 + self.alpha) * hidden_states - self.alpha * hidden_states_cd

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class AttnAdapter4Qwen3VL(Qwen3VLTextAttention):

    def __init__(self, config: Qwen3VLTextConfig, layer_idx: int, global_enh: float, ema_beta: float):
        super().__init__(config, layer_idx)
        self.global_enh = global_enh
        self.ema_beta = ema_beta

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        q_len = hidden_states.size(1)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        sys_lens = kwargs.get("system_prompt_length").tolist()
        img_lens = kwargs.get("image_prompt_length").tolist()
        no_image = kwargs.get("no_image")   
        prob_gap = kwargs.get("prob_gap")

        if not no_image:
            if q_len != 1:
                for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                    gap_weight = 0 if prob_gap is None else prob_gap[id]
                    seq_length = attn_weights.size(-2)
                    attn_weights[id, :, sys_len+img_len:seq_length-1, sys_len:sys_len+img_len] *= 1 + self.global_enh
                    attn_weights[id, :, -1, sys_len:sys_len+img_len] *= 1 + self.global_enh * gap_weight
            else:
                for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                    gap_weight = 0 if prob_gap is None else prob_gap[id]
                    attn_weights[id, :, :, sys_len:sys_len+img_len] *= 1 + self.global_enh * gap_weight
                curr_attn_vis_scores = kwargs.get("curr_attn_vis_scores")
                if curr_attn_vis_scores is not None:
                    attn_weights_temp = attn_weights + attention_mask
                    attn_weights_temp = nn.functional.softmax(attn_weights_temp, dim=-1, dtype=torch.float32).to(query_states.dtype)
                    for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                        attn_weights_temp_id = attn_weights_temp[id, :, :, sys_len:sys_len+img_len].sum(-1)  # H, 1
                        drop_rate = torch.clamp(1 - attn_weights_temp_id / curr_attn_vis_scores[self.layer_idx, id, ...], 0)
                        local_enh = drop_rate * (1 - self.ema_beta)
                        attn_weights[id, :, :, sys_len:sys_len+img_len] *= 1 + local_enh.unsqueeze(-1)
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights
    

def vluh_renew_qwenvl(model, **kwargs):
    global_enh = kwargs.get("global_enh") if kwargs.get("global_enh") is not None else 0.1
    alpha = kwargs.get("alpha") if kwargs.get("alpha") is not None else 0.5
    ema_beta = kwargs.get("ema_beta") if kwargs.get("ema_beta") is not None else 0.9
    llm_adap = AdaptQwen3Model4Qwen3VL(model.model.language_model.config, alpha).to(torch.bfloat16).to(model.device)
    llm_adap.load_state_dict(model.model.language_model.state_dict())
    llm_adap.lm_head = model.lm_head
    model.model.language_model = llm_adap
    print("Successfully Update Qwen3VLTextModel for VLUH - Qwen3VL!")

    for i, layer in enumerate(model.model.language_model.layers):
        attn_adap = AttnAdapter4Qwen3VL(layer.self_attn.config, i, global_enh, ema_beta).to(torch.bfloat16).to(model.device)
        attn_adap.load_state_dict(layer.self_attn.state_dict())
        layer.self_attn = attn_adap
        print(f"Successfully Update Qwen3VLTextAttention {i} for VLUH - Qwen3VL!")
            
    return model