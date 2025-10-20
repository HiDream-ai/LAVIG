import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from typing import Union
from transformers import DynamicCache
from transformers.generation.stopping_criteria import EosTokenCriteria, MaxLengthCriteria, StoppingCriteriaList


def check_early_stop_heuristic(
    is_early_stop_heuristic_unsatisfied: torch.Tensor,
    running_beam_scores: torch.Tensor,
    beam_scores: torch.Tensor,
    is_sent_finished: torch.Tensor,
    cur_len: int,
    max_length: int,
    decoder_prompt_len: int,
    early_stopping: Union[bool, str],
    length_penalty: float,
):
    if early_stopping == "never" and length_penalty > 0.0:
        best_hypothetical_length = max_length - decoder_prompt_len
    else:
        best_hypothetical_length = cur_len - decoder_prompt_len
    best_possible_running_score = running_beam_scores[:, :1] / (best_hypothetical_length**length_penalty)
    worst_finished_score = torch.where(is_sent_finished, torch.min(beam_scores, dim=1, keepdim=True)[0], -1.0e9)
    return is_early_stop_heuristic_unsatisfied & torch.any(
        best_possible_running_score > worst_finished_score, dim=-1, keepdim=True
    )
    

def beam_search_has_unfinished_sequences(
    is_early_stop_heuristic_unsatisfied: torch.Tensor,
    is_sent_finished: torch.Tensor,
    next_token_hits_stopping_criteria: torch.Tensor,
    early_stopping: Union[bool, str],
):
    # a. Can the open beams improve the top completed scores?
    improvement_possible = torch.any(is_early_stop_heuristic_unsatisfied)

    # b. Is there still a beam without fully completed sequences? This is only relevant if early_stopping is
    # enabled, where we want to finish as soon as all beams have a completed sequence.
    exists_open_beam = ~(torch.all(is_sent_finished) & (early_stopping is True))

    # c. Have we hit a stopping criteria with all running sequences and have no way to continue? e.g. we have
    # reached `max_length``
    valid_continuations = ~torch.all(next_token_hits_stopping_criteria)

    return improvement_possible & exists_open_beam & valid_continuations


def flatten_beam_dim(tensor: torch.Tensor) -> torch.Tensor:
    shape = list(tensor.shape)
    return torch.reshape(tensor, [shape[0] * shape[1]] + shape[2:])


def unflatten_beam_dim(tensor: torch.Tensor, batch_size: int, num_beams: int) -> torch.Tensor:
    shape = list(tensor.shape)
    return torch.reshape(tensor, [batch_size, num_beams] + shape[1:])


def gather_beams(tensor: torch.Tensor, beam_indices: torch.Tensor) -> torch.Tensor:
    # `take_along_dim` requires its indices arg to have the same number of dims as `input`
    while len(beam_indices.shape) < len(tensor.shape):
        beam_indices = beam_indices.unsqueeze(-1)
    gathered_tensor = torch.take_along_dim(input=tensor, indices=beam_indices, dim=1)
    return gathered_tensor


def get_top_k_continuations(
    accumulated_log_probs: torch.Tensor,
    running_sequences: torch.Tensor,
    running_beam_indices: torch.Tensor,
    cur_len: int,
    decoder_prompt_len: int,
    beams_to_keep: int,
    num_beams: int,
    vocab_size: int,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    topk_log_probs, topk_indices = torch.topk(accumulated_log_probs, k=beams_to_keep)

    # Gather K top beams, recover the beam index by floor division and token id by modulo division
    topk_current_beam_indices = topk_indices // vocab_size
    topk_running_beam_indices = gather_beams(running_beam_indices, topk_current_beam_indices)
    topk_running_sequences = gather_beams(running_sequences, topk_current_beam_indices)
    topk_ids = topk_indices % vocab_size

    # Update sequences for the K top-k new sequences.
    topk_running_sequences[:, :, cur_len] = topk_ids

    # we want to store the beam indices with batch information -> real beam index = beam index % num beams
    batch_offset = torch.arange(batch_size, device=topk_ids.device).view(-1, 1) * num_beams
    batch_modified_indices = topk_current_beam_indices + batch_offset
    topk_running_beam_indices[:, :, cur_len - decoder_prompt_len] = batch_modified_indices

    return topk_log_probs, topk_running_sequences, topk_running_beam_indices


def get_running_beams_for_next_iteration(
    topk_log_probs: torch.Tensor,
    topk_running_sequences: torch.Tensor,
    topk_running_beam_indices: torch.Tensor,
    next_token_hits_stopping_criteria: torch.Tensor,
    num_beams: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # To prevent these just finished sequences from being used in subsequent iterations, set their log probs
    # to a very large negative value
    topk_running_log_probs = topk_log_probs + next_token_hits_stopping_criteria.to(torch.float32) * -1.0e9

    next_topk_indices = torch.topk(topk_running_log_probs, k=num_beams)[1]
    running_sequences = gather_beams(topk_running_sequences, next_topk_indices)
    running_beam_scores = gather_beams(topk_running_log_probs, next_topk_indices)
    running_beam_indices = gather_beams(topk_running_beam_indices, next_topk_indices)
    return running_sequences, running_beam_scores, running_beam_indices


def update_finished_beams(
    sequences: torch.Tensor,
    topk_running_sequences: torch.Tensor,
    beam_scores: torch.Tensor,
    topk_log_probs: torch.Tensor,
    beam_indices: torch.Tensor,
    topk_running_beam_indices: torch.Tensor,
    is_early_stop_heuristic_unsatisfied: torch.Tensor,
    is_sent_finished: torch.Tensor,
    next_token_hits_stopping_criteria: torch.Tensor,
    top_num_beam_mask: torch.Tensor,
    num_beams: int,
    cur_len: int,
    decoder_prompt_len: int,
    length_penalty: float,
    early_stopping: Union[bool, str],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Only the top `num_beam` sequences can be considered for the final returned sequences. Remember: the
    # remaining sequences only exist as a backup to ensure that we have at least `num_beams` sequences to
    # continue.
    did_top_num_beams_just_finished = next_token_hits_stopping_criteria & top_num_beam_mask[None, :]

    # Further process topk logits for the finished beams
    # - add length penalty
    topk_log_probs = topk_log_probs / ((cur_len + 1 - decoder_prompt_len) ** length_penalty)
    # - make sure no scores can be added anymore if beam is full and early stopping is on
    beams_in_batch_are_full = torch.all(is_sent_finished, axis=-1, keepdims=True) & (early_stopping is True)
    topk_log_probs += beams_in_batch_are_full.to(torch.float32) * -1.0e9
    # - make sure no scores can be added anymore if improvement is not possible
    topk_log_probs += (~is_early_stop_heuristic_unsatisfied).to(torch.float32) * -1.0e9

    # - make sure still running sequences cannot be chosen as finalized beam
    topk_log_probs += (~did_top_num_beams_just_finished) * -1.0e9

    # Get finalized  `num_beam` sequences for the next generation step -- combine the previous finalized
    # data with the new finalized sequences (if any, non-finalized sequences have a very large negative score
    # in this step), and keep the best `num_beams` sequences.
    merged_sequences = torch.cat((sequences, topk_running_sequences), dim=1)
    merged_scores = torch.cat((beam_scores, topk_log_probs), dim=1)
    merged_beam_indices = torch.cat((beam_indices, topk_running_beam_indices), dim=1)
    merged_is_sent_finished = torch.cat((is_sent_finished, did_top_num_beams_just_finished), dim=1)
    topk_merged_indices = torch.topk(merged_scores, k=num_beams)[1]
    sequences = gather_beams(merged_sequences, topk_merged_indices)
    beam_scores = gather_beams(merged_scores, topk_merged_indices)
    beam_indices = gather_beams(merged_beam_indices, topk_merged_indices)
    is_sent_finished = gather_beams(merged_is_sent_finished, topk_merged_indices)
    return sequences, beam_scores, beam_indices, is_sent_finished


def generate(model, generation_config=None, **kwargs):
    
    inputs = kwargs["inputs"]
    start_image_token_id = kwargs["start_image_token_id"]
    end_image_token_id = kwargs["end_image_token_id"]
    num_beams = kwargs.get("num_beams") if kwargs.get("num_beams") is not None else 1
    scale_factor = kwargs.get("scale_factor") if kwargs.get("scale_factor") is not None else 50.0
    threshold = kwargs.get("threshold") if kwargs.get("threshold") is not None else 15
    num_attention_candidates = kwargs.get("num_attention_candidates") if kwargs.get("num_attention_candidates") is not None else 1
    penalty_weights = kwargs.get("penalty_weights") if kwargs.get("penalty_weights") is not None else 1.0
    window_size = kwargs.get("window_size") if kwargs.get("window_size") is not None else 512

    generation_config = generation_config or model.generation_config  # default to the model generation config
    batch_size, cur_length = inputs["input_ids"].shape[:2]
    max_length = cur_length + kwargs["max_new_tokens"] or generation_config.max_length

    input_ids = inputs["input_ids"].repeat_interleave(num_beams, dim=0)
    attention_mask = inputs["attention_mask"].repeat_interleave(num_beams, dim=0)
    pixel_values = inputs["pixel_values"].repeat_interleave(num_beams, dim=0)
    if inputs.get("image_grid_thw") is not None:
        image_grid_thw = inputs.get("image_grid_thw")
        image_grid_thw = image_grid_thw.repeat_interleave(num_beams, dim=0)
    else:
        image_grid_thw = None

    past_key_values = DynamicCache(config=model.config)
    cache_position = torch.arange(input_ids.shape[1], dtype=torch.int64, device=model.device)
    eos_token_id = model.config.text_config.eos_token_id
    output_ids = inputs["input_ids"]
    image_start = torch.where(output_ids == start_image_token_id)[1]
    image_end = torch.where(output_ids == end_image_token_id)[1] + 1

    stopping_criteria = StoppingCriteriaList()
    stopping_criteria.append(MaxLengthCriteria(max_length=max_length))
    stopping_criteria.append(EosTokenCriteria(eos_token_id=eos_token_id))

    decoder_prompt_len = cur_length
    this_peer_finished = False

    beams_to_keep = 2 * num_beams
    top_num_beam_mask = torch.cat(
        (torch.ones((num_beams), dtype=torch.bool), torch.zeros((beams_to_keep - num_beams), dtype=torch.bool)),
        dim=0,
    ).to(input_ids.device)
    all_scores = None

    output_fill_value = eos_token_id
    running_sequences = torch.full(
        (batch_size, num_beams, max_length),
        fill_value=output_fill_value,
        dtype=torch.int64,
        device=model.device,
    )
    running_sequences[:, :, :cur_length] = unflatten_beam_dim(input_ids, batch_size, num_beams)
    sequences = running_sequences.detach().clone()

    running_beam_scores = torch.zeros((batch_size, num_beams), dtype=torch.float, device=model.device)
    running_beam_scores[:, 1:] = -1e9
    beam_scores = torch.full((batch_size, num_beams), fill_value=-1e9, dtype=torch.float, device=model.device)

    is_sent_finished = torch.zeros((batch_size, num_beams), dtype=torch.bool, device=model.device)
    is_early_stop_heuristic_unsatisfied = torch.ones((batch_size, 1), dtype=torch.bool, device=model.device)
    next_token_hits_stopping_criteria = torch.zeros(
        (batch_size, num_beams), dtype=torch.bool, device=model.device
    )
    running_beam_indices = torch.full(
        (batch_size, num_beams, max_length - cur_length), fill_value=-1, dtype=torch.int32, device=model.device
    )
    beam_indices = running_beam_indices.detach().clone()

    early_stopping = False
    length_penalty = 1.0
    attn_previous = None

    while not this_peer_finished:
        # opera
        flat_running_sequences = flatten_beam_dim(running_sequences[:, :, :cur_length])
        if len(cache_position) == 1:
            flat_running_sequences = flat_running_sequences[:, -1:]
            pixel_values = None

        model_inputs = {
            "input_ids": flat_running_sequences,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
        }
        if image_grid_thw is not None:
            model_inputs["image_grid_thw"] = image_grid_thw
        model_outputs = model(
            **model_inputs, 
            output_attentions=True,
            use_cache=True
        )

        attention_mask = torch.cat(
            [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1
        )
        cache_position = cache_position[-1:] + 1

        if attn_previous is None:
            attn_previous = model_outputs.attentions[-1].clone()
        else:
            attn_previous = torch.cat([
                attn_previous, torch.zeros_like(attn_previous).sum(-1, keepdim=True)
            ], -1)
            attn_previous = torch.cat([
                attn_previous[beam_idx], model_outputs.attentions[-1].clone().max(1, keepdim=True).values.data
            ], -2)
        attn_previous = attn_previous.max(1, keepdim=True).values.data

        logits = model_outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=model.device)

        del model_outputs

        candidate_token_scores, candidate_tokens = torch.topk(
            logits, num_attention_candidates, dim=-1,
        )

        attn_last = []
        for cid in range(num_attention_candidates):
            inputs_tmp = {
                "input_ids": candidate_tokens[:, cid].unsqueeze(-1),
                "attention_mask": attention_mask.clone(),
                "cache_position": cache_position.clone(),
                "past_key_values": copy.deepcopy(past_key_values)
            }
            outputs_tmp = model(
                **inputs_tmp,
                output_attentions=True,
                use_cache=True
            )
            attn_output = outputs_tmp.attentions[-1].clone()
            attn_output = attn_output.max(1, keepdim=True).values.data
            attn_square = torch.cat([
                attn_previous, torch.zeros_like(attn_previous).sum(-1, keepdim=True)
            ], -1)
            attn_square = torch.cat([attn_square, attn_output], -2)
            attn_last.append(attn_square)

            del inputs_tmp, outputs_tmp, attn_output, attn_square

        attn_last = torch.cat(attn_last, 1)
        attn_last = attn_last / attn_last.sum(-1, keepdim=True)

        attn_local = attn_last[:, :, decoder_prompt_len:, decoder_prompt_len:]

        attn_local = scale_factor * attn_local
        attn_local_scores = torch.zeros((
            attn_local.shape[0], attn_local.shape[1], attn_local.shape[-1]
        ), dtype=torch.float16, device=model.device)
        for j in range(attn_local.shape[-1]):
            local_score = 1e-7 * attn_local[..., j:, j].prod(-1).data
            attn_local_scores[..., j] = local_score.to(torch.float32)
        
        cur_response_lens = attn_local.shape[-1]
        attn_scores = []
        for bid in range(attn_last.size(0)):
            attn_scores.append(attn_last[bid:bid+1, :, -1, image_start[bid // num_beams]:image_end[bid // num_beams]].sum(-1))
        attn_scores = torch.cat(attn_scores, dim=0)

        rollback_scores, rollback_locs = attn_local_scores.max(-1)
        rollback_loc = rollback_locs.mode().values.data
        rollback_loc = rollback_loc.mode().values.data

        penalty_scores = - attn_scores if cur_response_lens <= 10 else rollback_scores

        candidate_token_scores -= penalty_weights * penalty_scores

        logits.fill_(-999.)
        logits.scatter_(-1, candidate_tokens, candidate_token_scores)

        vocab_size = logits.size(-1)
        log_probs = nn.functional.log_softmax(logits, dim=-1)
        log_probs = unflatten_beam_dim(log_probs, batch_size, num_beams)
        log_probs = log_probs + running_beam_scores[:, :, None]
        log_probs = torch.reshape(log_probs, (batch_size, -1))

        topk_log_probs, topk_running_sequences, topk_running_beam_indices = get_top_k_continuations(
            accumulated_log_probs=log_probs,
            running_sequences=running_sequences,
            running_beam_indices=running_beam_indices,
            cur_len=cur_length,
            decoder_prompt_len=decoder_prompt_len,
            beams_to_keep=beams_to_keep,
            num_beams=num_beams,
            vocab_size=vocab_size,
            batch_size=batch_size,
        )

        next_token_hits_stopping_criteria = stopping_criteria(
            flatten_beam_dim(topk_running_sequences[:, :, : cur_length + 1]), 
            all_scores,
        )
        next_token_hits_stopping_criteria = unflatten_beam_dim(
            next_token_hits_stopping_criteria, batch_size, beams_to_keep
        )

        running_sequences, running_beam_scores, running_beam_indices = get_running_beams_for_next_iteration(
            topk_log_probs=topk_log_probs,
            topk_running_sequences=topk_running_sequences,
            topk_running_beam_indices=topk_running_beam_indices,
            next_token_hits_stopping_criteria=next_token_hits_stopping_criteria,
            num_beams=num_beams,
        )

        sequences, beam_scores, beam_indices, is_sent_finished = update_finished_beams(
            sequences=sequences,
            topk_running_sequences=topk_running_sequences,
            beam_scores=beam_scores,
            topk_log_probs=topk_log_probs,
            beam_indices=beam_indices,
            topk_running_beam_indices=topk_running_beam_indices,
            is_early_stop_heuristic_unsatisfied=is_early_stop_heuristic_unsatisfied,
            is_sent_finished=is_sent_finished,
            next_token_hits_stopping_criteria=next_token_hits_stopping_criteria,
            top_num_beam_mask=top_num_beam_mask,
            num_beams=num_beams,
            cur_len=cur_length,
            decoder_prompt_len=decoder_prompt_len,
            length_penalty=length_penalty,
            early_stopping=early_stopping,
        )

        beam_idx = flatten_beam_dim(running_beam_indices[..., cur_length - decoder_prompt_len])
        past_key_values.reorder_cache(beam_idx)

        cur_length += 1
        
        is_early_stop_heuristic_unsatisfied = check_early_stop_heuristic(
            is_early_stop_heuristic_unsatisfied=is_early_stop_heuristic_unsatisfied,
            running_beam_scores=running_beam_scores,
            beam_scores=beam_scores,
            is_sent_finished=is_sent_finished,
            cur_len=cur_length,
            max_length=max_length,
            decoder_prompt_len=decoder_prompt_len,
            early_stopping=early_stopping,
            length_penalty=length_penalty,
        )
        this_peer_finished = not beam_search_has_unfinished_sequences(
            is_early_stop_heuristic_unsatisfied,
            is_sent_finished,
            next_token_hits_stopping_criteria,
            early_stopping,
        )


    sequences = flatten_beam_dim(sequences[:, :1, :])
    beam_scores = flatten_beam_dim(beam_scores[:, :1])
    beam_indices = flatten_beam_dim(beam_indices[:, :1, :])

    max_generated_length = ((beam_indices + 1).bool()).sum(dim=1).max()
    output_length = decoder_prompt_len + max_generated_length
    sequences = sequences[:, :output_length]
    beam_indices = beam_indices[:, :max_generated_length]

    output_ids = sequences

    return output_ids