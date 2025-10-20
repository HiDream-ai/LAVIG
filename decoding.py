import torch

from baselines.vcd.utils import *
from baselines.inter.utils import *
from baselines.vaf.utils import *


def process_input(processor, messages, device):
    inputs = processor.apply_chat_template(
        messages, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_dict=True, 
        return_tensors="pt",
        padding=True
    ).to(device, dtype=torch.bfloat16)
    return inputs


def generate_completion_ids(model, processor, method, messages, **kwargs):

    max_new_tokens = kwargs.get("max_new_tokens") if kwargs.get("max_new_tokens") is not None else 2048

    # vluh (ours)
    if method == "vluh":
        # kwargs
        start_image_token_id = processor.start_image_token_id if hasattr(processor, "start_image_token_id") else processor.vision_start_token_id
        end_image_token_id = processor.end_image_token_id if hasattr(processor, "end_image_token_id") else processor.vision_end_token_id
        custom_generate = kwargs.get("custom_generate") if kwargs.get("custom_generate") is not None else None
        # inputs
        inputs = process_input(processor, messages, model.device)
        # generation
        generate_ids = model.generate(
            inputs=inputs, 
            start_image_token_id=start_image_token_id,
            end_image_token_id=end_image_token_id,
            max_new_tokens=max_new_tokens,
            custom_generate=custom_generate
        )
        
    # baselines    
    elif method == "greedy":
        # inputs
        inputs = process_input(processor, messages, model.device)
        # generation
        generate_ids = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens
        )

    elif method == "beam":
        # kwargs
        num_beams = kwargs.get("num_beams") if kwargs.get("num_beams") is not None else 1
        # inputs
        inputs = process_input(processor, messages, model.device)
        # generation
        generate_ids = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens, 
            num_beams=num_beams
        )

    elif method == "nucleus":
        # kwargs
        top_p = kwargs.get("top_p") if kwargs.get("top_p") is not None else 0.95
        top_k = kwargs.get("top_k") if kwargs.get("top_k") is not None else 0
        # inputs
        inputs = process_input(processor, messages, model.device)
        # generation
        generate_ids = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens, 
            top_p=top_p, 
            top_k=top_k,
            do_sample=True,
        )

    elif method == "vcd":
        # kwargs
        alpha = kwargs.get("alpha") if kwargs.get("alpha") is not None else 1.0
        beta = kwargs.get("beta") if kwargs.get("beta") is not None else 0.1
        custom_generate = kwargs.get("custom_generate") if kwargs.get("custom_generate") is not None else None
        # inputs
        inputs = process_input(processor, messages, model.device)
        inputs_cd = inputs.copy()
        inputs_cd["pixel_values"] = add_diffusion_noise(inputs_cd["pixel_values"], 500)
        # generation
        generate_ids = model.generate(
            inputs=inputs, 
            inputs_cd=inputs_cd,
            alpha=alpha,
            beta=beta,
            max_new_tokens=max_new_tokens,
            custom_generate=custom_generate
        )

    elif method == "icd":
        # kwargs
        alpha = kwargs.get("alpha") if kwargs.get("alpha") is not None else 1.0
        beta = kwargs.get("beta") if kwargs.get("beta") is not None else 0.1
        custom_generate = kwargs.get("custom_generate") if kwargs.get("custom_generate") is not None else None
        # inputs
        inputs = process_input(processor, messages, model.device)
        messages_cd = []
        for message in messages:
            message_cd = message.copy()
            message_cd[-1]["content"][-1]["text"] = "You are a confused object detector."
            messages_cd.append(message_cd)
        inputs_cd = process_input(processor, messages_cd, model.device)
        # generation
        generate_ids = model.generate(
            inputs=inputs, 
            inputs_cd=inputs_cd,
            alpha=alpha,
            beta=beta,
            max_new_tokens=max_new_tokens,
            custom_generate=custom_generate
        )

    elif method == "opera":
        # kwargs
        start_image_token_id = processor.start_image_token_id if hasattr(processor, "start_image_token_id") else processor.vision_start_token_id
        end_image_token_id = processor.end_image_token_id if hasattr(processor, "end_image_token_id") else processor.vision_end_token_id
        num_beams = kwargs.get("num_beams") if kwargs.get("num_beams") is not None else 1
        scale_factor = kwargs.get("scale_factor") if kwargs.get("scale_factor") is not None else 50.0
        threshold = kwargs.get("threshold") if kwargs.get("threshold") is not None else 15
        num_attention_candicates = kwargs.get("num_attention_candicates") if kwargs.get("num_attention_candicates") is not None else 1
        penalty_weights = kwargs.get("penalty_weights") if kwargs.get("penalty_weights") is not None else 1.0
        custom_generate = kwargs.get("custom_generate") if kwargs.get("custom_generate") is not None else None
        # inputs
        inputs = process_input(processor, messages, model.device)
        # generation
        generate_ids = model.generate(
            inputs=inputs,
            start_image_token_id=start_image_token_id,
            end_image_token_id=end_image_token_id,
            num_beams=num_beams,
            scale_factor=scale_factor,
            threshold=threshold,
            num_attention_candicates=num_attention_candicates,
            penalty_weights=penalty_weights,
            max_new_tokens=max_new_tokens,
            custom_generate=custom_generate
        )

    elif method == "vaf":
        # kwargs
        start_image_token_id = processor.start_image_token_id if hasattr(processor, "start_image_token_id") else processor.vision_start_token_id
        end_image_token_id = processor.end_image_token_id if hasattr(processor, "end_image_token_id") else processor.vision_end_token_id
        custom_generate = kwargs.get("custom_generate") if kwargs.get("custom_generate") is not None else None
        # inputs
        inputs = process_input(processor, messages, model.device)
        # generation
        generate_ids = model.generate(
            inputs=inputs, 
            start_image_token_id=start_image_token_id,
            end_image_token_id=end_image_token_id,
            max_new_tokens=max_new_tokens,
            custom_generate=custom_generate
        )

    elif method == "memvr":
        gamma = kwargs.get("gamma") if kwargs.get("gamma") is not None else 0.75
        uncertainty_n = kwargs.get("uncertainty_n") if kwargs.get("uncertainty_n") is not None else 10
        custom_generate = kwargs.get("custom_generate") if kwargs.get("custom_generate") is not None else None
        # inputs
        inputs = process_input(processor, messages, model.device)
        # generation
        generate_ids = model.generate(
            inputs=inputs, 
            gamma=gamma,
            uncertainty_n=uncertainty_n,
            max_new_tokens=max_new_tokens,
            custom_generate=custom_generate
        )

    elif method == "inter":
        # kwargs
        custom_generate = kwargs.get("custom_generate") if kwargs.get("custom_generate") is not None else None
        beta = kwargs.get("beta") if kwargs.get("beta") is not None else 0.1
        var_k = kwargs.get("var_k") if kwargs.get("var_k") is not None else 1.0
        # inputs
        inputs = process_input(processor, messages, model.device)
        messages_no_text = []
        for message in messages:
            message_no_text = message.copy()
            message_no_text[-1]["content"][-1]["text"] = ""
            messages_no_text.append(message_no_text)
        inputs_no_text = process_input(processor, messages_no_text, model.device)
        # generation
        generate_ids = model.generate(
            inputs=inputs, 
            inputs_no_text=inputs_no_text, 
            beta=beta,
            var_k=var_k,
            max_new_tokens=max_new_tokens, 
            custom_generate=custom_generate
        )

    completion_ids = generate_ids[:, inputs["input_ids"].shape[1]:]

    return completion_ids