import torch

from baselines.vcd.utils import vcd_generate
from baselines.inter.utils import inter_generate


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

    if method == "greedy":

        inputs = process_input(processor, messages, model.device)
        generate_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

    elif method == "beam":

        inputs = process_input(processor, messages, model.device)
        num_beams = kwargs.get("num_beams") if kwargs.get("num_beams") is not None else 1
        generate_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=num_beams)

    elif method == "nucleus":

        inputs = process_input(processor, messages, model.device)
        top_p = kwargs.get("top_p") if kwargs.get("top_p") is not None else 0.95
        top_k = kwargs.get("top_k") if kwargs.get("top_k") is not None else 0
        generate_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, top_p=top_p, top_k=top_k)

    elif method == "vcd":

        inputs = process_input(processor, messages, model.device)
        alpha = kwargs.get("alpha") if kwargs.get("alpha") is not None else 1.0
        beta = kwargs.get("beta") if kwargs.get("beta") is not None else 0.1
        custom_generate = kwargs.get("custom_generate") if kwargs.get("custom_generate") is not None else None
        generate_ids = vcd_generate(model, inputs, max_new_tokens=max_new_tokens, alpha=alpha, beta=beta, custom_generate=custom_generate)

    elif method == "inter":

        inputs = process_input(processor, messages, model.device)
        custom_generate = kwargs.get("custom_generate") if kwargs.get("custom_generate") is not None else None
        generate_ids = inter_generate(model, inputs, max_new_tokens=max_new_tokens, custom_generate=custom_generate)

    completion_ids = generate_ids[:, inputs["input_ids"].shape[1]:]

    return completion_ids