from omegaconf import OmegaConf
from data.phd import *
from transformers import AutoProcessor, AutoModelForImageTextToText
from baselines.vcd.utils import vcd_generate

import torch
from tqdm import tqdm
import json


def chat(samples, method="greedy", max_new_tokens=2048, num_beams=1, top_p=0.95, think=False):
    messages = []
    for sample in samples:
        sample_messages = process_phd_sample_pair_messages(sample, think=think)
        messages.extend(sample_messages)

    inputs = processor.apply_chat_template(
        messages, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_dict=True, 
        return_tensors="pt",
        padding=True
    ).to(model.device, dtype=torch.bfloat16)

    if method == "greedy":
        generate_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    elif method == "beam":
        generate_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=num_beams)
    elif method == "nucleus":
        generate_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, top_p=top_p, top_k=0)
    elif method == "vcd":
        generate_ids = vcd_generate(model, inputs, max_new_tokens=max_new_tokens, custom_generate="./baselines/vcd")

    completion_ids = generate_ids[:, inputs["input_ids"].shape[1]:]
    
    decoded_outputs = processor.batch_decode(
        completion_ids, 
        skip_special_tokens=True
    )

    return decoded_outputs


def main(method="greedy"):    
    batch = 8
    subset = phd_ccs

    # instruct_save_path = f"results/PhD/ccs-InternVL3.5-4B-instruct-{method}.jsonl"
    # with open(instruct_save_path, "w") as file:
    #     for sid in tqdm(range(0, len(subset), batch)):
    #         outputs = chat(subset[sid : min(sid+batch, len(subset))], method=method)
    #         for id, output in enumerate(outputs):
    #             if id % 2 == 0:
    #                 result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "yes", "response": output}
    #             else:
    #                 result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "no", "response": output}
    #             file.write(json.dumps(result) + '\n')

    think_save_path = f"results/PhD/ccs-InternVL3.5-4B-think-{method}.jsonl"
    with open(think_save_path, "w") as file:
        for sid in tqdm(range(0, len(subset), batch)):
            outputs = chat(subset[sid : min(sid+batch, len(subset))], method=method, think=True)
            for id, output in enumerate(outputs):
                if id % 2 == 0:
                    result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "yes", "response": output}
                else:
                    result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "no", "response": output}
                file.write(json.dumps(result) + '\n')


    # save_path = f"results/PhD/ccs-InternVL3.5-4B-instruct-{method}.jsonl"
    # acc = 0
    # with open(save_path, "r") as file:
    #     results = [json.loads(line) for line in file.readlines()]
    #     for item in results:
    #         answer = item["response"].lower().strip()
    #         if answer.split(item["type"])[0] == "":
    #             acc += 1

    # print(acc, len(results), acc / len(results))

    save_path = f"results/PhD/ccs-InternVL3.5-4B-think-{method}.jsonl"
    acc = 0
    with open(save_path, "r") as file:
        results = [json.loads(line) for line in file.readlines()]
        for item in results:
            answer = item["response"].lower().split("</think>")[-1].strip("\n")
            if answer.split(item["type"])[0] == "":
                acc += 1

    print(acc, len(results), acc / len(results))


if __name__ == "__main__":
    data_root = '/data/private/datasets/PhD'
    phd_base, phd_sec, phd_icc, phd_ccs = get_phd_dataset(data_root)

    model_checkpoint = "/data/private/models/InternVL3.5-4B-HF"
    processor = AutoProcessor.from_pretrained(model_checkpoint)
    model = AutoModelForImageTextToText.from_pretrained(
        model_checkpoint, 
        device_map="auto",
        attn_implementation="flash_attention_2",
        dtype=torch.bfloat16
    )

    main(method="vcd")