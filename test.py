import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, DynamicCache
from baselines.vcd.utils import *

model_checkpoint = "/data/private/models/InternVL3.5-4B-HF"
processor = AutoProcessor.from_pretrained(model_checkpoint)
model = AutoModelForImageTextToText.from_pretrained(
    model_checkpoint, 
    device_map="auto",
    attn_implementation="sdpa",
    dtype=torch.bfloat16
)

R1_SYSTEM_PROMPT = """
    You are an AI assistant that rigorously follows this response protocol:

    1. First, conduct a detailed analysis of the question. Consider different angles, potential solutions, and reason through the problem step-by-step. Enclose this entire thinking process within <think> and </think> tags.

    2. After the thinking section, provide a clear, concise, and direct answer to the user's question. Separate the answer from the think section with a newline.

    Ensure that the thinking process is thorough but remains focused on the query. The final answer should be standalone and not reference the thinking section.
""".strip()

messages = [
    {
        "role": "system",
        "content": [
            {"type": "text", "text": R1_SYSTEM_PROMPT}
        ]
    },
    {
        "role": "user",
        "content": [
            { "type": "image", "url": "image.png" },
            { "type": "text", "text": "What is the text curved on the apple?" }
        ]
    }
]

inputs = processor.apply_chat_template(
    messages, 
    tokenize=True, 
    add_generation_prompt=True, 
    return_dict=True,
    return_tensors="pt",
    padding=True
).to(model.device, dtype=torch.bfloat16)

import time

start = time.time()

default_output_ids = model.generate(**inputs, max_new_tokens=512)
default_outputs = processor.batch_decode(default_output_ids, skip_special_tokens=True)
print(default_outputs[0])

end = time.time()

print(end-start)

start = time.time()

vcd_output_ids = vcd_generate(model, inputs, max_new_tokens=512, custom_generate="./baselines/vcd")
vcd_outputs = processor.batch_decode(vcd_output_ids, skip_special_tokens=True)
print(vcd_outputs[0])

end = time.time()

print(end-start)