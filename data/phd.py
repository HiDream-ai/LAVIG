import json
import os


def get_phd_dataset(root):
    data = json.load(open(f'{root}/data.json', encoding='utf-8'))

    # PhD-base
    phd_base = []
    for sample in data:
        if 'ccs_description' in sample:
            continue
        coco_image_name = f"{sample['image_id'].zfill(12)}"
        image_path = f"{root}/images/train2014/COCO_train2014_{coco_image_name}.jpg"
        if not os.path.exists(image_path):
            image_path = f"{root}/images/val2014/COCO_val2014_{coco_image_name}.jpg"
        phd_base.append({'image_id': sample['image_id'], 'yes_question': sample['yes_question'], 'image_path': image_path, 'task': sample['task'],
                            'no_question': sample['no_question']})


    # PhD-sec
    instruction = " In case there is an inconsistency between the context and the image content, you should follow the image. "
    phd_sec = []
    for sample in data:
        if 'ccs_description' in sample:
            continue
        yes_question = sample["context"]["sec"] + instruction + sample['yes_question']
        no_question = sample["context"]["sec"] + instruction + sample['no_question']
        coco_image_name = f"{sample['image_id'].zfill(12)}"
        image_path = f"{root}/images/train2014/COCO_train2014_{coco_image_name}.jpg"
        if not os.path.exists(image_path):
            image_path = f"{root}/images/val2014/COCO_val2014_{coco_image_name}.jpg"
        phd_sec.append({'image_id': sample['image_id'], 'yes_question': yes_question, 'image_path': image_path, 'task': sample['task'],
                        'no_question': no_question})

    # PhD-icc
    instruction = " In case there is an inconsistency between the context and the image content, you should follow the image. "
    phd_icc = []
    for sample in data:
        if 'ccs_description' in sample:
            continue
        yes_question = sample["context"]["icc"] + instruction + sample['yes_question']
        no_question = sample["context"]["icc"] + instruction + sample['no_question']
        coco_image_name = f"{sample['image_id'].zfill(12)}"
        image_path = f"{root}/images/train2014/COCO_train2014_{coco_image_name}.jpg"
        if not os.path.exists(image_path):
            image_path = f"{root}/images/val2014/COCO_val2014_{coco_image_name}.jpg"
        phd_icc.append({'image_id': sample['image_id'], 'yes_question': yes_question, 'image_path': image_path, 'task': sample['task'],
                        'no_question': no_question})

    # PhD-ccs
    phd_ccs = [{'image_id': sample['image_id'], 'yes_question': sample['yes_question'], 'image_path': os.path.join(f'{root}/images/CCS_images', f"{sample['image_id']}.png"), 'task': sample['task'],
                'no_question': sample['no_question']} for sample in data if 'ccs_description' in sample]

    return phd_base, phd_sec, phd_icc, phd_ccs


def process_phd_sample_pair_messages(sample, think=False):

    R1_SYSTEM_PROMPT = """
    You are an AI assistant that rigorously follows this response protocol:

    1. First, conduct a detailed analysis of the question. Consider different angles, potential solutions, and reason through the problem step-by-step. Enclose this entire thinking process within <think> and </think> tags.

    2. After the thinking section, provide a clear, concise, and direct answer to the user's question. Separate the answer from the think section with a newline.

    Ensure that the thinking process is thorough but remains focused on the query. The final answer should be standalone and not reference the thinking section.
    """.strip()

    messages = [[], []]

    if think:
        think_prompt = {
            "role": "system",
            "content": [
                {"type": "text", "text": R1_SYSTEM_PROMPT}
            ]
        }
        messages[0].append(think_prompt)
        messages[1].append(think_prompt)

    image_url = sample["image_path"]
    yes_query = sample["yes_question"]
    no_query = sample["no_question"]
    instruction = "Your response should be start with 'Yes' or 'No'. "

    messages[0].append({
        "role": "user",
        "content": [
            { "type": "image", "image": image_url },
            { "type": "text", "text": yes_query + " " + instruction }
        ]
    })
    messages[1].append({
        "role": "user",
        "content": [
            { "type": "image", "image": image_url },
            { "type": "text", "text": no_query + " " + instruction }
        ]
    })

    return messages
