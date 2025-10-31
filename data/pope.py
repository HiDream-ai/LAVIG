from datasets import load_dataset


def get_pope_dataset(root, start=0, end=-1):
    split = "test"
    if end == -1:
        split = f"test[{start}:]"
    else:
        split = f"test[{start}:{end}]"
    data = load_dataset(root, split=split)

    return data


def process_pope_sample_messages(samples, think=False):

    R1_SYSTEM_PROMPT = """
    You are an AI assistant that rigorously follows this response protocol:

    1. First, conduct a detailed analysis of the question. Consider different angles, potential solutions, and reason through the problem step-by-step. Enclose this entire thinking process within <think> and </think> tags.

    2. After the thinking section, provide a clear, concise, and direct answer to the user's question. Separate the answer from the think section with a newline.

    Ensure that the thinking process is thorough but remains focused on the query. The final answer should be standalone and not reference the thinking section.
    """.strip()

    think_prompt = {
        "role": "system",
        "content": [
            {"type": "text", "text": R1_SYSTEM_PROMPT}
        ]
    }

    messages = []        

    for id in range(len(samples["question"])):
        message = []
        if think:
            message.append(think_prompt)

        image = samples['image'][id]
        query = samples['question'][id]
        instruction = "Your response should be start with 'Yes' or 'No'. "

        message.append({
            "role": "user",
            "content": [
                { "type": "image", "image": image },
                { "type": "text", "text": query + " " + instruction }
            ]
        })
        
        messages.append(message)

    return messages