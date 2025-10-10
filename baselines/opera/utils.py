def opera_generate(model, inputs, max_new_tokens=50, custom_generate=None):
    inputs_cd = inputs.copy()

    default_output_ids = model.generate(
        inputs=inputs, 
        inputs_cd=inputs_cd,
        max_new_tokens=max_new_tokens,
        custom_generate=custom_generate,
    )

    return default_output_ids