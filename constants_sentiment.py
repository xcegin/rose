orig_prompt = (
"Please create 6 different {task_text_type} in the {language} language, separated by the {sep_token} token."
"The {task_text_type} should be about the topic {label}."
"The {task_text_type} should be of {length} length."
"The {task_text_type} should have the {style} style."
"Output only the text in {language} and nothing else! Do not number the texts!"
)

orig_prompt_simplified = (
"Please create 6 different {task_text_type} in the {language} language, separated by the {sep_token} token."
"The {task_text_type} should have {label} sentiment."
"Output only the text in {language} and nothing else! Do not number the texts!"
)

orig_prompt_simplified_icl = (
"Please create 6 different {task_text_type} in the {language} language, separated by the {sep_token} token."
"The {task_text_type} should be about the sentiment {label}."
"Output only the text in {language} and nothing else! Do not number the texts!"
"Note that some examples from the dataset look as follows:\nExamples:\n{examples}"
)

orig_task_text_type = "texts with a specific sentiment"

orig_labels = [
    "positive",
    "negative"
]