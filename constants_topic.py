orig_prompt = (
"Please create 6 different {task_text_type} in the {language} language, separated by the {sep_token} token. "
"The {task_text_type} should be about the topic {label}. "
"The {task_text_type} should be written in the style of {genre}. "
"The {task_text_type} should be of {length} length. "
"Output only the text in {language} and nothing else! Do not number the texts! "
)

orig_prompt_simplified = (
"Please create 6 different {task_text_type} in the {language} language, separated by the {sep_token} token. "
"The {task_text_type} should be about the topic {label}. "
"Output only the text in {language} and nothing else! Do not number the texts! "
)

orig_prompt_simplified_icl = (
"Please create 6 different {task_text_type} in the {language} language, separated by the {sep_token} token."
"The {task_text_type} should be about the topic {label}."
"Output only the text in {language} and nothing else! Do not number the texts!"
"Note that some examples from the dataset look as follows:\nExamples:\n{examples}"
)

orig_task_text_type = "texts on a specific topic"

language_translations = {
    "hebrew": "עברית",
    "slovenian": "slovenščina"
}

task_text_type_by_language = {
    "hebrew": "טקסטים בנושא מסוים",
    "slovenian": "besedila na določeno temo",
}

labels_by_language = { 
    "hebrew": {
        "science/technology": "מדע/טכנולוגיה",
        "travel": "טיולים",
        "politics": "פוליטיקה",
        "sports": "ספורט",
        "health": "בריאות",
        "entertainment": "בידור",
        "geography": "גאוגרפיה",
    },
    "slovenian": {
        "science/technology": "znanost/tehnologija",
        "travel": "potovanja",
        "politics": "politika",
        "sports": "šport",
        "health": "zdravje",
        "entertainment": "zabava",
        "geography": "geografija",
    }
}