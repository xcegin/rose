orig_prompt = (
"Please create 6 different {task_text_type} in the {language} language, separated by the {sep_token} token."
"The {task_text_type} should be about the topic {label}."
"The {task_text_type} should be of {length} length."
"The {task_text_type} should have the {style} style."
"Output only the text in {language} and nothing else! Do not number the texts!"
)

orig_prompt_simplified = (
"Please create 6 different {task_text_type} in the {language} language, separated by the {sep_token} token."
"The {task_text_type} should be about the topic {label}."
"Output only the text in {language} and nothing else! Do not number the texts!"
)

orig_prompt_simplified_icl = (
"Please create 6 different {task_text_type} in the {language} language, separated by the {sep_token} token."
"The {task_text_type} should be about the intent {label}."
"Note that some examples from the dataset look as follows:\nExamples:\n{examples}"
"Output only the text in {language} and nothing else! Do not number the texts!"
)


orig_task_text_type = "texts with a specific intent"

labels_desc_by_language_orig = {
    "alarm_query": "Ask if there is an alarm set for a specific day or time",
    "audio_volume_down": "Request to lower the volume",
    "calendar_remove": "Request to delete an event from the calendar",
    "cooking_recipe": "Request a cooking recipe",
    "datetime_convert": "Request to convert a date or time to another format",
    "email_sendemail": "Request to send (or not send) an email",
    "play_audiobook": "Request to play an audiobook",
    "recommendation_movies": "Ask for movie recommendations",
    "transport_ticket": "Request to buy or book a travel ticket",
    "weather_query": "Ask about the weather",
}

orig_labels = [
    "alarm_query",
    "audio_volume_down",
    "calendar_remove",
    "cooking_recipe",
    "datetime_convert",
    "email_sendemail",
    "play_audiobook",
    "recommendation_movies",
    "transport_ticket",
    "weather_query",
]