import os
import argparse
import csv
import re
from itertools import product
from vllm import LLM, SamplingParams
import constants_intent

sep_token = "---"

parser = argparse.ArgumentParser(description="LLM collection for topic data.")
parser.add_argument("--language", type=str)
parser.add_argument("--llm_name", type=str)
args = parser.parse_args()

language = args.language

llm_name = args.llm_name
llm_dir = llm_name.split('/')[-1]

task_text_type = constants_intent.orig_task_text_type

prompt_template = constants_intent.orig_prompt_simplified

# === Configuration ===
lengths_translated = constants_intent.lengths_by_language['thai']
styles_translated = constants_intent.styles_by_language['thai']

MIN_CHAR_LENGTH = 15  # ← Enforce minimum sample length

output_dir = f"generated_data_intent_{language.lower()}_simple/{language.lower()}_intent_samples_{llm_dir}"
os.makedirs(output_dir, exist_ok=True)

# === Initialize LLM ===
if "mistral" in llm_name: 
    llm = LLM(model=llm_name, tensor_parallel_size=1, max_model_len=4096, tokenizer_mode="mistral", load_format="mistral", config_format="mistral")
else:
    llm = LLM(model=llm_name, tensor_parallel_size=1, max_model_len=4096)

sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=4096,
    repetition_penalty=1.2,
)

# === Prompt Builder ===
def build_prompt_simple(task_text_type, language, label):
    return prompt_template.format(
        task_text_type=task_text_type,
        language=language,
        label=label,
        sep_token=sep_token,
    )

# === Cleaning: Numbering and short line removal ===
def clean_sample(line):
    line = line.strip()
    line = re.sub(r"^\s*\d+[\.\)\-:]?\s*", "", line)
    # Remove patterns like **Text 3:** (case-insensitive)
    line = re.sub(r"\*\*Text\s*\d+:\*\*", "", line, flags=re.IGNORECASE)
    # Remove patterns like **4**
    line = re.sub(r"\*\*\d+\*\*", "", line)
    # Remove any remaining asterisks
    line = line.replace("*", "").strip()

    if "sentence" in line:
        return None
    
    return line if len(line) >= MIN_CHAR_LENGTH else None

def clean_samples_azerbaijani(text):
    lines = text.split('\n')[1:] # this is the only consistent thing on that

    cleaned = [clean_sample(line[2:]) for line in lines if line.strip()]
    cleaned = [line for line in cleaned if line]  # Remove None entries
    return cleaned

# === Generation Loop for All Combinations ===
for label in constants_intent.orig_labels:
    all_samples = set()
    needed = 100

    # print(f"\n▶ Generating for: {style}, {application}, {label}, {length}")
    print(f"\n▶ Generating for: {label}")
    prompt = build_prompt_simple(task_text_type, language, constants_intent.labels_desc_by_language_orig[label])
    print(messages + [{"role": "user", "content": prompt}])
    while len(all_samples) < 100:
        outputs =  llm.chat(messages + [{"role": "user", "content": prompt}], sampling_params=sampling_params)
        text = outputs[0].outputs[0].text.strip()

        # Skip first line, clean and 
        if language == 'azerbaijani' and sep_token not in text: # azerbaijania for some reason completely ignores the sep_token instruction, idk why
            cleaned = clean_samples_azerbaijani(text)
        else:
            lines = text.split(sep_token)[1:]
            cleaned = [clean_sample(line) for line in lines if line.strip()]
            cleaned = [line for line in cleaned if line]  # Remove None entries

        #print(text)
        #print(cleaned)

        before = len(all_samples)
        all_samples.update(cleaned)
        after = len(all_samples)

        print(f"   ⤷ Added {after - before} valid samples (total: {after})")
        needed = 100 - len(all_samples)

    # === Save to CSV ===
    filename = f"{label.lower().replace('/', '-')}.csv"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        for sample in list(all_samples)[:100]:
            writer.writerow([sample, label])

    print(f"✅ Saved to {filepath}")