import argparse
import os
import csv
import random
import re
import sys
from os.path import abspath, basename, dirname, isfile
from pathlib import Path
import constant_llm_revision

import pandas as pd
import torch
from vllm import LLM, SamplingParams

import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


parser = argparse.ArgumentParser(description='Run LLM revision.')
parser.add_argument('--data_load_dir', type=str,
                    help='From which dir should the training data be loaded from.')
parser.add_argument('--data_save_dir', type=str,
                    help='To which dir should the training data be saved.')
parser.add_argument('--task', type=str,
                    help='What task is the data from.')
parser.add_argument('--language', type=str,
                    help='language of the data.')

args = parser.parse_args()

language = args.language
data_save_dir = args.data_save_dir
data_load_dir = args.data_load_dir
task = args.task

model_dct = {"Magistral":"mistralai/Magistral-Small-2506",
  "Qwen":"Qwen/Qwen2.5-14B-Instruct",
  "gemma-3-4b":"google/gemma-3-4b-it",
  "gemma-3-27b":"google/gemma-3-27b-it",
  "Meta-Llama-3-8B":"TechxGenus/Meta-Llama-3-8B-Instruct-GPTQ",
  "Meta-Llama-3-70B":"TechxGenus/Meta-Llama-3-70B-Instruct-GPTQ"}

# === Initialize LLM ===
vllm_model = LLM(model="TechxGenus/Meta-Llama-3-70B-Instruct-GPTQ", tensor_parallel_size=1, max_model_len=8128)

str_system_prompt = "You are an excellent classifier and can reason whether a given sample in {language} belongs to the class {label} or not."

str_message_prompt = "Decide whether the following example belongs to the class {label} which means: {label_desc} Answer yes if it belongs and represents a good sample (grammatically correct and complete) and no if it does not. Answer no if the example is not in {language}. Explain your answer in a concise way after generating yes or no. Input: {sample} Answer:"

# === Prompt Builder ===
def build_prompt_message(sample, label, task, language):
    label_desc = constant_llm_revision.task_to_label_dsc_dct[task][label]
    return str_message_prompt.format(
        label_desc=label_desc,
        language=language,
        label=label,
        sample=sample)

def build_prompt_system(label, language):
    return str_system_prompt.format(
        language=language,
        label=label)

def self_check(
    system_msg,
    content_msg,
    vllm_model,
    max_new_tokens=64,
):
    messages = [
        {
            "role": "system",
            "content": system_msg,
        },
        {
            "role": "user",
            "content": content_msg,
        },
    ]
    #print(messages)

    self_check_sampling_params = SamplingParams(
        temperature=0.4,
        top_p=0.9,
        repetition_penalty=1.2,
        max_tokens=max_new_tokens,
    )
    decoded_outputs = vllm_model.chat(messages, self_check_sampling_params)
    decoded = decoded_outputs[0].outputs[0].text  # use single prompt!

    if "yes" in decoded.lower():
        return (True, decoded)
    else:
        return (False, decoded)

for dirpath, _, filenames in os.walk(data_load_dir):
    print(dirpath)
    # if 'Magistral' in dirpath:
    #     if 'Qwen' in dirpath:
    #         continue
    for filename in filenames:
        if filename.endswith('.csv') and 'merged_output' not in filename:
            input_path = os.path.join(dirpath, filename)
            output_path = os.path.join(dirpath, filename[:-4] + '_revised.csv')
            output_path = os.path.join(data_save_dir, '/'.join(output_path.split('/')[1:]))

            if os.path.isfile(output_path) or 'merged_output' in output_path:
                print(f"Skipping path: {output_path} or invalid")
                continue
            print(f"Checking {output_path}")

            with open(input_path, newline='', encoding='utf-8') as infile:
                reader = csv.DictReader(infile)
                if not reader.fieldnames:
                    continue  # Skip if no header

                fieldnames = reader.fieldnames + ['passed_revision']
                rows = []

                for row in reader:
                    system_msg = build_prompt_system(row['label'], language)
                    # To deal with overflowing
                    trimmed_text_if_needed = row['text'] if len(row['text']) < 1000 else row['text'][:1000].rstrip()
                    content_msg = build_prompt_message(trimmed_text_if_needed, row['label'], task, language)
                    passed, _ = self_check(system_msg, content_msg, vllm_model)
                    row['passed_revision'] = str(passed)
                    rows.append(row)
                    
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, 'w', newline='', encoding='utf-8') as outfile:
                writer = csv.DictWriter(outfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

