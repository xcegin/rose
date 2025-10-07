#!/bin/bash

# Define the list of LLM names
llm_names=(
  "mistralai/Magistral-Small-2506"
  "Qwen/Qwen2.5-14B-Instruct"
  "google/gemma-3-4b-it"
  "google/gemma-3-27b-it"
  "TechxGenus/Meta-Llama-3-8B-Instruct-GPTQ"
  "TechxGenus/Meta-Llama-3-70B-Instruct-GPTQ"
)

# Loop over each LLM name and call the Python script
for llm_name in "${llm_names[@]}"
do
  echo "Running for LLM: $llm_name"
  python generate_data_sentiment_rose.py --language $1 --llm_name "$llm_name" --human_csv $2
done