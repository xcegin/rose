import pandas as pd
import re
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from joblib import dump, load
from sklearn import tree
import numpy as np
import itertools
import pickle

from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from datasets import load_dataset

from datasets import Dataset, DatasetDict

import argparse
from transformers import enable_full_determinism

from transformers import AutoTokenizer
from torch.utils.data import DataLoader

from transformers import RobertaForSequenceClassification, AutoModelForSequenceClassification
from transformers import TrainingArguments
from transformers import Trainer
import numpy as np
import logging
import argparse
import evaluate
import datasets
import random
import os
import shutil
import torch
import tqdm
from glob import glob

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

parser = argparse.ArgumentParser(description='Run adversarial training with pre-generated LLM data.')
parser.add_argument('--no_epochs', type=int, const=50, default=50, nargs='?',
                    help='No. epochs for each training.')
parser.add_argument('--seed', type=int, const=0, default=0, nargs='?',
                    help='Seed to be used for shuffling.')
parser.add_argument('--batch_size', type=int, const=32, default=32, nargs='?',
                    help='Traing batch size.')
parser.add_argument('--batch_size_eval', type=int, const=256, default=256, nargs='?',
                    help='Eval batch size.')
parser.add_argument('--data_load_dir', type=str,
                    help='From which dir should the training data be loaded from.')
parser.add_argument('--data_test_dir', type=str,
                    help='From which dir should the test data be loaded from - the root of the generated data dir.')
parser.add_argument('--orig_data_csv', type=str,
                    help='The csv file with original human data.')
parser.add_argument('--results_dir', type=str,
                    help='Directory where result csvs are saved to.')
parser.add_argument('--repeat', type=int, const=10, default=10, nargs='?',
                    help='How many times should the process be repeated.')
parser.add_argument('--base_model_type', type=str,
                    help='Specify what kind of mode to use.')

args = parser.parse_args()

data_load_dir = args.data_load_dir

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(args.base_model_type)
random.seed(args.seed)

def prepare_data(df):
    dataset = Dataset.from_pandas(df[['text', 'label']])
    textos = [str(text) for text in dataset["text"]]
    tokenized_datasets = tokenizer(textos, padding=True, return_tensors='pt', truncation=True, max_length=128, add_special_tokens=True)
    tokenized_datasets['label'] = dataset['label']
    tokenized_datasets['text'] = dataset['text']
    ds = Dataset.from_dict(tokenized_datasets).with_format("torch")
    return ds

def use_only_merged_dfs(data_dir):
    csv_files = []
    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.csv'):
                file_path = os.path.join(root, file)
                if 'merged_output' in file_path:  # Only include these
                    csv_files.append(file_path)
    return csv_files

def find_global_min_label_count(base_dir):
    global_min = None  # Will hold the smallest group size across all files

    for root, _, files in os.walk(base_dir):
        for file in files:
            if file.lower().endswith(".csv"):
                file_path = os.path.join(root, file)
                if 'merged_output' not in file_path:
                    continue
                try:
                    df = pd.read_csv(file_path)
                    
                    # Ensure 'label' column exists
                    if 'label' not in df.columns:
                        print(f"Skipping {file_path}: no 'label' column.")
                        continue
                    
                    counts = df.groupby('label').size()
                    file_min = counts.min()
                    
                    print(f"{file_path} - min label count: {file_min}")
                    
                    # Update global minimum
                    if global_min is None or file_min < global_min:
                        global_min = file_min

                except Exception as e:
                    print(f"Error processing {file_path}: {e}")
    
    return global_min

def balanced_sample(df, sample_size, seed):
    """
    Randomly samples `sample_size` rows for each unique value in label
    using a fixed random seed for reproducibility.
    """
    return (
        df.groupby('label', group_keys=False)
          .sample(n=sample_size, random_state=seed)
    )
    
def eval_loop(model, ds, eval_batch_size):
    model.eval().to(device)
    test_loader = DataLoader(ds, batch_size=eval_batch_size, shuffle=False)
    all_preds = []
    all_corrs = []
    
    total_batches = len(test_loader)
    #pbar = tqdm.tqdm(total=total_batches)
    with torch.no_grad():
        total_correct = 0
        for idx, batch in enumerate(test_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            #print(batch['label'])
            labels = batch['label'].to(device)
            # txts = list(batch['text'])

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)

            _, predicted = torch.max(outputs[1], 1)
            all_preds.extend(predicted)
            all_corrs.extend(labels)
            
            correct = (predicted == labels).sum().item()
            total_correct+=correct
            #pbar.update(1)
            
    #pbar.close()
    return all_preds, all_corrs

def train_loop(model, ds, BATCH_SIZE=16, NUM_EPOCHS=1):
    train_loader = DataLoader(ds['train'], batch_size=BATCH_SIZE, shuffle=True)
    #test_loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
    model.to(device)
    
    optim = torch.optim.AdamW(model.parameters(), lr=2e-5)
    total_batches = len(train_loader)
    #pbar = tqdm.tqdm(total=total_batches)
    
    for epoch in range(NUM_EPOCHS):
        total_loss = 0

        model.train()
        for batch in train_loader:
            optim.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs[0]
            loss.backward()
            optim.step()

            total_loss += loss.item()
            #pbar.update(1)
            
        if epoch % 10  == 0 and epoch != 0:
            logging.info("LOSS: " + str(total_loss/len(train_loader)))
        #pbar.close()        
    return model
    
def run_eval_and_log_results(model, csv_path, min_label_count=0):
    llm_name = csv_path.split('/')[-3].split('_')[-1]
    length = csv_path.split('/')[-1].split('_')[-1]
    style = csv_path.split('/')[-1].split('_')[0]
    #print(f"{csv_path} {llm_name} {length} {style}")

    df_test = pd.read_csv(csv_path).drop_duplicates().dropna()

    if min_label_count > 0:
        df_test = balanced_sample(df_test, min_label_count, random_state)
        
    ds_test = prepare_data(df_test)

    preds, corrs = eval_loop(model, ds_test, args.batch_size_eval)
    preds = [x.item() for x in preds]
    corrs = [x.item() for x in corrs]
    res = f1_score(corrs, preds, average='macro')

    return llm_name, length, style, res

def run_eval_and_log_results_orig(model, df):
    ds_test = prepare_data(df)

    preds, corrs = eval_loop(model, ds_test, args.batch_size_eval)
    preds = [x.item() for x in preds]
    corrs = [x.item() for x in corrs]
    res = f1_score(corrs, preds, average='macro')
    return 'orig', 'orig', 'orig', res

repeats = args.repeat
print(f'Repeats {repeats}')
for rep_eat in range(repeats):
    print(f'Running repeat {rep_eat}')
    random_state = args.seed
    # Find all CSV files to train on
    all_train_csvs = use_only_merged_dfs(data_load_dir)
    all_train_csvs = [f for f in all_train_csvs if 'ipynb' not in f]
    #print(all_train_csvs)
    
    all_test_csvs = use_only_merged_dfs(args.data_test_dir)
    all_test_csvs = [f for f in all_test_csvs if 'ipynb' not in f]
    #print(all_test_csvs)
    
    orig_test_path = args.orig_data_csv
    df_test_orig = pd.read_csv(orig_test_path).drop_duplicates().dropna()
    
    min_label_count = find_global_min_label_count(data_load_dir)
    
    print(f"Downsized to {min_label_count}")
    
    for train_csv in all_train_csvs:
        df_train = pd.read_csv(train_csv).drop_duplicates().dropna()
    
        df_train = balanced_sample(df_train, min_label_count, random_state)
    
        ds_train = prepare_data(df_train)
        ds_dct = datasets.DatasetDict({"train":ds_train,"test":ds_train})
        
        model = AutoModelForSequenceClassification.from_pretrained(args.base_model_type, num_labels=len(set(df_train['label'])), classifier_dropout= 0.2)
        
        model = train_loop(model, ds_dct, BATCH_SIZE=args.batch_size, NUM_EPOCHS=args.no_epochs)
    
        logging.info('Running evaluation on all data.')
    
        dct_res = {'llm_name': [], 'res': [], 'seed': []}
        
        llm_name, length, style, res = run_eval_and_log_results_orig(model, df_test_orig)
        dct_res['llm_name'].append(llm_name)
        dct_res['res'].append(res)
        dct_res['seed'].append(random_state)
        
        for test_csv in all_test_csvs:
            if test_csv == train_csv:
                continue
            llm_name, length, style, res = run_eval_and_log_results(model, test_csv, min_label_count)
            dct_res['llm_name'].append(llm_name)
            dct_res['res'].append(res)
            dct_res['seed'].append(random_state)
    
        # Extract the middle part (the directory between the root and the file)
        middle_part = train_csv.split('/')[1]
        
        # Split by underscore and get the last part
        last_part = middle_part.split('_')[-1]
        res_dir_path = args.results_dir + '/{}'
        res_dir_path = res_dir_path.format(last_part)
        os.makedirs(res_dir_path, exist_ok=True)
    
        res_name = '{}/{}'.format(res_dir_path, 'simple.csv')
        print(res_name)
        res_df = pd.DataFrame.from_dict(dct_res)
        # Check if file exists
        if not os.path.exists(res_name):
            # File doesn't exist: write with header
            res_df.to_csv(res_name, index=False)
        else:
            # File exists: append without header
            res_df.to_csv(res_name, mode='a', header=False, index=False)
