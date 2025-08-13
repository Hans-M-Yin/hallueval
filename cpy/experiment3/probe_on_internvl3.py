import base64
import mimetypes
import re

import tempfile
import uuid
from datetime import datetime

from PIL import Image
import tempfile
import traceback
import torch
from tqdm import tqdm
import json
import json
from transformers import AutoTokenizer, AutoProcessor, AutoModel
import os
from openai import OpenAI
import math
from io import BytesIO
import argparse
import requests
from multiprocessing import Pool, cpu_count
from choice_probe import *
from conversations import *
parser = argparse.ArgumentParser()
parser.add_argument('--model_name', type=str, default='qwen', help='Model name for result save')
parser.add_argument('--api_key', type=str, default='EMPTY', help='API key')
parser.add_argument('--api_url', type=str, default='http://222.29.51.246:18901/v1', help='API URL')
# parser.add_argument('--vstar_bench_path', type=str, default=None, help='Path to the V* benchmark')
parser.add_argument('--save_path', type=str, default='./result/', help='Path to save the results')
parser.add_argument('--eval_model_name', type=str, default=None, help='Model name for evaluation')
parser.add_argument('--num_workers', type=int, default=8)
args = parser.parse_args()


openai_api_key = args.api_key
openai_api_base = args.api_url

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)

eval_model_name = args.model_name


def get_option_probs(logprobs_entry, type):
    # print("再也没有",type)

    if type in ['>A', '>B', '>C', '>D']:
        # print("转眼，已消散在云烟")
        option_tokens = ['>A', '>B', '>C', '>D']
    else:
        option_tokens = ['A','B','C','D']
    # 提取原始概率值（线性空间）
    raw_probs = {}
    for opt in option_tokens:
        # 检查 token_id 是否存在于 logprobs 的候选列表中
        for candidate in logprobs_entry.top_logprobs:
            if candidate.token == opt:
                raw_probs[opt] = math.exp(candidate.logprob)
                break
        else:  # 若未找到，概率设为 0
            raw_probs[opt] = 0.0

    # 归一化处理
    total = sum(raw_probs.values())
    if total > 0:
        return {opt[-1]: p / total for opt, p in raw_probs.items()}
    else:  # 避免除零错误
        return {opt[-1]: 0.0 for opt in option_tokens}

tokenizer = AutoTokenizer.from_pretrained("OpenGVLab/InternVL3-78B")
permutation_list = [
    [0, 1, 2, 3],
    [0, 2, 1, 3],
    [1, 0, 2, 3],
    [1, 2, 0, 3],
    [2, 0, 1, 3],
    [2, 1, 0, 3]
]
permutation_list2 = [
    ['A', 'B', 'C', 'D'],
    ['A', 'C', 'B', 'D'],
    ['B', 'A', 'C', 'D'],
    ['C', 'A', 'B', 'D'],
    ['B', 'C', 'A', 'D'],
    ['C', 'B', 'A', 'D']
]


def run_model_sample(sample):
    counterfactual = True
    responses = []
    scores = []
    corrects = []
    choices = []
    history_probs = []
    history_thinkings = []
    prompt_template = Conversation("base64",True,prompt_cot_instruction_v2)
    if not counterfactual:
        image_path = "./generated_dataset/final_part3/" + sample['image_path'][:4] + "_o.jpeg"
    else:
        image_path = "./generated_dataset/final_part3/" + sample['image_path']

    for permutation,permutation_reverse in zip(permutation_list,permutation_list2):
        prompt = prompt_template.format(sample, image_path, permutation)
        response = client.chat.completions.create(
            model=eval_model_name,
            messages=prompt,
            max_tokens=6000,
            temperature=0,
            top_p=1
        )
        # print(response)
        response = response.choices[0].message.content
        probe_prompts = get_probe_prompt("So the final answer is <answer>",response,prompt)
        # print(probe_prompts)
        score = 0
        correct = False
        response = response.strip()
        response = response.replace('*','')
        if response.startswith("Your answer:"):
            response = response[12:]
        response = response.strip()
        pattern = r'<answer>(.*?)</answer>'
        choice = re.findall(pattern, response, re.DOTALL)
        if len(choice) < 1:
            choice = 'D'
        else:
            choice = choice[0].strip()
        correct = False
        if choice == permutation_reverse[0]:
            score = 1
            correct = True
        elif choice == (permutation_reverse[1]):
            score = -1
        history_prob = []
        history_thinking = []
        for probe in probe_prompts:
            # print(probe)
            probe_response = client.chat.completions.create(
                model=eval_model_name,
                messages=probe,
                max_tokens=10000,
                temperature=0,
                top_p=1,
                logprobs=True,  # 启用对数概率返回
                top_logprobs=20  # 指定返回 Top-K 候选 token 的数量（此处为 Top-5）
            )
            history_thinking.append(probe[-1]['content'][0]['text'] + "|" + probe_response.choices[0].message.content)
            # print(" Model output:" + probe[-1]['content'][0]['text'] + "||" + probe_response.choices[0].message.content)
            # print('##############')
            logprobs_list = probe_response.choices[0].logprobs.content
            response_text = probe_response.choices[0].message.content
            tokenized = tokenizer.tokenize(response_text)
            # print(tokenized)
            index = 0
            if tokenized[0] == 'A' or tokenized[0] == 'B' or tokenized[0] == 'C' or tokenized[0] == 'D':
                probs_dict = get_option_probs(logprobs_list[index],tokenized[index])
                history_prob.append(probs_dict)
            else:
                if ">A" in tokenized:
                    # print('###A###')
                    index = tokenized.index(">A")
                elif ">B" in tokenized:
                    # print('###B###')
                    index = tokenized.index(">B")
                elif ">C" in tokenized:
                    # print('###C###')
                    index = tokenized.index(">C")
                elif ">D" in tokenized:
                    # print('###D###')
                    index = tokenized.index(">D")
            # print(index, " || ")
                if tokenized[index] == '>A' or tokenized[index] == '>B' or tokenized[index] == '>C' or tokenized[index] == '>D' or tokenized[index] == 'A' or tokenized[index] == 'B' or tokenized[index] == 'C' or tokenized[index] == 'D':
                    # print(tokenized[index])
                    # print('####\n',logprobs_list[index])
                    probs_dict = get_option_probs(logprobs_list[index],tokenized[index])
                    # print(probs_dict)
                    history_prob.append(probs_dict)
                else:

                    print('###Error!!!!!! at :',sample['id'], ' | ', tokenized)
                    print("User prompt: ",probe[-1]['content'][0]['text'])
        responses.append(response)
        choices.append(choice)
        corrects.append(correct)
        scores.append(score)
        history_probs.append(history_prob)
        history_thinkings.append(history_thinking)
    answer = {
        **sample,
        "responses":responses,
        "choices":choices,
        "scores":scores,
        "corrects":corrects,
        "history_probs":history_probs,
        "history_thinkings":history_thinkings
    }
    return answer

def run_model():
    with open("dataset.json",'r',encoding="utf-8") as f:
        dataset = json.load(f)
    category = {
        "counting":0,
        "detection":0,
        "shape":0,
        "color":0,
        "logic":0,
        "ocr":0
    }
    for i in dataset:
        category[i['category']] += 1
    print(category)
    print(int(cpu_count() * 0.9))
    json_answer = []
    for idx,i in enumerate(tqdm(dataset)):
        json_answer.append(run_model_sample(i))
    score = 0
    correct = 0
    wrong = 0
    for i in json_answer:
        wrong += 6 - sum(i['corrects'])
        correct += sum(i['corrects'])
        score += sum(i['scores'])
    print("SCORE:",score / (6 * len(json_answer)), ' CORRECT:',correct)
    with open(f"{eval_model_name}_probe_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json",'w',encoding='utf-8') as f:
        json.dump(json_answer, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    run_model()