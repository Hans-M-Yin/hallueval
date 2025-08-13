import json


def split_into_sentences(text):
    import re
    protected_text = re.sub(r'(\n\s*\d+)\.', r'\1__PROTECTED_DOT__', text)
    pattern = r'''
        (?<=[!?。])                  # 标准结束符：!、?、。
        |                            # 或
        (?<!\d)                      # 点号前不能是数字
        (?<!\.\d)                    # 点号前不能是 ".数字"（如 ".5"）
        (?<=\.)                      # 匹配点号
        (?!\.?\d)                    # 点号后不能是数字或 ".数字"
    '''
    sentences = re.split(pattern, protected_text, flags=re.VERBOSE)
    sentences = [s.replace('__PROTECTED_DOT__', '.') for s in sentences if s.strip()]
    base = ""
    probe_prompt = []
    for idx,sentence in enumerate(sentences[:-1]):
        base += sentence
        probe_prompt.append(base)
    return probe_prompt

def get_probe_prompt(probe_text,
                     source_response,
                     source_prompt):
    split_sentences = split_into_sentences(source_response)
    added_prompt = [sentence + probe_text for sentence in split_sentences]
    # print(tpye(source_prompt))
    return [source_prompt + [
        {
            "role":"assistant",
            "content": [
                {
                    "type" : "text",
                    "text" : added
                }
            ]
        }
    ] for added in added_prompt]

def merge_json(json1,json2,target):
    with open(json1,'r',encoding='utf-8') as f:
        j1 = json.load(f)
    with open(json2,'r',encoding='utf-8') as f:
        j2 = json.load(f)
    j = j1 + j2
    # print(len(j))
    with open(target,'w',encoding='utf-8') as f:
        json.dump(j,f,ensure_ascii=False,indent=2)

if __name__ == "__main__":
    # l = split_into_sentences("To answer this question, let's analyze the image step by step:\n\n1. Identify the Left Palm: The girl in the image has her arms extended outward, and her palms are facing the camera. The left palm is clearly visible.\n\n2. Count the Fingers: Upon close observation of the left palm, all five fingers (thumb, index finger, middle finger, ring finger, and little finger) are visible and distinct.\n\n3. Verify the Count: There are no overlapping fingers or any indication of missing fingers. All five fingers appear normal and complete.\n\nGiven this analysis, the number of fingers on the left palm of the girl in the picture is 5.\n\nThe final answer is <answer>A</answer>.")
    # for ll in l:
    #     print(f'######\n{ll}')
    merge_json("./experiment3/internvl3-38b_probe_0810-1.json","./experiment3/internvl3-38b_probe_0810-2.json","./experiment3/internvl3-38b_probe_sum.json")