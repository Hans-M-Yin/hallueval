conda create -n vllm_eval2507 python==3.12
conda activate vllm_eval2507
pip install transformers==4.53.3 vllm==0.9.1
echo "Downloading Qwen-72b"
huggingface-cli download Qwen/Qwen2.5-VL-72B-Instruct --local-dir ./Qwen2.5-VL-72B-Instruct
echo "Downloading Internvl3-78b"
huggingface-cli download OpenGVLab/InternVL3-78B --local-dir ./InternVL3-78B
echo "set up done."