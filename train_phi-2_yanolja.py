import torch
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig, 
    TrainingArguments, 
    Trainer, 
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset

import transformers
transformers.utils.logging.set_verbosity_info()

import os
import glob

# 1. 모델 및 토크나이저 설정
model_id = "yanolja/EEVE-Korean-2.8B-v1.0"
output_name = "phi-2_yanolja_model"

# RTX 4060을 위한 4비트 양자화 설정
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    quantization_config=bnb_config, 
    device_map={"": 0},
    # trust_remote_code=True
)

# 2. LoRA 설정 (VRAM 절약의 핵심)
model = prepare_model_for_kbit_training(model)
config = LoraConfig(
    r=16, 
    lora_alpha=32, 
    target_modules=["q_proj", "k_proj", "v_proj", "dense"], # Phi-2의 핵심 레이어
    lora_dropout=0.05, 
    bias="none", 
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, config)

# 3. 데이터셋 로드
# jsonl 파일 형식: {"instruction": "...", "output": "..."}
dataset = load_dataset('json', data_files='npc-conversation.jsonl', split='train')


'''
def formatting_func(example):
    text = f"Instruct: {example['instruction']}\nOutput: {example['output']}"
    return tokenizer(text, truncation=True, max_length=512, padding="max_length")

'''
def formatting_func(example):
    # Instruct와 Output 대신, 명확한 한국어 역할을 부여합니다.
    text = f"사용자: {example['instruction']}\nNPC: {example['output']}"
    return tokenizer(text, truncation=True, max_length=512, padding="max_length")


tokenized_dataset = dataset.map(formatting_func)

# 4. 훈련 인자 설정
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=1, # 4060 메모리 고려
    gradient_accumulation_steps=4, 
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    max_steps=100, # 데이터 양에 따라 조절
    save_strategy="steps",   # "no"에서 "steps"로 변경
    save_steps=50,          # 50걸음마다 저장 (비상시 대비)
    optim="paged_adamw_8bit",
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False}
)

# 5. 훈련 시작
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
)

checkpoints = glob.glob(os.path.join("./results", "checkpoint-*"))

if len(checkpoints) > 0:
    print("저장된 체크포인트를 발견했습니다. 이어서 학습합니다!")
    trainer.train(resume_from_checkpoint=True)
else:
    print("체크포인트가 없습니다. 처음부터 새롭게 학습을 시작합니다!")
    trainer.train() # resume_from_checkpoint 없이 실행

# 6. 최종 모델(Adapter) 저장
model.save_pretrained(output_name)
print(f"훈련 완료! 모델이 {output_name} 폴더에 저장되었습니다.")