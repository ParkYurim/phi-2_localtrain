import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# 1. 기본 모델 및 설정 (Llama 3 8B Instruct 사용)
base_model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
adapter_model_id = "./llama3_npc_talk" # Llama 3로 훈련시킨 LoRA 폴더 경로 (가정)

# RTX 4060 (8GB)를 위한 4비트 양자화 필수
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

print("Llama 3 기본 모델과 토크나이저를 불러오는 중...")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
# Llama 3는 pad_token이 명시되어 있지 않아 eos_token으로 대체합니다.
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id, 
    quantization_config=bnb_config, 
    device_map="auto", # auto로 설정하면 알아서 GPU로 할당합니다.
    low_cpu_mem_usage=True
)

# 2. 훈련된 NPC 어댑터(LoRA) 씌우기
print("NPC 말투(어댑터)를 장착하는 중...")
model = PeftModel.from_pretrained(base_model, adapter_model_id)
model.eval()

# 3. 대화 테스트 함수 (Llama 3 템플릿 적용)
def chat_with_npc(instruction):
    # Llama 3의 공식 Chat Template을 사용하여 프롬프트를 구성합니다.
    messages = [
        {"role": "system", "content": "너는 이 마을의 친절한 NPC야. 짧고 자연스럽게 대답해줘."},
        {"role": "user", "content": instruction}
    ]
    
    # 토크나이저가 알아서 Llama 3 양식(<|begin_of_text|> 등)으로 변환해 줍니다.
    prompt = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True # AI의 답변을 기다리는 상태로 끝맺음
    )
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.7, 
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.convert_tokens_to_ids("<|eot_id|>") # Llama 3의 대화 종료 토큰
        )
    
    # 입력된 프롬프트 길이를 계산하여, 새로 생성된 답변(NPC 대답)만 잘라냅니다.
    input_length = inputs['input_ids'].shape[1]
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    return response.strip()

print("\n=== NPC 대화 테스트를 시작합니다 ===")
test_questions = [
    "안녕? 넌 누구야?",
    "이 마을에서 제일 맛있는 식당이 어디야?"
]

for q in test_questions:
    print(f"\n나: {q}")
    print(f"NPC: {chat_with_npc(q)}")