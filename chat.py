import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# 1. 기본 모델 및 설정
base_model_id = "microsoft/phi-2"
adapter_model_id = "./phi-2_npc_talk" # 우리가 방금 훈련시켜 저장한 폴더 경로

# 4060 VRAM(8GB)에 맞게 4비트 양자화로 불러오기
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

print("기본 모델과 토크나이저를 불러오는 중...")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id, 
    quantization_config=bnb_config, 
    device_map={"": 0},
    low_cpu_mem_usage=True
)

# 2. 훈련된 NPC 어댑터(LoRA) 씌우기
print("NPC 말투(어댑터)를 장착하는 중...")
model = PeftModel.from_pretrained(base_model, adapter_model_id)
model.eval()

# 3. 대화 테스트 함수
def chat_with_npc(instruction):
    # 훈련할 때 썼던 양식과 똑같이 맞춰줍니다.
    prompt = f"사용자: {instruction}\nNPC:"
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")

    '''
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,        # 말이 끊기지 않도록 길이를 여유 있게 늘림
            do_sample=True,            # 🔥 랜덤 샘플링 켜기 (temperature 경고 해결!)
            temperature=0.7,           # 대답의 창의성 조절 (0.1 ~ 1.0)
            top_p=0.9,                 # 너무 엉뚱한(확률이 낮은) 단어는 사전 차단
            repetition_penalty=1.2,    # 🔥 같은 단어 반복 방지 (아무말 대잔치 억제)
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id # 문장이 끝나면 스스로 멈추도록 강제
        )
    '''

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7, 
            pad_token_id=tokenizer.eos_token_id
        )

    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    final_answer = response.replace(prompt, "").strip()
    return final_answer

'''
def chat_with_npc(instruction):
    # 훈련할 때 사용했던 jsonl 파일과 똑같은 양식으로 질문을 포장해야 합니다.
    prompt = f"Instruct: {instruction}\nOutput:"
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,      # NPC가 최대 생성할 단어 수
            temperature=0.7,         # 1.0에 가까울수록 창의적(랜덤), 0에 가까울수록 일관된 답변
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 프롬프트 부분을 잘라내고 순수 대답만 출력
    final_answer = response.replace(prompt, "").strip()
    return final_answer

'''

print("\n=== NPC 대화 테스트를 시작합니다 ===")
# 여기에 훈련 데이터에 있었을 법한 질문이나, 새로운 질문을 던져보세요!
test_questions = [
    "안녕? 넌 누구야?",
    "이 마을에서 제일 맛있는 식당이 어디야?"
]

for q in test_questions:
    print(f"\n나: {q}")
    print(f"NPC: {chat_with_npc(q)}")