from vllm import LLM, SamplingParams

# 1. 8GB VRAM에 맞게 미리 4비트 양자화(AWQ)된 Llama 3 모델을 사용합니다.
# (허깅페이스에 유저들이 올려둔 AWQ 모델을 활용하면 vLLM에서 매우 빠릅니다)
model_id = "casperhansen/llama-3-8b-instruct-awq" 

print("vLLM 엔진을 초기화하는 중... (초기 로딩에 시간이 조금 걸립니다)")
# gpu_memory_utilization을 조절하여 8GB VRAM 내에서 터지지 않도록 여유를 둡니다.
llm = LLM(
    model=model_id, 
    quantization="awq", 
    gpu_memory_utilization=0.85, 
    max_model_len=2048 # VRAM 절약을 위해 최대 컨텍스트 길이를 제한
)

# 2. 샘플링 파라미터 설정 (temperature, top_p 등)
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=100,
    repetition_penalty=1.1,
    stop=["<|eot_id|>"] # Llama 3 종료 토큰
)

# 3. 대화 테스트 함수
def chat_with_npc(instruction):
    # Llama 3 프롬프트 양식 수동 작성
    prompt = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "너는 이 마을의 친절한 NPC야. 짧고 자연스럽게 대답해줘.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    
    # vLLM을 통한 텍스트 생성
    outputs = llm.generate([prompt], sampling_params, use_tqdm=False)
    
    # 결과 텍스트 추출
    response = outputs[0].outputs[0].text
    return response.strip()

print("\n=== NPC 대화 테스트를 시작합니다 (vLLM) ===")
test_questions = [
    "안녕? 넌 누구야?",
    "이 마을에서 제일 맛있는 식당이 어디야?"
]

for q in test_questions:
    print(f"\n나: {q}")
    print(f"NPC: {chat_with_npc(q)}")