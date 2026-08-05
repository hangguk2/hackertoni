import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    VisionEncoderDecoderModel,
)

MODEL_NAME = "team-lucid/trocr-small-korean"

# 모델, 이미지 전처리기, 디코딩용 토크나이저
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
image_processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model.eval()

# 손글씨 이미지 불러오기
image = Image.open(r"C:\Users\hyechan\Desktop\개인프로젝트\손글씨 인식 프로그램\스크린샷 2025-04-04 214803.png").convert("RGB")

# 이미지를 모델 입력 형식으로 변환
pixel_values = image_processor(
    images=image,
    return_tensors="pt",
).pixel_values

# 글자 토큰 생성
with torch.inference_mode():
    generated_ids = model.generate(
        pixel_values,
        max_new_tokens=64,
    )

# 토큰 번호 → 한글 문자열
text = tokenizer.batch_decode(
    generated_ids,
    skip_special_tokens=True,
)[0]

print("토큰:", generated_ids)
print("인식 결과:", text)