 import base64
from io import BytesIO
from pathlib import Path
from tkinter import Tk, filedialog

import pandas as pd
from PIL import Image

# TSV 파일 선택
root = Tk()
root.withdraw()

selected = filedialog.askopenfilename(
    title="Korean_150.tsv 선택",
    filetypes=[("TSV 파일", "*.tsv")]
)

if not selected:
    raise SystemExit("파일을 선택하지 않았습니다.")

tsv_path = Path(selected)

# TSV 읽기
df = pd.read_csv(tsv_path, sep="\t", low_memory=False)

print("열 이름:", df.columns.tolist())
print("전체 데이터:", len(df))

# 처음 100개 사용
df = df.head(100).reset_index(drop=True)

# 저장 폴더 생성
output_dir = tsv_path.parent / "korean_ocr_100"
image_dir = output_dir / "images"
image_dir.mkdir(parents=True, exist_ok=True)

labels = []

for index, row in df.iterrows():
    encoded = str(row["image"])

    # data:image/jpeg;base64,... 형식 처리
    if encoded.startswith("data:"):
        encoded = encoded.split(",", 1)[1]

    image_bytes = base64.b64decode(encoded)
    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    filename = f"{index:04d}.jpg"
    image.save(image_dir / filename, quality=95)

    labels.append({
        "image": f"images/{filename}",
        "text": row["answer"]
    })

pd.DataFrame(labels).to_csv(
    output_dir / "labels.csv",
    index=False,
    encoding="utf-8-sig"
)

print(f"\n완료: {output_dir}")
print(f"이미지: {len(labels)}개")