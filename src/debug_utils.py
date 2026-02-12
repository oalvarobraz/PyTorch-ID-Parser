import os
import json
from PIL import Image, ImageDraw

def visualize_annotations(image_path, json_path, output_path):
    """
    Desenha as caixas delimitadoras (bboxes) na imagem para conferência visual.
    """
    # Carrega Imagem e JSON
    try:
        image = Image.open(image_path).convert("RGB")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Arquivos não encontrados: {image_path} ou {json_path}")
        return

    draw = ImageDraw.Draw(image)
    
    # Desenha cada anotação
    for ann in data['annotations']:
        box = ann['box'] # [x1, y1, x2, y2]
        label = ann['label']
        text = ann.get('text', '')

        # Desenha o retângulo Vermelho
        draw.rectangle(box, outline="red", width=2)
        
        # Desenha o label (pequeno) acima da caixa para saber o que é
        draw.text((box[0], box[1] - 10), label, fill="blue")

    # Salva o resultado
    image.save(output_path)
    print(f"Debug salvo em: {output_path}")

if __name__ == "__main__":
    IMG_NAME = "cnh_synth_000000"
    
    BASE_DIR = "data/synthetic/train"
    IMG_PATH = f"{BASE_DIR}/images/{IMG_NAME}.jpg"
    JSON_PATH = f"{BASE_DIR}/labels/{IMG_NAME}.json"
    OUT_PATH = f"{BASE_DIR}/debug_{IMG_NAME}.jpg"
    
    visualize_annotations(IMG_PATH, JSON_PATH, OUT_PATH)