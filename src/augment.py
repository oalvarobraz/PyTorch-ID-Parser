import albumentations as A
import cv2
import os
import json
import glob
import numpy as np

# Pipeline de transformações ATUALIZADO (Sintaxe Albumentations mais nova)
transform = A.Compose([
    A.Perspective(scale=(0.05, 0.1), keep_size=True, p=0.5),
    A.SafeRotate(limit=5, p=0.8, border_mode=cv2.BORDER_CONSTANT, value=(255, 255, 255)),

    # Iluminação e Cor
    A.RandomBrightnessContrast(p=0.5),
    A.HueSaturationValue(p=0.3),
    A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=0.3),

    # Textura e Ruído
    A.ISONoise(p=0.3),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.4), 
    A.Blur(blur_limit=3, p=0.2),
    
    A.ImageCompression(quality_range=(50, 90), p=0.3),
    
], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'], min_visibility=0.3))

def augment_data(input_dir, output_dir, num_aug_per_image=2):
    """
    Lê as imagens sintéticas limpas e gera versões sujas e rotacionadas.
    """
    os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels"), exist_ok=True)
    
    img_paths = glob.glob(os.path.join(input_dir, "images", "*.jpg"))
    
    print(f"Encontradas {len(img_paths)} imagens limpas para augmentar.")

    for img_path in img_paths:
        try:
            file_name = os.path.basename(img_path)
            json_name = file_name.replace(".jpg", ".json")
            json_path = os.path.join(input_dir, "labels", json_name)
            
            # Carrega Imagem
            image = cv2.imread(img_path)
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Carrega JSON
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            bboxes = []
            category_ids = [] 
            
            for idx, ann in enumerate(data['annotations']):
                x1, y1, x2, y2 = ann['box']
                w = x2 - x1
                h = y2 - y1
                
                if w <= 0 or h <= 0: continue
                
                bboxes.append([x1, y1, w, h]) 
                category_ids.append(idx)
                
            # Gera as variações
            for i in range(num_aug_per_image):
                augmented = transform(image=image, bboxes=bboxes, category_ids=category_ids)
                
                if len(augmented['bboxes']) > 0:
                    aug_name_base = f"aug_{i}_{file_name.replace('.jpg', '')}"
                    aug_img_name = f"{aug_name_base}.jpg"
                    aug_json_name = f"{aug_name_base}.json"
                    
                    # Salva Imagem
                    img_to_save = cv2.cvtColor(augmented['image'], cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(output_dir, "images", aug_img_name), img_to_save)
                    
                    # Reconstrói JSON
                    new_annotations = []
                    
                    for j, bbox in enumerate(augmented['bboxes']):
                        original_idx = int(augmented['category_ids'][j]) 
                        
                        original_ann = data['annotations'][original_idx]
                        
                        nx, ny, nw, nh = bbox
                        new_annotations.append({
                            "text": original_ann['text'], 
                            "box": [nx, ny, nx+nw, ny+nh],
                            "label": original_ann['label']
                        })
                    
                    new_json_data = {
                        "file_name": aug_img_name,
                        "width": augmented['image'].shape[1],
                        "height": augmented['image'].shape[0],
                        "annotations": new_annotations
                    }
                    
                    with open(os.path.join(output_dir, "labels", aug_json_name), 'w', encoding='utf-8') as f:
                        json.dump(new_json_data, f, indent=2, ensure_ascii=False)
                        
        except Exception as e:
            print(f"[Erro] Falha ao processar {file_name}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    INPUT = "data/synthetic/val"
    OUTPUT = "data/processed/val"
    
    print(f"Iniciando Augmentation...")
    augment_data(INPUT, OUTPUT, num_aug_per_image=3)
    print("Concluído!")