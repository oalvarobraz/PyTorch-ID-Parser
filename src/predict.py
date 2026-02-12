import torch
import cv2
import numpy as np
import os
import yaml
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from PIL import Image
import matplotlib.pyplot as plt


CLASS_MAPPING = {
        1: "NOME",
        2: "CPF",
        3: "NASC",
        4: "RG",
        5: "HABILITACAO",
        6: "DATA_EMISSAO",
        7: "VALIDADE",
        8: "REGISTRO",
        9: "FILIACAO"
    }

def get_model(num_classes):
    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

def is_valid_location(box, label_name, img_width, img_height):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    norm_x = cx / img_width
    norm_y = cy / img_height

    if norm_y > 0.85:
        return False
    
    if norm_x > 0.95:
        return False

    if label_name == "NOME":
        if norm_y > 0.5: return False 
        
    return True

def load_model(checkpoint_path, num_classes, device):
    model = get_model(num_classes)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.to(device)
    model.eval()
    return model

def predict_image(model, image_path, device, threshold=0.7):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transforms.ToTensor()(image).to(device)
    
    with torch.no_grad():
        prediction = model([image_tensor])[0]

    boxes = prediction['boxes'].cpu().numpy()
    scores = prediction['scores'].cpu().numpy()
    labels = prediction['labels'].cpu().numpy()
    
    img_np = np.array(image)
    
    print(f"Detectados {len(boxes)} objetos. Filtrando com threshold {threshold}...")
    
    for i, score in enumerate(scores):
        if score >= threshold:
            box = boxes[i].astype(int)

            h, w, _ = img_np.shape
            label_id = labels[i]
            label_name = CLASS_MAPPING.get(label_id)
            
            if not is_valid_location(box, label_name, w, h):
                print(f"Ignorado {label_name} em local inválido (Assinatura/Ruído).")
                continue

            x1, y1, x2, y2 = box

            width = x2 - x1
            height = y2 - y1
            if label_name == "FILIACAO":
                aspect_ratio = width / height
                
                if aspect_ratio < 1.5: 
                    print(f"Ignorado FILIACAO (Formato Vertical/Quadrado incorreto): Ratio {aspect_ratio:.2f}")
                    continue

                img_h, img_w, _ = img_np.shape
                center_x = (x1 + x2) / 2
                
                if center_x < (img_w * 0.15):
                    print("Ignorado FILIACAO (Muito na esquerda, provável tarja lateral)")
                    continue
            
            cv2.rectangle(img_np, (x1, y1), (x2, y2), (255, 0, 0), 2)
            
            text = f"{label_name}: {score:.2f}"
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img_np, (x1, y1 - 20), (x1 + w, y1), (255, 0, 0), -1)
            
            cv2.putText(img_np, text, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            print(f" -> Encontrado: {label_name} ({score:.1%})")

    return img_np

if __name__ == "__main__":
    MODEL_PATH = "outputs/model_epoch_5.pth"
    IMG_PATH = "sss.jpeg"
    NUM_CLASSES = 10
    THRESHOLD = 0.9
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if os.path.exists(MODEL_PATH) and os.path.exists(IMG_PATH):
        model = load_model(MODEL_PATH, NUM_CLASSES, device)
        result_img = predict_image(model, IMG_PATH, device, threshold=THRESHOLD)
        
        cv2.imwrite("prediction_result.jpg", cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR))
        print("Resultado salvo em prediction_result.jpg")
        
    else:
        print("Arquivo de modelo ou imagem não encontrado.")