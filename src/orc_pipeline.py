import torch
import cv2
import numpy as np
import easyocr
import json
import os
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from PIL import Image

NUM_CLASSES = 10
THRESHOLD = 0.9

LABEL_MAP = {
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

class CNHPipeline:
    def __init__(self, model_path, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Carregando modelos no dispositivo: {self.device}")
        
        self.detector = self._load_detector(model_path)
        
        use_gpu = True if self.device.type == 'cuda' else False
        self.reader = easyocr.Reader(['pt'], gpu=use_gpu) 

    def _load_detector(self, model_path):
        model = fasterrcnn_resnet50_fpn(weights=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
        
        checkpoint = torch.load(model_path, map_location=self.device)

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
            
        model.to(self.device)
        model.eval()
        return model

    def process_image(self, image_path):
        print(f"Processando: {image_path}...")
        

        pil_img = Image.open(image_path).convert("RGB")
        img_tensor = transforms.ToTensor()(pil_img).to(self.device)
        np_img = np.array(pil_img)
        h, w, _ = np_img.shape

        with torch.no_grad():
            preds = self.detector([img_tensor])[0]

        extracted_data = {}
        
        boxes = preds['boxes'].cpu().numpy()
        scores = preds['scores'].cpu().numpy()
        labels = preds['labels'].cpu().numpy()

        for i, score in enumerate(scores):
            if score < THRESHOLD: continue
            
            label_id = labels[i]
            field_name = LABEL_MAP.get(label_id)
            if not field_name: continue

            box = boxes[i].astype(int)
            x1, y1, x2, y2 = box
            
            width_box = x2 - x1
            height_box = y2 - y1
            
            if field_name == "FILIACAO":
                ratio = width_box / height_box
                if ratio < 1.5:
                    print(f"Ignorado FILIACAO Vertical (Ratio {ratio:.2f})")
                    continue
                
                cx = (x1 + x2) / 2
                if cx < (w * 0.15):
                    print("Ignorado FILIACAO na lateral esquerda")
                    continue

            cy = (y1 + y2) / 2
            if cy > (h * 0.90):
                print(f"Ignorado {field_name} no rodapé (provável assinatura)")
                continue

            pad = 2
            roi = np_img[max(0, y1-pad):min(h, y2+pad), max(0, x1-pad):min(w, x2+pad)]

            try:
                results = self.reader.readtext(roi, detail=0, paragraph=True)
                text = " ".join(results).strip()
                
                if field_name not in extracted_data:
                     extracted_data[field_name] = text.upper()
                     print(f" -> {field_name}: {text}")

            except Exception as e:
                print(f"Erro ao ler {field_name}: {e}")

        return extracted_data

if __name__ == "__main__":
    MODEL_PATH = "outputs/model_epoch_5.pth"
    IMAGE_PATH = "data/processed/val/images/aug_0_cnh_synth_000000.jpg"
    
    if os.path.exists(MODEL_PATH) and os.path.exists(IMAGE_PATH):
        pipeline = CNHPipeline(MODEL_PATH)
        dados = pipeline.process_image(IMAGE_PATH)
        
        print("RESULTADO JSON FINAL:")
        print(json.dumps(dados, indent=4, ensure_ascii=False))
    else:
        print("Verifique os caminhos do modelo e da imagem.")