import os
import json
import random
from PIL import Image, ImageDraw, ImageFont
from faker import Faker

# Inicializa o gerador de dados falsos para o Brasil
fake = Faker('pt_BR')

class CNHGenerator:
    def __init__(self, template_path, font_path, output_dir):
        self.template_path = template_path
        self.font_path = font_path
        self.output_dir = output_dir
        
        # Cria pastas de saída se não existirem
        os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "labels"), exist_ok=True)
        
        self.base_image = Image.open(template_path).convert("RGB")
        self.width, self.height = self.base_image.size

    def generate_sample(self, index):
        # Copia o template para não sobrescrever o original
        image = self.base_image.copy()
        draw = ImageDraw.Draw(image)
        
        annotations = []
        
        
        fields = [
            (184, 202, 22, fake.name().upper(), "NOME"),
            
            (452, 419, 18, fake.cpf(), "CPF"),
            
            (452, 262, 16, f"{fake.date_of_birth().strftime('%d/%m/%Y')}, {fake.city()}, {fake.state_abbr()}", "NASC"),
            
            (452, 368, 16, f"{random.randint(10000000, 99999999)} SSP/SP", "RG"),

            (785, 202, 18, fake.date_this_decade().strftime("%d/%m/%Y"), "HABILITACAO"),

            (452, 312, 18, fake.date_this_decade().strftime("%d/%m/%Y"), "DATA_EMISSAO"),

            (620, 312, 18, fake.date_this_decade().strftime("%d/%m/%Y"), "VALIDADE"),

            (635, 422, 18, f"{random.randint(10000000000, 99999999999)}", "REGISTRO"),
        ]

        for x, y, font_size, text, label in fields:
            font = ImageFont.truetype(self.font_path, font_size)
            
            draw.text((x, y), text, fill="black", font=font)
            
            bbox = list(draw.textbbox((x, y), text, font=font))
            
            padding = 5
            
            bbox[0] = max(0, bbox[0] - padding)
            bbox[1] = max(0, bbox[1] - padding)
            bbox[2] = min(self.width, bbox[2] + padding)
            bbox[3] = min(self.height, bbox[3] + padding)
            
            annotations.append({
                "text": text,
                "box": bbox, 
                "label": label
            })

        filiacao_x = 450
        filiacao_y_pai = 535
        font_filiacao = ImageFont.truetype(self.font_path, 16)
        
        pai = fake.name().upper()
        mae = fake.name().upper()
        
        draw.text((filiacao_x, filiacao_y_pai), pai, fill="black", font=font_filiacao)
        box_pai = list(draw.textbbox((filiacao_x, filiacao_y_pai), pai, font=font_filiacao))
        
        gap = random.randint(40, 55)
        filiacao_y_mae = filiacao_y_pai + gap
        draw.text((filiacao_x, filiacao_y_mae), mae, fill="black", font=font_filiacao)
        box_mae = list(draw.textbbox((filiacao_x, filiacao_y_mae), mae, font=font_filiacao))
        
        x1 = min(box_pai[0], box_mae[0])
        y1 = box_pai[1]
        x2 = max(box_pai[2], box_mae[2])
        y2 = box_mae[3]
        
        box_final = [x1, y1, x2, y2]
        
        padding = 5
        box_final[0] = max(0, box_final[0] - padding)
        box_final[1] = max(0, box_final[1] - padding)
        box_final[2] = min(self.width, box_final[2] + padding)
        box_final[3] = min(self.height, box_final[3] + padding)
        
        annotations.append({
            "text": f"{pai}\n{mae}", 
            "box": box_final, 
            "label": "FILIACAO"
        })

        file_name = f"cnh_synth_{index:06d}"
        image_path = os.path.join(self.output_dir, "images", f"{file_name}.jpg")
        image.save(image_path)

        json_data = {
            "file_name": f"{file_name}.jpg",
            "width": self.width,
            "height": self.height,
            "annotations": annotations
        }
        
        json_path = os.path.join(self.output_dir, "labels", f"{file_name}.json")
        with open(json_path, "w", encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    TEMPLATE = "assets/cnh_template_limpo.jpg"
    FONT = "assets/font.ttf"
    OUTPUT = "data/synthetic/val"
    
    gen = CNHGenerator(TEMPLATE, FONT, OUTPUT)
    
    print("Gerando dados sintéticos...")
    for i in range(200):
        gen.generate_sample(i)
        print(f"Gerado amostra {i}")