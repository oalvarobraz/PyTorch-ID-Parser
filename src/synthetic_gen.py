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

            (450, 535, 16, f"{fake.name().upper()}\n\n{fake.name().upper()}", "FILIACAO")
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

        # Salva Imagem e JSON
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