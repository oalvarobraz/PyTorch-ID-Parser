import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class DatasetID(Dataset):
    CLASS_MAPPING = {
        "NOME": 1,
        "CPF": 2,
        "NASC": 3,
        "RG": 4,
        "HABILITACAO": 5,
        "DATA_EMISSAO": 6,
        "VALIDADE": 7,
        "REGISTRO": 8,
        "FILIACAO": 9,
        "LOCAL_DATA": 10,
        "UF": 11
    }
    def __init__(self, root_dir, transform=None):
        super().__init__()
        self.root_dir = root_dir
        self.transform = transform

        self.image_paths = []

        for root, _, files in os.walk(self.root_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                    full_path = os.path.join(root, file)
                    self.image_paths.append(full_path)
        
        self.image_paths.sort()
        print(f"Dataset inicializado no diretório: {root_dir}")
        print(f"Encontradas {len(self.image_paths)} imagens.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        img_path = self.image_paths[index]
        label_path = img_path.replace("images", "labels").rsplit('.', 1)[0] + ".json"

        try:
            image = Image.open(img_path).convert("RGB")
            
            # Carrega JSON
            with open(label_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)

            boxes = []
            labels = []

            for ann in raw_data['annotations']:
                x1, y1, x2, y2 = ann['box']
                
                if x2 <= x1 or y2 <= y1:
                    continue
                    
                boxes.append([x1, y1, x2, y2])
                
                label_text = ann['label']
                if label_text in self.CLASS_MAPPING:
                    labels.append(self.CLASS_MAPPING[label_text])
                else:
                    print(f"[Aviso] Label desconhecida '{label_text}' em {img_path}")
                    continue

            # Converte para Tensores do PyTorch
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
            
            # Cria o dicionário target final
            target = {}
            target["boxes"] = boxes_tensor
            target["labels"] = labels_tensor
            
            image_id = torch.tensor([index])
            target["image_id"] = image_id
            
            if len(boxes) > 0:
                area = (boxes_tensor[:, 3] - boxes_tensor[:, 1]) * (boxes_tensor[:, 2] - boxes_tensor[:, 0])
                target["area"] = area
                target["iscrowd"] = torch.zeros((len(boxes),), dtype=torch.int64)
            else:
                target["area"] = torch.as_tensor([], dtype=torch.float32)
                target["iscrowd"] = torch.as_tensor([], dtype=torch.int64)

            if self.transform:
                image = self.transform(image)

            return image, target

        except Exception as e:
            print(f"Erro ao carregar {img_path}: {e}")
            return self.__getitem__((index + 1) % len(self))


def test():
    root_dir = "data/processed/train"
    transf = transforms.Compose([
        transforms.ToTensor()
    ])
    dataset = DatasetID(root_dir=root_dir, transform=transf)

    if len(dataset) > 0:
        img_tensor, target_dict = dataset[0]
        
        print(f"Imagem Shape: {img_tensor.shape}")
        print(f"Tipo do Target: {type(target_dict)}")
        
        if len(target_dict['annotations']) > 0:
            print(f"Exemplo de Box Normalizado: {target_dict['annotations'][0]['box']}")
    else:
        print("Dataset vazio! Verifique o caminho.")

if __name__ == "__main__":
    test()