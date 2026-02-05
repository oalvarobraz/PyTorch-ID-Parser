import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class DatasetID(Dataset):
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
            
            with open(label_path, 'r', encoding='utf-8') as f:
                dados = json.load(f)

            # width, height = image.size

            # for i in range(len(dados['annotations'])):
            #     box = dados['annotations'][i]['box']

            #     dados['annotations'][i]['box'] = [
            #         box[0] / width,
            #         box[1] / height,
            #         box[2] / width,
            #         box[3] / height
            #     ]
            
            if self.transform:
                image = self.transform(image)

            return image, dados

        except FileNotFoundError:
            print(f"[Aviso] JSON não encontrado para: {img_path}")
            return self.__getitem__((index + 1) % len(self))
            
        except Exception as e:
            print(f"Erro ao carregar {img_path}: {e}")
            raise e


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