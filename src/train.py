import torch
import yaml
import os
from tqdm import tqdm
from dataset import DatasetID
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# Função para garantir que o batch funcione
def collate_fn(batch):
    return tuple(zip(*batch))

def get_transform():
    transf = []
    transf.append(transforms.ToTensor())
    return transforms.Compose(transf)

def get_model(num_classes):
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model

def main():
    # CONFIGURATIONS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    with open("configs/config.yaml", "r") as file:
        config = yaml.safe_load(file)
    
    BATCH_SIZE = config['train']['batch_size']
    NUM_WORKERS = config['train']['num_workers']
    EPOCHS = config['train']['epochs']
    LR = config['train']['learning_rate']
    NUM_CLASSES = config['model']['num_classes']

    # LOAD DATA
    transform = get_transform()
    
    train_dataset = DatasetID(root_dir=config['data']['train_path'], transform=transform)
    val_dataset = DatasetID(root_dir=config['data']['val_path'], transform=transform)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    model = get_model(num_classes=NUM_CLASSES)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LR, momentum=0.9, weight_decay=0.0005)
    
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    print("Iniciando treinamento...")
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss_epoch = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch_idx, (images, targets) in enumerate(loop):
            images = list(image.to(device) for image in images)
            
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            loss_dict = model(images, targets)
            
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            train_loss_epoch += losses.item()
            loop.set_postfix(loss=losses.item())
        
        avg_train_loss = train_loss_epoch / len(train_loader)

        val_loss_epoch = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images = list(image.to(device) for image in images)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                val_loss_epoch += losses.item()
        
        avg_val_loss = val_loss_epoch / len(val_loader)

        print(f"Epoch {epoch+1} -> Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        lr_scheduler.step()
        
        if (epoch + 1) % 5 == 0 or (epoch + 1) == EPOCHS:
            os.makedirs("outputs", exist_ok=True)
            save_path = f"outputs/model_epoch_{epoch+1}.pth"
            torch.save(model.state_dict(), save_path)
            
            drive_path = f"../drive/MyDrive/backup_cnh/model_epoch_{epoch+1}.pth"
            os.makedirs(os.path.dirname(drive_path), exist_ok=True)
            
            torch.save(model.state_dict(), drive_path)
            print(f"Backup salvo no Drive: {drive_path}")

if __name__ == "__main__":
    main()