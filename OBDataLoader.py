import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

class CustomDataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None, image_size=640, file_list=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.image_size = image_size

        if file_list is not None:
            # 리스트가 전체 경로가 아닌 파일 이름으로만 되어 있다고 가정
            self.image_files = file_list
        else:
            self.image_files = [
                f for f in os.listdir(image_dir)
                if f.endswith(('.jpg', '.png', '.jpeg'))
            ]
            
    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_filename = self.image_files[idx]
        image_path = os.path.join(self.image_dir, image_filename)
        image = Image.open(image_path).convert("RGB")

        # 같은 이름의 라벨 파일(.txt)
        label_filename = os.path.splitext(image_filename)[0] + '.txt'
        label_path = os.path.join(self.label_dir, label_filename)
        boxes = []

        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    cls, x, y, w, h = map(float, line.strip().split())
                    boxes.append([cls, x, y, w, h])

        boxes = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 5))

        if self.transform:
            image = self.transform(image)

        return image, boxes

# 예시 transform
def get_transform(image_size):
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor()
    ])