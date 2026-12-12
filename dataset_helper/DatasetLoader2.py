from collections import defaultdict
from pathlib import Path
import random
from PIL import Image

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from torchvision import tv_tensors
#Dùng cho ArcFace, CosFace, SphereFace,.... Các hàm mất mát không dùng pair để train
class ImageFolder(Dataset):
    def __init__(self, img_root, std, mean, img_size, enable_transform = False):
        self.img_root = Path(img_root)
        self.mean = mean
        self.std = std
        self.img_size = img_size
        self.enable_transform = enable_transform
        self.data_transform = self.transform()

        self.class_to_idx = self.Get_Class_idx()
        self.samples = self.Get_Imgs_sample()

    def Get_Class_idx(self):
        classes = sorted([d.name for d in self.img_root.iterdir() if d.is_dir()])
        class_to_idx = {c: i for i, c in enumerate(classes)}

        return class_to_idx
    def Get_Imgs_sample(self):
        samples = [(image_path, self.class_to_idx[image_path.parent.name]) 
        for image_path in self.img_root.rglob("*") 
        if image_path.is_file()]
        random.shuffle(samples)
        return samples

    def transform(self):
        if self.enable_transform == False:
            return v2.Compose([
                v2.Resize(self.img_size),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(
                    mean=self.mean,
                    std=self.std
                )
            ])
        return v2.Compose([
            v2.Resize(self.img_size),
            v2.RandomChoice(
                [
                    v2.RandomHorizontalFlip(),
                    v2.RandomRotation(degrees=(-15,15)),
                    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
                    v2.Lambda(lambda x: x),
                ]
            ),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(
                mean=self.mean,
                std=self.std
            )
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        img  = tv_tensors.Image(img)
        
        img= self.data_transform(img)

        return img, label

class DatasetLoader():
    def __init__(self, 
                 path, 
                 std, 
                 mean, 
                 img_size, 
                 batch_size,   
                 enable_transform = False) -> None:
        
        self.path = path
        self.std = std
        self.mean = mean
        self.img_size = img_size
        self.batch_size = batch_size
        self.enable_transform = enable_transform


    def dataset_loader(self):
        self.train_data = ImageFolder(
            img_root=self.path, 
            enable_transform=self.enable_transform, 
            img_size=self.img_size, 
            mean=self.mean,
            std=self.std
        )
        print("Total train image: {0} images, {1} classes".format(self.train_data.__len__(), len(self.train_data.class_to_idx)))
        loader = DataLoader(
            self.train_data,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            persistent_workers=False, #Chỉnh cái này thành False để tránh hết Ram
            prefetch_factor=2
        )
        return loader
    
    def num_classes(self):
        return len(self.train_data.class_to_idx)
        