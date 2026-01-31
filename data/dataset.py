
import os
import xml.etree.ElementTree as ET
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import torch

VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
    'car', 'cat', 'chair', 'cow', 'diningtable', 'dog',
    'horse', 'motorbike', 'person', 'pottedplant',
    'sheep', 'sofa', 'train', 'tvmonitor'
]
CLASS_TO_IDX = {cls: i for i, cls in enumerate(VOC_CLASSES)}

class VOCDataset(Dataset):
    def __init__(self, root, image_set='trainval', transform=None):
        self.root = root
        self.transform = transform

        list_file = os.path.join(root, 'ImageSets/Main', f'{image_set}.txt')
        with open(list_file) as f:
            self.ids = [x.strip() for x in f]

        self.image_dir = os.path.join(root, 'JPEGImages')
        self.ann_dir = os.path.join(root, 'Annotations')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_path = os.path.join(self.image_dir, f"{img_id}.jpg")
        ann_path = os.path.join(self.ann_dir, f"{img_id}.xml")

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        label = torch.zeros(len(VOC_CLASSES))
        tree = ET.parse(ann_path)
        for obj in tree.findall('object'):
            cls = obj.find('name').text.lower().strip()
            if cls in CLASS_TO_IDX:
                label[CLASS_TO_IDX[cls]] = 1.0

        return image, label
