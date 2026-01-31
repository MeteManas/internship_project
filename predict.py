import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from models.classifier import MultiLabelResNet

VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
    'car', 'cat', 'chair', 'cow', 'diningtable', 'dog',
    'horse', 'motorbike', 'person', 'pottedplant',
    'sheep', 'sofa', 'train', 'tvmonitor'
]

def load_model(path, device='cpu'):
    model = MultiLabelResNet(num_classes=20)
    model.load_state_dict(torch.load(path, map_location=torch.device(device)))
    model.eval()
    return model

def predict(image_path, model, threshold=0.5):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)  # Add batch dim
    with torch.no_grad():
        outputs = torch.sigmoid(model(tensor)).squeeze()
    predicted_labels = [VOC_CLASSES[i] for i, prob in enumerate(outputs) if prob > threshold]
    print(" Predicted Labels:", predicted_labels)
    return predicted_labels

def visualize_prediction(image_path, model, threshold=0.5):
    labels = predict(image_path, model, threshold)
    img = Image.open(image_path).convert("RGB")
    
    # Plot image with labels as title
    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.axis('off')
    plt.title("Predicted: " + ", ".join(labels), fontsize=12)
    plt.show()

