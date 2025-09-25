import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import requests

def process_image(image_path):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    imagem = Image.open(image_path).convert("RGB")
    return transform(imagem).unsqueeze(0)

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT) ## modelo ja treinado com uma base de alimentos
model.eval()
linkDosItens = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
Itens = requests.get(linkDosItens).text.splitlines()

BotaAimagemaqui = "xfruta.jpg"

EntradaImagem = process_image(BotaAimagemaqui)
with torch.no_grad():
    modelo = model(EntradaImagem)
    modeloItem = modelo.argmax().item()
    modeloNomeItem = Itens[modeloItem]

print(f"Gruwth achou esse alimento: {modeloNomeItem}")
