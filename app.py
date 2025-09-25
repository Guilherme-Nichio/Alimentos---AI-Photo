import torch
import torchvision.transforms as transforms # entender a imagem
from torchvision import models
from PIL import Image
import requests
import pandas as pd
from fuzzywuzzy import process # vamos usar essa biblioteca para comparar as strings para ver se sao parecidas
from tkinter import Tk, filedialog # aqui é só para abrir a caixa para selecionar o arquivo
from flask import Flask, render_template, request # flask

# define o aplicativo 
#app = Flask(__name__)

arquivo = "base_nutricional_classificado.xlsx" #base nutricional que o pedro limpou
base_nutricional = pd.read_excel(arquivo)

# aqui carrega o modelo pre treinado com mais de 1.5 milhao de imagem
modelo = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
modelo.eval()
#aqui vai carregar as categorias ou  possiveis itens. 
with open("imagenet_classes.txt", "r") as f:
    itens_imagenet = [line.strip() for line in f]

#aqui usamos o transforms do torchvision para ler a imagem
def processar_imagem(caminho_imagem):
    transformar = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    imagem = Image.open(caminho_imagem).convert("RGB")
    return transformar(imagem).unsqueeze(0)

Tk().withdraw()
caminho_imagem = filedialog.askopenfilename(title="Selecione a foto do alimento")

# botar no loop
if caminho_imagem:
    entrada_imagem = processar_imagem(caminho_imagem) # processa imagem
    with torch.no_grad():
        saida = modelo(entrada_imagem)
        indice_item = saida.argmax().item()
        nome_item_modelo = itens_imagenet[indice_item].lower()

    print(f"\nGruwth identificou o alimento como: {nome_item_modelo}")

    #procura o alimento com base no resultado fuzzy de similiaridade
    nomes_base = base_nutricional["descricao_alimento"].astype(str).str.lower().tolist()
    melhor_match, score = process.extractOne(nome_item_modelo, nomes_base)

    if score >= 70:  # o minimo necessario de ser parecido para poder puxar os dados nutricionais 
        dados = base_nutricional.iloc[nomes_base.index(melhor_match)]
        print("\nDados nutricionais encontrados:")
        print(f"Alimento: {dados['descricao_alimento']}")
        print(f"Calorias: {dados['energia_kcal']} kcal")
        print(f"Proteína: {dados['proteina_g']} g")
        print(f"Carboidrato: {dados['carboidrato_g']} g")
        print(f"Lipídios (gordura): {dados['lipideo_g']} g")
    else:
        print("\nNão encontramos dados nutricionais desse alimento na base.")
else:
    print("Nenhuma imagem selecionada.")

#if __name__ == "__main__":
#    app.run(debug=True)
