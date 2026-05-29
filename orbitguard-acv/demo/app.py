"""
OrbitGuard AI — Demo Interativa Standalone
Classificação de Imagens Satelitais com OrbitNet-D

Para rodar:
    python demo/app.py
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import gradio as gr
import numpy as np
from PIL import Image
import json
import os

# ─── Constantes ───────────────────────────────────────────────
IMG_SIZE    = 64
NUM_CLASSES = 10
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CLASS_NAMES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway',
    'Industrial', 'Pasture', 'PermanentCrop', 'Residential',
    'River', 'SeaLake'
]

CLASS_DESCRIPTIONS = {
    'AnnualCrop':           '🌾 Área de cultivo anual — risco de desmatamento e queimadas para preparo',
    'Forest':               '🌲 Floresta densa — monitoramento de cobertura vegetal',
    'HerbaceousVegetation': '🌿 Vegetação rasteira — indicador de áreas degradadas ou em recuperação',
    'Highway':              '🛣️  Rodovia — infraestrutura de conectividade',
    'Industrial':           '🏭 Área industrial — monitoramento de emissões e impacto ambiental',
    'Pasture':              '🐄 Pastagem — expansão agropecuária e pressão sobre biomas',
    'PermanentCrop':        '🫒 Cultivo permanente — agricultura estabelecida',
    'Residential':          '🏘️  Área residencial — expansão urbana e impermeabilização do solo',
    'River':                '🌊 Rio — monitoramento de enchentes e corpos hídricos',
    'SeaLake':              '🌊 Mar/Lago — grandes corpos d\'água, monitoramento de nível'
}

RISK_MAP = {
    'AnnualCrop':           ('⚠️  Médio', '#f39c12'),
    'Forest':               ('🟢 Baixo',  '#27ae60'),
    'HerbaceousVegetation': ('🟡 Baixo-Médio', '#f1c40f'),
    'Highway':              ('🔵 Info',   '#3498db'),
    'Industrial':           ('🔴 Alto',   '#e74c3c'),
    'Pasture':              ('⚠️  Médio', '#f39c12'),
    'PermanentCrop':        ('🟢 Baixo',  '#27ae60'),
    'Residential':          ('⚠️  Médio', '#f39c12'),
    'River':                ('🔴 Alto — Risco Enchente', '#e74c3c'),
    'SeaLake':              ('🔵 Info',   '#3498db'),
}

# ─── Arquitetura (deve ser idêntica ao notebook) ─────────────

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


class OrbitNetD(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem   = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.layer1 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                    nn.MaxPool2d(2, 2), ResBlock(64))
        self.layer2 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                                    nn.MaxPool2d(2, 2), ResBlock(128))
        self.layer3 = nn.Sequential(nn.Conv2d(128, 256, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                                    nn.MaxPool2d(2, 2), ResBlock(256), nn.Dropout2d(0.2))
        self.layer4 = nn.Sequential(nn.Conv2d(256, 512, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(512), nn.ReLU(inplace=True),
                                    nn.MaxPool2d(2, 2), ResBlock(512))
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        x = self.gap(x);    x = self.classifier(x)
        return x


# ─── Carregamento do modelo ───────────────────────────────────

def load_model():
    model = OrbitNetD(num_classes=NUM_CLASSES).to(DEVICE)
    weights_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'OrbitNetD_best.pth')
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        print(f'✅ Pesos carregados de {weights_path}')
    else:
        print('⚠️  Arquivo de pesos não encontrado. Usando modelo sem treino (apenas para teste de interface).')
    model.eval()
    return model


model = load_model()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.3444, 0.3803, 0.4078],
                         std=[0.2026, 0.1370, 0.1148])
])


# ─── Função de predição ───────────────────────────────────────

def classify_satellite_image(img):
    if img is None:
        return {}, "Nenhuma imagem enviada.", ""

    tensor = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top_idx   = int(np.argmax(probs))
    top_class = CLASS_NAMES[top_idx]
    top_prob  = float(probs[top_idx])

    # Dicionário de probabilidades para o Label do Gradio
    label_dict = {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)}

    # Descrição da classe
    desc = CLASS_DESCRIPTIONS.get(top_class, top_class)
    risk_label, _ = RISK_MAP.get(top_class, ('Desconhecido', '#999'))

    summary = (
        f"**Classe detectada:** {top_class}\n\n"
        f"**Confiança:** {top_prob*100:.1f}%\n\n"
        f"**Descrição:** {desc}\n\n"
        f"**Nível de risco ambiental:** {risk_label}"
    )

    alert = ""
    if top_class in ('River', 'SeaLake') and top_prob > 0.7:
        alert = "🚨 ALERTA: Alta probabilidade de área hídrica. Monitorar risco de enchente."
    elif top_class == 'Industrial' and top_prob > 0.6:
        alert = "⚠️  ATENÇÃO: Área industrial identificada. Monitorar emissões e impacto."
    elif top_class == 'Forest' and top_prob < 0.5:
        alert = "🌲 AVISO: Cobertura florestal com baixa confiança. Possível degradação."

    return label_dict, summary, alert


# ─── Interface Gradio ─────────────────────────────────────────

with gr.Blocks(theme=gr.themes.Soft(), title="OrbitGuard AI") as demo:
    gr.Markdown("""
    # 🛰️ OrbitGuard AI — Classificador de Imagens Satelitais
    **Modelo:** OrbitNet-D (CNN do zero) | **Dataset:** EuroSAT RGB | **Framework:** PyTorch

    Envie uma imagem satelital de 64×64 px para identificar a cobertura do solo e riscos ambientais associados.
    Conectado à plataforma OrbitGuard AI para monitoramento de queimadas, enchentes e degradação ambiental.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                type='pil',
                label='📷 Imagem Satelital',
                height=300
            )
            btn = gr.Button("🔍 Classificar", variant="primary", size="lg")

        with gr.Column(scale=1):
            label_output   = gr.Label(num_top_classes=5, label='Top-5 Probabilidades')
            summary_output = gr.Markdown(label='Análise Ambiental')
            alert_output   = gr.Textbox(label='⚠️ Alertas OrbitGuard', lines=2)

    btn.click(
        fn=classify_satellite_image,
        inputs=[image_input],
        outputs=[label_output, summary_output, alert_output]
    )

    gr.Markdown("""
    ---
    **Classes suportadas:** AnnualCrop · Forest · HerbaceousVegetation · Highway · Industrial ·
    Pasture · PermanentCrop · Residential · River · SeaLake

    *OrbitGuard AI — FIAP Global Solution 2026 · Applied Computer Vision*
    """)


if __name__ == '__main__':
    demo.launch(
        server_name='0.0.0.0',
        server_port=7860,
        share=True,
        show_error=True
    )
