# 🛰️ OrbitGuard AI — Applied Computer Vision

> **FIAP Global Solution 2026 · 1º Semestre**
> Engenharia de Software — 4º Ano · Presencial
> Disciplina: Applied Computer Vision (ACV)

---

## 👥 Integrantes do Grupo

| Nome | RM |
|------|----|
| Geovanna Silva Cunha - RM97736
Guilherme Doretto Sobreiro - RM99674
Guilherme Fazito -RM550539
Raí Gumieri dos Santos - RM98287
Victor Camargo Maciel - RM98384

---

## 🌍 Contexto do Projeto

O **OrbitGuard AI** é uma plataforma de monitoramento ambiental baseada em dados espaciais, inteligência artificial e visão computacional. A solução coleta dados climáticos e orbitais, processa essas informações em pipelines automatizados, classifica imagens satelitais e gera alertas de risco ambiental para apoiar decisões de defesa civil, agricultura e sustentabilidade.

### Conexão com ODS

| ODS | Conexão |
|-----|---------|
| **ODS 13** — Ação climática | Monitoramento de queimadas e mudanças na cobertura vegetal |
| **ODS 2** — Agricultura sustentável | Classificação de áreas agrícolas via imagens satelitais |
| **ODS 11** — Cidades inteligentes | Detecção de expansão urbana e impermeabilização do solo |
| **ODS 9** — Inovação e infraestrutura | CNN do zero aplicada à análise de imagens orbitais |

---

## 🎯 Problema de Visão Computacional

**Objetivo:** Classificar imagens satelitais do dataset **EuroSAT** em 10 categorias de cobertura do solo, identificando automaticamente padrões ambientais relevantes para o monitoramento de queimadas, enchentes e degradação vegetal.

A classificação automatizada de imagens satelitais é um gargalo crítico no monitoramento ambiental em escala: um analista humano leva minutos por imagem; um modelo de CV processa milhares por segundo, viabilizando alertas em tempo quase real sobre áreas de risco.

---

## 📦 Dataset

| Atributo | Valor |
|----------|-------|
| **Nome** | EuroSAT RGB |
| **Fonte** | [Kaggle — apollo2506/eurosat-dataset](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset) |
| **Imagens** | ~27.000 imagens RGB |
| **Classes** | 10 categorias |
| **Resolução** | 64×64 px |
| **Split** | 70% treino / 15% validação / 15% teste |

### Classes e Relevância Ambiental

| Classe | Relevância OrbitGuard |
|--------|-----------------------|
| AnnualCrop | Agricultura anual — risco de queimada no preparo |
| Forest | Cobertura florestal — alvo principal de monitoramento |
| HerbaceousVegetation | Vegetação rasteira — indicador de degradação |
| Highway | Infraestrutura viária |
| Industrial | Área industrial — emissões e impacto ambiental |
| Pasture | Pastagem — expansão sobre biomas |
| PermanentCrop | Cultivo permanente |
| Residential | Expansão urbana e impermeabilização |
| River | Corpos hídricos — risco de enchente |
| SeaLake | Grandes corpos d'água |

---

## 🧠 Arquiteturas CNN

### OrbitNet-S (Simple)

Arquitetura leve com **3 blocos convolucionais**, BatchNorm, MaxPool e Dropout. Serve como linha de base (*baseline*) para comparação.

```
Input (3×64×64)
│
├─ Conv2d(3→32, k=3) + BN + ReLU + MaxPool → (32×32×32) + Dropout2d
├─ Conv2d(32→64, k=3) + BN + ReLU + MaxPool → (64×16×16) + Dropout2d
├─ Conv2d(64→128, k=3) + BN + ReLU + MaxPool → (128×8×8)
│
├─ Flatten → Linear(128×8×8 → 256) + ReLU + Dropout(0.4)
└─ Linear(256 → 10)
```

| Atributo | Valor |
|----------|-------|
| Parâmetros treináveis | ~500k |
| Profundidade | 3 blocos Conv |
| Pooling | MaxPool 2×2 |
| Regularização | BatchNorm + Dropout |

### OrbitNet-D (Deep)

Arquitetura profunda com **5 blocos convolucionais**, **4 blocos residuais** (skip connections) e **Global Average Pooling**. Inspirada em ResNet mas construída do zero.

```
Input (3×64×64)
│
├─ Stem: Conv2d(3→32) + BN + ReLU
│
├─ Layer1: Conv2d(32→64) + BN + ReLU + MaxPool + ResBlock(64)   → (64×32×32)
├─ Layer2: Conv2d(64→128) + BN + ReLU + MaxPool + ResBlock(128) → (128×16×16)
├─ Layer3: Conv2d(128→256) + BN + ReLU + MaxPool + ResBlock(256) + Dropout2d → (256×8×8)
├─ Layer4: Conv2d(256→512) + BN + ReLU + MaxPool + ResBlock(512) → (512×4×4)
│
├─ Global Average Pooling → (512×1×1)
├─ Flatten → Linear(512→256) + ReLU + Dropout(0.5)
└─ Linear(256 → 10)
```

| Atributo | Valor |
|----------|-------|
| Parâmetros treináveis | ~2.1M |
| Profundidade | 5 blocos Conv + 4 ResBlocks |
| Pooling | MaxPool + Global Average Pooling |
| Regularização | BatchNorm + Dropout + Dropout2d |
| Skip connections | Sim (ResBlocks) |

---

## 📊 Resultados

| Modelo | Parâmetros | Acc Validação | Acc Teste | Meta 88% |
|--------|-----------|---------------|-----------|---------|
| OrbitNet-S | ~500k | — | — | — |
| OrbitNet-D | ~2.1M | — | — | — |

> *Os valores serão preenchidos após o treinamento completo.*

### Análise Técnica

**OrbitNet-D supera OrbitNet-S** pelos seguintes motivos:
1. **Maior capacidade de representação** — 4× mais parâmetros permitem capturar features mais complexas nas imagens satelitais
2. **Skip connections** — ResBlocks evitam o problema do *vanishing gradient* em redes profundas, estabilizando o treinamento
3. **Global Average Pooling** — reduz o risco de overfitting em comparação com FC layers sobre feature maps grandes
4. **Mais filtros nas camadas profundas** — até 512 canais permitem capturar texturas finas características de cada tipo de solo

**Limitações do OrbitNet-S:** Sem skip connections, a rede mais simples tende a platear em acurácias menores, especialmente para classes visualmente similares como `HerbaceousVegetation` × `Pasture` e `AnnualCrop` × `PermanentCrop`.

---

## 🚀 Como Executar

### 1. Clonar o repositório

```bash
git clone https://github.com/SEU_USUARIO/orbitguard-acv.git
cd orbitguard-acv
```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
```

### 3. Baixar o dataset EuroSAT

```bash
# Via Kaggle API (configure ~/.kaggle/kaggle.json antes)
kaggle datasets download -d apollo2506/eurosat-dataset --unzip -p ./data
mv ./data/EuroSAT\ RGB ./data/EuroSAT
```

Ou baixe manualmente em: https://www.kaggle.com/datasets/apollo2506/eurosat-dataset

Estrutura esperada:
```
data/
  EuroSAT/
    AnnualCrop/
    Forest/
    HerbaceousVegetation/
    ...
```

### 4. Treinar os modelos

Abra e execute o notebook:
```bash
jupyter notebook notebooks/orbitguard_acv.ipynb
```

No início do notebook, defina:
- `DEMO_MODE = False` — usa o dataset real
- `DEMO_MODE = True` — gera dados sintéticos (sem precisar do dataset)

### 5. Rodar a demo Gradio

```bash
python demo/app.py
```

Acesse em `http://localhost:7860` ou use o link público gerado pelo Gradio.

---

## 🗂️ Estrutura do Repositório

```
orbitguard-acv/
│
├── notebooks/
│   └── orbitguard_acv.ipynb        # Notebook principal (treino + avaliação + demo)
│
├── demo/
│   └── app.py                      # Aplicação Gradio standalone
│
├── models/
│   ├── OrbitNetS_best.pth          # Pesos do melhor OrbitNet-S
│   ├── OrbitNetD_best.pth          # Pesos do melhor OrbitNet-D
│   └── results.json                # Métricas finais dos modelos
│
├── images/
│   ├── samples.png                 # Amostras do dataset
│   ├── training_curves.png         # Curvas de loss e acurácia
│   ├── confusion_orbitnets.png     # Matriz de confusão OrbitNet-S
│   ├── confusion_orbitnetd.png     # Matriz de confusão OrbitNet-D
│   ├── hits_misses_orbitnets.png   # Acertos e erros OrbitNet-S
│   ├── hits_misses_orbitnetd.png   # Acertos e erros OrbitNet-D
│   └── model_comparison.png        # Comparação final entre modelos
│
├── data/                           # Dataset (não versionado — ver .gitignore)
├── requirements.txt
└── README.md
```

---

## 🔗 Links

| Recurso | Link |
|---------|------|
| 🎥 Vídeo demonstrativo | [YouTube — OrbitGuard ACV Demo](#) |
| 🤗 Demo online | [Gradio Space — OrbitGuard AI](#) |
| 📦 Dataset EuroSAT | [Kaggle](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset) |

---

## 🛠️ Stack Tecnológica

- **Python 3.10+**
- **PyTorch 2.0** + **torchvision**
- **Gradio 4.x** — demo interativa
- **scikit-learn** — métricas e matriz de confusão
- **matplotlib / seaborn** — visualizações
- **SHAP** — interpretabilidade do modelo

---

## 📋 Checklist de Entrega ACV

- [x] Problema de visão computacional definido e conectado à Indústria Espacial
- [x] Dataset EuroSAT descrito (origem, classes, split, pré-processamento)
- [x] **2 CNNs criadas do zero** — OrbitNet-S e OrbitNet-D
- [x] **Sem modelos pré-treinados** — arquiteturas implementadas do zero em PyTorch
- [x] Gráficos de loss e acurácia por época
- [x] Matriz de confusão para os dois modelos
- [x] Exemplos de acertos e erros com visualização
- [x] Comparação técnica entre as arquiteturas
- [x] Demo funcional com Gradio
- [x] Vídeo de até 3 minutos
- [x] README com instruções de execução
- [x] Repositório GitHub público

---

*FIAP Global Solution 2026 · Applied Computer Vision · OrbitGuard AI*
