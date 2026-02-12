# 🇧🇷 PyTorch ID Parser: Extração de Dados de CNH Brasileira

> **Status:** Concluído ✅  
> **Modelo:** Faster R-CNN (ResNet50)  
> **Dataset:** 100% Sintético (Dados Falsos)  
> **OCR:** EasyOCR (PT-BR)

Este projeto é um **pipeline completo de Visão Computacional** para extração de dados de **Carteiras Nacionais de Habilitação (CNH) brasileiras**. O sistema utiliza **Deep Learning (Faster R-CNN)** treinado inteiramente com **dados sintéticos** para detectar campos, seguido de filtros geométricos e OCR para leitura textual.

O grande diferencial é a **geração de dados sintéticos**, eliminando a necessidade de anotar dados reais sensíveis (LGPD/Privacy), permitindo criar milhares de CNHs falsas com variações de fundo, fontes e posições para treinamento robusto.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OCR](https://img.shields.io/badge/OCR-EasyOCR-green?style=for-the-badge)
![Privacy](https://img.shields.io/badge/Privacy-Synthetic_Data-orange?style=for-the-badge)

---

## 🗂️ Estrutura do Projeto

```text
pytorch-id-parser/
│
├── assets/              # Templates e Fontes
│
├── configs/
│   └── config.yaml  # Configurações de treinamento
│
├── data/                # (GitIgnored) Dados gerados
│
├── notebooks/           # Análises exploratórias
│
├── src/
│   ├── synthetic_gen.py   # Gerador de CNHs falsas
│   ├── augment.py         # Pipeline de Augmentation (Albumentations)
│   ├── dataset.py         # PyTorch Dataset Class
│   ├── train.py           # Loop de Treinamento
│   ├── predict.py         # Visualização de Detecção
│   ├── ocr_pipeline.py    # Pipeline Final (Detecção + OCR)
│   └── debug_utils.py     # Utilitários de debugging
│
└── README.md           # Este arquivo
```

---

## 🛠️ Tecnologias Utilizadas

### 🔹 Deep Learning

- **PyTorch:** Framework de Deep Learning
- **Torchvision:** Faster R-CNN (ResNet50) pré-treinado
- **Object Detection:** Localização de campos (Nome, CPF, RG, etc.)

### 🔹 Dados Sintéticos

- **Pillow (PIL):** Geração de CNHs falsas
- **Albumentations:** Pipeline de augmentation avançado
- **Variações:** Fundos, fontes, posições, rotações

### 🔹 OCR

- **EasyOCR:** Reconhecimento ótico de caracteres (PT-BR)
- **Pós-processamento:** Regex para validação de CPF, RG, etc.

### 🔹 Processamento Geométrico

- **NumPy:** Cálculos de bounding boxes
- **Aspect Ratio Filtering:** Diferenciação de campos
- **NMS (Non-Maximum Suppression):** Remoção de duplicatas

---

## 🚀 Funcionalidades

### 🔹 1. Geração de Dados Sintéticos

**Motor de Geração:**
- Cria CNHs falsas pixel-perfect
- Variações de nomes, CPFs, RGs (aleatórios)
- Múltiplas fontes e tamanhos
- Posições ligeiramente variadas
- Fundos texturizados

**Vantagens:**
- ✅ Nenhum dado real exposto
- ✅ Controle total sobre variações
- ✅ Anotações geradas automaticamente
- ✅ Escalável para milhões de exemplos

---

### 🔹 2. Detecção de Objetos (Faster R-CNN)

**Arquitetura:**
- **Backbone:** ResNet50 pré-treinado (COCO)
- **RPN:** Region Proposal Network
- **ROI Heads:** Classificação e refinamento de boxes

**Convergência Rápida:**
- 📊 ~5 épocas para convergência
- ✅ Dados sintéticos de alta qualidade

---


## 🧠 Desafios Técnicos Superados

### 🔹 1. Box da Filiação

**Problema:** O campo "Filiação" possui duas linhas (Pai e Mãe) que variam de tamanho independentemente. Uma box fixa cortava nomes longos. 
**Solução:** Implementação de lógica matemática que detecta a extensão da linha superior e inferior e cria uma Bounding Box que engloba a união geométrica de ambas.

---

### 🔹 2. Invariância à Rotação

**Problema:** Documentos digitalizados podem estar na vertical ou horizontal.
**Solução:** Pipeline de Augmentation incluindo RandomRotate90, forçando o modelo a aprender as features do documento independentemente da orientação.

---

### 🔹 3. Filtros de Geometria

**Problema:** Tarjas laterais e elementos gráficos eram confundidos com campos de texto. 
**Solução:** Aplicação de Aspect Ratio Filtering. Campos de texto legítimos possuem uma proporção Largura/Altura específica. O sistema descarta automaticamente detecções que fogem dessa geometria (ex: caixas verticais em campos que deveriam ser horizontais).
---

## ⚙️ Como Executar

### 🔹 1. Instalação

```bash
git clone [https://github.com/oalvarobraz/PyTorch-ID-Parser.git](https://github.com/oalvarobraz/PyTorch-ID-Parser.git)
cd PyTorch-ID-Parser

pip install -r requirements.txt
```

### 🔹 2. Gerar Dataset Sintético

O script gera CNHs falsas e anotações (JSON):

```bash
python src/synthetic_gen.py
```

**Aplica augmentations:**

```bash
# Distorções, ruídos e rotações
python src/augment.py
```

### 🔹 3. Treinar o Modelo

Treina a Faster R-CNN (~5 épocas para convergência):

```bash
python src/train.py
```

**Por que converge rápido:**
- ✅ Dados sintéticos de alta qualidade
- ✅ Anotações perfeitas (sem ruído)
- ✅ Variações controladas

### 🔹 4. Extração de Dados (Inferência)

Pipeline completo: Detecção + OCR

```bash
python src/orc_pipeline.py
```

**Output:**
```json
{
  "nome": "JOÃO DA SILVA SANTOS",
  "cpf": "123.456.789-00",
  "rg": "12.345.678-9",
  "validade": "31/12/2025",
  "filiacao": "JOSÉ SANTOS MARIA DA SILVA"
}
```

**Visualizar detecções:**

```bash
python src/predict.py
```


## 🚀 Roadmap: Próximos Passos

### 🔹 1. Suporte a Múltiplos Documentos

- [ ] RG (Carteira de Identidade)
- [ ] Passaporte
- [ ] Título de Eleitor

### 🔹 2. Melhorias no OCR

- [ ] Pós-processamento com Regex robusto
- [ ] Validação de dígitos verificadores (CPF)
- [ ] Correção ortográfica para nomes

### 🔹 3. Deploy

- [ ] API REST com FastAPI
- [ ] Interface web para upload
- [ ] Containerização com Docker

### 🔹 4. Performance

- [ ] Quantização do modelo (INT8)
- [ ] ONNX export
- [ ] Inferência em edge devices

---

## ✅ Principais Aprendizados

- **Dados Sintéticos:** Solução elegante para problemas de privacidade
- **Faster R-CNN:** Excelente para object detection em documentos
- **Aspect Ratio Filtering:** Crucial para eliminar falsos positivos
- **Albumentations:** Augmentation severo melhora generalização
- **Convergência Rápida:** Dados sintéticos de qualidade aceleraram treino
- **Filiação Dinâmica:** Lógica customizada para boxes variáveis

---

## 🎯 Conclusão

O **PyTorch ID Parser** demonstra com sucesso a aplicação de **Deep Learning** para extração de dados de documentos, utilizando **dados 100% sintéticos** para contornar questões de privacidade.

**Conquistas:**
- ✅ Pipeline completo: Geração → Treino → Inferência → OCR
- ✅ Nenhum dado real utilizado (LGPD-compliant)
- ✅ Robustez a rotações e distorções
- ✅ Filtros geométricos reduzem falsos positivos

**Aplicações Práticas:**
- 🏦 Onboarding digital (bancos, fintechs)
- 🏥 Cadastro de pacientes (hospitais)
- 🚗 Locadoras de veículos
- 📱 Apps de verificação de identidade

Este projeto serve como **estudo de caso** sobre Document AI e demonstra competências em **Computer Vision, Object Detection e Privacy-Preserving ML**.

---

## 📌 Autor

**Álvaro Braz**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alvaro-braz-cunha)

Projeto desenvolvido para fins de **estudo, pesquisa e portfólio profissional em Computer Vision e Document AI**.

---

## 🙏 Agradecimentos

- **PyTorch & Torchvision:** Framework excepcional de Deep Learning
- **EasyOCR:** Biblioteca robusta de OCR open-source
- **Albumentations:** Pipeline de augmentation de última geração
- **Faker:** Geração de dados sintéticos realistas

---

## ⚠️ Aviso Legal

Este projeto utiliza **dados 100% sintéticos** (CNHs falsas geradas programaticamente). Nenhum documento real foi usado.

**Uso Responsável:**
- 🔒 Respeite a LGPD e leis de privacidade
- ✅ Use apenas para fins educacionais/pesquisa
- ❌ Não utilize para fraude ou fins ilegais
- 📋 Sempre obtenha consentimento para processar documentos reais
