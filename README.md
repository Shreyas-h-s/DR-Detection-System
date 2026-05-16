# 🩺 Agentic AI Framework for Diabetic Retinopathy Classification

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.48.0-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **An intelligent multi-agent AI system combining autonomous decision-making with deep learning for accurate and explainable diabetic retinopathy diagnosis**

---

## 📋 Table of Contents

- [Overview](#overview)
- [Agentic AI Architecture](#agentic-ai-architecture)
- [Key Features](#key-features)
- [Components & Technologies](#components--technologies)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Model Details](#model-details)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Results & Performance](#results--performance)
- [Future Enhancements](#future-enhancements)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Overview

This project implements an **Agentic AI framework** for automated diabetic retinopathy (DR) classification from retinal fundus images. Unlike traditional AI systems, this framework employs multiple autonomous agents that work collaboratively to provide:

- **Accurate Classification**: 5-stage DR severity detection (No DR, Mild, Moderate, Severe, Proliferative)
- **Visual Explainability**: Grad-CAM heatmaps highlighting affected retinal regions
- **Clinical Reasoning**: LLM-powered medical insights and recommendations
- **Autonomous Decision-Making**: Multi-agent system for comprehensive diagnosis

---

## 🤖 Agentic AI Architecture

Our system implements a **multi-agent architecture** where specialized AI agents collaborate autonomously:

### Agent 1: Vision Classification Agent 🔍
- **Role**: Primary image analysis and DR stage prediction
- **Technology**: ResNet50 deep learning model
- **Function**: Processes retinal images and classifies DR severity
- **Output**: Probability distribution across 5 DR stages

### Agent 2: Explainability Agent 🎨
- **Role**: Visual interpretation and transparency
- **Technology**: Gradient-weighted Class Activation Mapping (Grad-CAM)
- **Function**: Generates attention heatmaps showing critical retinal regions
- **Output**: Visual explanations highlighting areas influencing the decision

### Agent 3: Autonomous Clinical Reasoning Agent 🧠
- **Role**: Autonomous diagnostic analysis and decision-making
- **Technology**: Large Language Model (GPT-3.5-turbo via OpenRouter)
- **Function**: Provides explainable AI analysis with autonomous recommendations
- **Output**: 
  1. Classification reasoning and feature detection
  2. Feature localization (microaneurysms, hemorrhages, exudates, etc.)
  3. Confidence & uncertainty analysis
  4. Autonomous clinical recommendations
  5. Risk stratification for patient management

### Orchestrator: Integration Layer 🎭
- **Role**: Coordinates all agents and manages workflow
- **Technology**: Streamlit application framework
- **Function**: Manages agent communication and presents unified results
- **Output**: Interactive web interface with comprehensive diagnosis

---

## ✨ Key Features

### 🎯 Multi-Stage Classification
- **5 DR Severity Levels**: No DR, Mild, Moderate, Severe, Proliferative DR
- **High Accuracy**: Deep learning model trained on medical imaging data
- **Real-time Prediction**: Instant analysis upon image upload

### 🔬 Explainable AI (XAI)
- **Grad-CAM Visualization**: Heatmap overlays showing model attention
- **Transparent Decision-Making**: Visual evidence for predictions
- **Clinical Validation**: Helps ophthalmologists verify AI decisions

### 🧠 Agentic AI Diagnostic Analysis
- **Classification Reasoning**: Explains why the AI made specific predictions
- **Feature Localization**: Identifies and describes specific retinal abnormalities
- **Confidence Analysis**: Interprets model confidence and discusses uncertainty
- **Autonomous Recommendations**: Automated clinical action items (referral urgency, follow-up timeline)
- **Risk Stratification**: Assesses vision loss risk and progression likelihood

### 🎨 Modern Animated User Interface
- **Futuristic Design**: Clean, professional medical interface with AI-themed styling
- **Advanced Animations**: 
  - Pulsing glow effects on AI analysis container
  - Shimmer animations for visual appeal
  - Slide-in transitions for content
  - Interactive hover effects on all elements
  - Floating robot icon with glow animation
- **Responsive Layout**: Works seamlessly on desktop and tablet devices
- **Real-time Processing**: Immediate feedback with animated loading states
- **Interactive Visualizations**: Side-by-side image comparisons with hover effects

---

## 🛠️ Components & Technologies

### Deep Learning Framework
| Component | Technology | Version | Purpose |
|-----------|-----------|---------|---------|
| **Deep Learning** | PyTorch | 2.0+ | Neural network training & inference |
| **Computer Vision** | TorchVision | Latest | Pre-trained models & transforms |
| **CNN Architecture** | ResNet50 | ImageNet pre-trained | Feature extraction backbone |

### Explainability & Visualization
| Component | Technology | Purpose |
|-----------|-----------|---------|
| **XAI Method** | Grad-CAM | Visual explanations via gradient-based attention |
| **Image Processing** | OpenCV | Heatmap generation and overlay |
| **Visualization** | Matplotlib, NumPy | Data visualization and processing |

### Large Language Model (LLM)
| Component | Technology | Purpose |
|-----------|-----------|---------|
| **LLM Provider** | OpenRouter API | Access to multiple LLM models |
| **Primary Model** | GPT-3.5-turbo | Clinical reasoning and report generation |
| **API Client** | OpenAI Python SDK | LLM API integration |

### Web Application
| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Frontend Framework** | Streamlit | Interactive web interface |
| **Styling** | Custom CSS3 | Modern medical UI with animations & transitions |
| **Markdown Rendering** | Python Markdown | Convert AI responses to styled HTML |
| **Image Handling** | PIL (Pillow) | Image loading and processing |

### Development Tools
| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Language** | Python 3.8+ | Core programming language |
| **Package Manager** | pip | Dependency management |
| **Data Processing** | Pandas | CSV handling and data manipulation |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│              User Interface (Streamlit + CSS3 Animations)       │
│                    Upload Retinal Scan Image                    │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Orchestrator Layer (app.py)                   │
│         Coordinates Multi-Agent Autonomous Workflow             │
└────────┬──────────────────┬──────────────────┬──────────────────┘
         │                  │                  │
         ▼                  ▼                  ▼
┌────────────────┐  ┌───────────────┐  ┌──────────────────────┐
│  Agent 1:      │  │  Agent 2:     │  │  Agent 3:            │
│  Vision        │  │  Explainability│  │  Autonomous Clinical │
│  Classifier    │  │  Agent        │  │  Reasoning Agent     │
│                │  │               │  │                      │
│  • ResNet50    │  │  • Grad-CAM   │  │  • GPT-3.5-turbo    │
│  • 5-class DR  │  │  • Heatmap    │  │  • Classification    │
│  • Confidence  │  │  • Attention  │  │    Reasoning         │
│                │  │    Maps       │  │  • Feature           │
│                │  │               │  │    Localization      │
│                │  │               │  │  • Confidence        │
│                │  │               │  │    Analysis          │
│                │  │               │  │  • Autonomous        │
│                │  │               │  │    Recommendations   │
│                │  │               │  │  • Risk              │
│                │  │               │  │    Stratification    │
└────────┬───────┘  └───────┬───────┘  └──────┬───────────────┘
         │                  │                  │
         └──────────────────┼──────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Integration & Rendering Layer                │
│     • Markdown → HTML conversion for styled AI responses       │
│     • Apply CSS3 animations and transitions                     │
│     • Combine all agent outputs into unified interface          │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│              Interactive Results Dashboard (Animated)           │
│                                                                 │
│  ┌─────────────────┐  ┌─────────────────┐                     │
│  │ Original Image  │  │ Grad-CAM Heatmap│  (Hover Effects)    │
│  └─────────────────┘  └─────────────────┘                     │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │  DR Severity Indicator (Interactive Circles)            │  │
│  │  ⚪ No DR  ⚪ Mild  ⚪ Moderate  ⚪ Severe  ⚪ Proliferative│  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                 │
│  📊 Detailed Analysis (Automated Feature Detection)            │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │  🤖 Agentic AI Diagnostic Analysis (Animated Container) │  │
│  │  ✨ Pulsing glow • Shimmer effect • Slide-in content    │  │
│  │                                                          │  │
│  │  1. Classification Reasoning                            │  │
│  │  2. Feature Localization                                │  │
│  │  3. Confidence & Uncertainty Analysis                   │  │
│  │  4. Autonomous Recommendations                          │  │
│  │  5. Risk Stratification                                 │  │
│  └─────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📦 Installation & Setup

### Prerequisites
- **Python 3.10.6** (Recommended - tested version)
- pip package manager
- CUDA-capable GPU (optional, for faster training/inference)
- ~2GB disk space for dataset and model

### Complete Setup Guide (Step-by-Step)

This is the exact workflow used to develop this project:

```
📋 Development Workflow
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Install Python 3.10.6 ✓
   └─> python --version

2. Install Streamlit ✓
   └─> pip install streamlit==1.48.0
   └─> streamlit --version

3. Create Virtual Environment ✓
   └─> python -m venv venv

4. Activate Environment ✓
   └─> venv\Scripts\activate (Windows)
   └─> source venv/bin/activate (Linux/Mac)

5. Install Dependencies ✓
   └─> pip install streamlit torch torchvision pillow opencv-python matplotlib numpy
   └─> pip install -r requirements.txt

6. Download IDRiD Dataset from Kaggle ✓
   └─> Extract to train/ and test/ folders
   └─> Place train_labels.csv and test_labels.csv

7. Configure API Key ✓
   └─> Create .streamlit/secrets.toml
   └─> Add OPENAI_API_KEY

8. Train Model ✓
   └─> python train.py
   └─> Model saved to models/dr_resnet50.pth

9. Test Model ✓
   └─> python test.py
   └─> View accuracy and metrics

10. Run Application ✓
    └─> streamlit run app.py
    └─> Open http://localhost:8501

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

#### Step 1: Install Python 3.10.6
Download and install Python 3.10.6 from [python.org](https://www.python.org/downloads/release/python-3106/)

**Verify installation:**
```bash
python --version
# Output: Python 3.10.6
```

#### Step 2: Install Streamlit (Optional - for verification)
```bash
pip install streamlit==1.48.0
# Or upgrade if already installed
pip install --upgrade streamlit==1.48.0
```

**Verify Streamlit:**
```bash
streamlit --version
# Output: Streamlit, version 1.48.0
```

#### Step 3: Clone/Download the Repository
```bash
git clone https://github.com/yourusername/dr_agentic_ai.git
cd dr_agentic_ai
```

Or download and extract the ZIP file, then navigate to the folder.

#### Step 4: Create Virtual Environment
```bash
# Windows
python -m venv venv

# Linux/Mac
python3 -m venv venv
```

**What this does:** Creates an isolated Python environment to avoid package conflicts.

#### Step 5: Activate Virtual Environment
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

**You should see `(venv)` prefix in your terminal.**

#### Step 6: Install Core Dependencies (Quick Method)
```bash
pip install streamlit torch torchvision pillow opencv-python matplotlib numpy
```

**What each package does:**
- `streamlit` - Web application framework
- `torch` - PyTorch deep learning library
- `torchvision` - Computer vision models and transforms
- `pillow` - Image loading and processing
- `opencv-python` - Image manipulation and heatmap generation
- `matplotlib` - Visualization (optional for training plots)
- `numpy` - Numerical computing

#### Step 7: Install All Dependencies from requirements.txt
```bash
pip install -r requirements.txt
```

This ensures all packages including `openai` and `markdown` are installed.

#### Step 8: Download IDRiD Dataset from Kaggle

**Dataset Name:** Indian Diabetic Retinopathy Image Dataset (IDRiD)  
**Source:** Kaggle  
**Link:** [IDRiD Dataset on Kaggle](https://www.kaggle.com/datasets/mariaherrerot/indian-diabetic-retinopathy-image-dataset)

##### Download Process:

1. **Create Kaggle Account** (if you don't have one):
   - Visit [Kaggle.com](https://www.kaggle.com/)
   - Sign up for free account

2. **Download the Dataset**:
   - Go to [IDRiD Dataset](https://www.kaggle.com/datasets/mariaherrerot/indian-diabetic-retinopathy-image-dataset)
   - Click **"Download"** button (requires Kaggle login)
   - File size: ~500MB (compressed)
   - Downloaded as: `archive.zip` or `indian-diabetic-retinopathy-image-dataset.zip`

3. **Extract the Dataset**:
   - Extract the ZIP file
   - You'll get folders containing retinal fundus images

4. **Organize Files in Project Directory**:
   ```
   dr_agentic_ai/
   ├── train/                      # Create this folder
   │   ├── IDRiD_001.jpg          # 413 training images
   │   ├── IDRiD_002.jpg
   │   ├── IDRiD_003.jpg
   │   └── ... (413 images total)
   │
   ├── test/                       # Create this folder
   │   ├── IDRiD_001.jpg          # 103 test images
   │   ├── IDRiD_002.jpg
   │   ├── IDRiD_003.jpg
   │   └── ... (103 images total)
   │
   ├── train_labels.csv            # Training labels file
   └── test_labels.csv             # Test labels file
   ```

5. **Create Label Files**:
   
   **train_labels.csv** format:
   ```csv
   Image name,Retinopathy grade,Risk of macular edema
   IDRiD_001,4,0
   IDRiD_002,4,1
   IDRiD_003,4,0
   IDRiD_004,4,0
   IDRiD_005,4,1
   ...
   ```
   
   **test_labels.csv** format:
   ```csv
   Image name,Retinopathy grade,Risk of macular edema
   IDRiD_001,4,0
   IDRiD_002,4,1
   IDRiD_003,4,0
   IDRiD_004,4,0
   IDRiD_005,4,1
   ...
   ```

##### Dataset Details:

**What We Downloaded:**
- **Total Images:** 516 high-resolution retinal fundus photographs
- **Training Set:** 413 images for model training
- **Test Set:** 103 images for model evaluation
- **Image Format:** JPG/JPEG
- **Resolution:** High-quality retinal scans (varies by image)
- **Labels:** CSV files with DR severity grades and macular edema risk

**Label Structure:**
| Column | Description | Values |
|--------|-------------|--------|
| **Image name** | Filename without extension | IDRiD_001, IDRiD_002, etc. |
| **Retinopathy grade** | DR severity level | 0, 1, 2, 3, 4 |
| **Risk of macular edema** | Macular edema risk | 0, 1, 2 |

**Retinopathy Grade Mapping:**
- **0** = No DR (No apparent retinopathy)
- **1** = Mild NPDR (Microaneurysms only)
- **2** = Moderate NPDR (More than microaneurysms)
- **3** = Severe NPDR (Extensive hemorrhages, venous beading, IRMA)
- **4** = Proliferative DR (Neovascularization, vitreous hemorrhage)

**Dataset Statistics:**
```
Training Set Distribution:
- No DR (0):          X images
- Mild (1):           X images
- Moderate (2):       X images
- Severe (3):         X images
- Proliferative (4):  X images
Total: 413 images

Test Set Distribution:
- No DR (0):          X images
- Mild (1):           X images
- Moderate (2):       X images
- Severe (3):         X images
- Proliferative (4):  X images
Total: 103 images
```

**Important Notes:**
- ✅ Dataset is **publicly available** on Kaggle
- ✅ Images are **anonymized** patient data
- ✅ Used for **research and educational purposes**
- ✅ Original source: **Indian Diabetic Retinopathy Image Dataset**
- ⚠️ Ensure proper **file naming** matches CSV labels
- ⚠️ Keep **original image quality** - don't compress further

#### Step 9: Configure OpenRouter API Key
Create `.streamlit/secrets.toml` file:
```toml
OPENAI_API_KEY = "your-openrouter-api-key-here"
```

**Get your API key:**
1. Visit [OpenRouter.ai](https://openrouter.ai/)
2. Sign up and generate an API key
3. Add credits to your account (~$5 recommended)

#### Step 10: Train the Model
```bash
python train.py
```

**What this does:**
- Loads training images from `train/` folder
- Reads labels from `train_labels.csv`
- Trains ResNet50 model for 5 epochs (configurable)
- Saves trained model to `models/dr_resnet50.pth`

**Expected output:**
```
Epoch 1/5: Loss: 1.234, Accuracy: 65%
Epoch 2/5: Loss: 0.987, Accuracy: 72%
...
Model saved to models/dr_resnet50.pth
```

**Training time:** ~30-60 minutes (depends on GPU/CPU)

#### Step 11: Test the Model
```bash
python test.py
```

**What this does:**
- Loads test images from `test/` folder
- Evaluates model performance
- Generates confusion matrix and metrics

**Expected output:**
```
Test Accuracy: 85.4%
Precision: 0.87
Recall: 0.85
F1-Score: 0.86
```

#### Step 12: Run the Application
```bash
streamlit run app.py
```

**What this does:**
- Starts the Streamlit web server
- Opens browser at `http://localhost:8501`
- Loads the trained model
- Provides interactive UI for image upload and analysis

**You should see:**
```
You can now view your Streamlit app in your browser.

Local URL: http://localhost:8501
Network URL: http://192.168.x.x:8501
```

### Quick Start (If Model Already Trained)
```bash
# 1. Activate environment
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# 2. Run the app
streamlit run app.py
```

### Troubleshooting

| Issue | Solution |
|-------|----------|
| `python: command not found` | Add Python to PATH or use full path |
| `torch installation fails` | Install CPU version: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` |
| `Model not found` | Run `python train.py` first to train the model |
| `API key error` | Check `.streamlit/secrets.toml` file exists and has valid key |
| `Out of memory during training` | Reduce batch size in `train.py` (line ~50) |

---

## 🚀 Usage

### Using the Application

1. **Start the Streamlit server:**
```bash
streamlit run app.py
```

2. **Access the web interface:**
   - Open your browser to `http://localhost:8501`

3. **Upload and Analyze:**
   - Click "Browse files" or drag-and-drop a retinal image
   - Supported formats: JPG, JPEG, PNG (Max 200MB)
   - Wait for automatic analysis (2-5 seconds)

4. **View Results:**
   - **Original Image**: Your uploaded retinal scan
   - **Grad-CAM Heatmap**: Visual explanation of AI decision with color overlay
   - **DR Stage Indicator**: Interactive severity level circles with confidence
   - **Detailed Analysis**: Automated feature descriptions from heatmap analysis
   - **🤖 Agentic AI Diagnostic Analysis**: Comprehensive AI-powered analysis including:
     - Classification reasoning with detected features
     - Feature localization and spatial distribution
     - Confidence and uncertainty interpretation
     - Autonomous clinical recommendations
     - Risk stratification for patient management

5. **Analyze Another Image:**
   - Click "🔁 Analyze Another Image" button to upload a new scan

### Command Reference

| Command | Purpose | When to Use |
|---------|---------|-------------|
| `python train.py` | Train the model | After downloading dataset, before first use |
| `python test.py` | Evaluate model | After training to check performance |
| `streamlit run app.py` | Launch web app | To use the diagnostic tool |
| `venv\Scripts\activate` | Activate environment | Before running any Python commands |
| `pip install -r requirements.txt` | Install dependencies | Initial setup or after updates |

---

## 🧠 Model Details

### ResNet50 Architecture
- **Base Model**: ResNet50 (Residual Network with 50 layers)
- **Pre-training**: ImageNet weights for transfer learning
- **Modification**: Custom fully connected layer for 5-class classification
- **Input Size**: 224×224×3 RGB images
- **Output**: 5-class probability distribution

### Training Configuration
```python
Optimizer: Adam
Learning Rate: 0.001
Batch Size: 32
Epochs: 5 (configurable)
Loss Function: Cross-Entropy Loss
```

### DR Classification Stages
| Stage | Label | Description |
|-------|-------|-------------|
| 0 | No DR | No signs of diabetic retinopathy |
| 1 | Mild | Microaneurysms only |
| 2 | Moderate | More than microaneurysms, less than severe |
| 3 | Severe | Extensive hemorrhages, venous beading, IRMA |
| 4 | Proliferative | Neovascularization, vitreous hemorrhage |

### Grad-CAM Explainability
- **Target Layer**: ResNet50 Layer 4 (final convolutional layer)
- **Method**: Gradient-weighted Class Activation Mapping
- **Output**: Heatmap showing regions of interest
- **Overlay**: 50% heatmap + 50% original image

---

## 📊 Dataset

### Dataset Used in This Project

**Primary Dataset:** Indian Diabetic Retinopathy Image Dataset (IDRiD)

#### Overview
- **Source:** Kaggle
- **Link:** [IDRiD Dataset](https://www.kaggle.com/datasets/mariaherrerot/indian-diabetic-retinopathy-image-dataset)
- **Total Images:** 516 high-resolution retinal fundus photographs
- **Training Images:** 413
- **Test Images:** 103
- **Image Format:** JPG/JPEG
- **Purpose:** DR severity classification and macular edema detection

#### What We Downloaded
```
Downloaded Files:
├── Retinal Images (516 total)
│   ├── Training set: 413 images
│   └── Test set: 103 images
│
└── Label Files (CSV format)
    ├── train_labels.csv (413 rows)
    └── test_labels.csv (103 rows)
```

#### Dataset Setup Process

1. **Downloaded from Kaggle:**
   - Created Kaggle account
   - Downloaded compressed dataset (~500MB)
   - File: `indian-diabetic-retinopathy-image-dataset.zip`

2. **Extracted and Organized:**
   - Extracted ZIP file
   - Separated images into `train/` and `test/` folders
   - Placed CSV label files in root directory

3. **File Structure Created:**
   ```
   dr_agentic_ai/
   ├── train/              # 413 training images
   │   ├── IDRiD_001.jpg
   │   ├── IDRiD_002.jpg
   │   └── ...
   ├── test/               # 103 test images
   │   ├── IDRiD_001.jpg
   │   ├── IDRiD_002.jpg
   │   └── ...
   ├── train_labels.csv    # Training labels
   └── test_labels.csv     # Test labels
   ```

#### Label File Format

**CSV Structure:**
```csv
Image name,Retinopathy grade,Risk of macular edema
IDRiD_001,4,0
IDRiD_002,4,1
IDRiD_003,4,0
IDRiD_004,4,0
IDRiD_005,4,1
...
```

**Column Descriptions:**
- **Image name:** Filename without extension (e.g., IDRiD_001)
- **Retinopathy grade:** DR severity (0-4)
- **Risk of macular edema:** Edema risk level (0-2)

#### DR Grade Classification

| Grade | Label | Clinical Description | Features |
|-------|-------|---------------------|----------|
| **0** | No DR | No apparent retinopathy | Normal retina |
| **1** | Mild NPDR | Mild non-proliferative DR | Microaneurysms only |
| **2** | Moderate NPDR | Moderate non-proliferative DR | More than microaneurysms |
| **3** | Severe NPDR | Severe non-proliferative DR | Extensive hemorrhages, venous beading, IRMA |
| **4** | Proliferative DR | Proliferative diabetic retinopathy | Neovascularization, vitreous hemorrhage |

#### Dataset Characteristics

**Image Properties:**
- High-resolution retinal fundus photographs
- Captured using fundus cameras
- Shows optic disc, macula, and blood vessels
- Various lighting and quality conditions
- Anonymized patient data

**Clinical Annotations:**
- Graded by ophthalmology experts
- 5-stage DR severity classification
- Macular edema risk assessment
- Ground truth labels for supervised learning

**Usage in Project:**
- **Training:** 413 images used to train ResNet50 model
- **Testing:** 103 images used to evaluate model performance
- **Validation:** Split from training set during model training
- **Preprocessing:** Resized to 224×224, normalized with ImageNet stats

### Alternative Datasets (For Reference)

1. **Kaggle Diabetic Retinopathy Detection**
   - 35,000+ high-resolution retinal images
   - 5-stage DR classification
   - [Dataset Link](https://www.kaggle.com/c/diabetic-retinopathy-detection)

2. **APTOS 2019 Blindness Detection**
   - 3,662 retinal images
   - 5-stage severity grading
   - [Dataset Link](https://www.kaggle.com/c/aptos2019-blindness-detection)

3. **Messidor Dataset**
   - 1,200 eye fundus images
   - DR severity grades
   - [Dataset Link](http://www.adcis.net/en/third-party/messidor/)

### Data Preprocessing Pipeline

```python
# Image transformations applied during training and inference
transforms.Compose([
    transforms.Resize((224, 224)),        # Resize to ResNet50 input size
    transforms.ToTensor(),                 # Convert PIL to tensor
    transforms.Normalize(                  # Normalize with ImageNet stats
        mean=[0.485, 0.456, 0.406],       # RGB channel means
        std=[0.229, 0.224, 0.225]         # RGB channel std deviations
    )
])
```

**Preprocessing Steps:**
1. **Resize:** All images resized to 224×224 pixels
2. **Tensor Conversion:** PIL images converted to PyTorch tensors
3. **Normalization:** Pixel values normalized using ImageNet statistics
4. **Augmentation (Training only):** Random flips, rotations, brightness adjustments

### Dataset Citation

If you use the IDRiD dataset, please cite:
```
Indian Diabetic Retinopathy Image Dataset (IDRiD)
Available at: https://www.kaggle.com/datasets/mariaherrerot/indian-diabetic-retinopathy-image-dataset
```

---

## 📁 Project Structure

```
dr_agentic_ai/
│
├── 📄 Core Application Files
│   ├── app.py                      # Main Streamlit application (Orchestrator)
│   ├── model.py                    # ResNet50 model definition (Agent 1)
│   ├── explain.py                  # Grad-CAM implementation (Agent 2)
│   ├── train.py                    # Model training script
│   ├── test.py                     # Model evaluation script
│   ├── data_loader.py              # Dataset loading utilities
│   ├── requirements.txt            # Python dependencies
│   └── styles.css                  # Custom UI styling with CSS3 animations
│
├── 📊 Data Files
│   ├── train_labels.csv           # Training labels (413 images)
│   └── test_labels.csv            # Test labels (103 images)
│
├── 🗂️ Folders
│   ├── .streamlit/
│   │   └── secrets.toml           # API keys (not in repo)
│   │
│   ├── __pycache__/               # Python bytecode cache (auto-generated)
│   │
│   ├── models/
│   │   └── dr_resnet50.pth        # Trained model weights
│   │
│   ├── train/                      # Training images (413 retinal scans)
│   │   ├── IDRiD_001.jpg
│   │   ├── IDRiD_002.jpg
│   │   └── ... (413 images total)
│   │
│   └── test/                       # Test images (103 retinal scans)
│       ├── IDRiD_001.jpg
│       ├── IDRiD_002.jpg
│       └── ... (103 images total)
│
└── README.md                       # This file
```

### 📋 Folder Functions

| Folder | Purpose | Size | Used By |
|--------|---------|------|---------|
| **`.streamlit/`** | Configuration & API keys | - | `app.py` |
| **`__pycache__/`** | Python bytecode cache | Auto | All Python files |
| **`models/`** | Trained model storage | ~100MB | `app.py`, `train.py`, `test.py` |
| **`train/`** | Training dataset | 413 images | `train.py`, `data_loader.py` |
| **`test/`** | Testing dataset | 103 images | `test.py`, `data_loader.py` |

---

## 🎨 UI/UX Features & Animations

### Agentic AI Analysis Section
The diagnostic analysis section features cutting-edge CSS3 animations:

#### Visual Effects
- **🌊 Pulsing Glow Animation**: Container breathes with blue glow (3s cycle)
- **✨ Shimmer Effect**: Light sweep animation across the container
- **📍 Slide-in Transitions**: Content slides from left with staggered timing
- **🎯 Interactive Hover States**: All elements respond to user interaction

#### Component Animations
| Element | Animation | Effect |
|---------|-----------|--------|
| **Container** | `aiPulse` | Breathing glow effect with box-shadow |
| **Heading** | `aiGlow` | Text shadow pulsing animation |
| **Robot Icon** | `iconFloat` | Floating animation with glowing border |
| **Content** | `slideInFromLeft` | Smooth entrance from left |
| **List Items** | Hover transform | Slide right + glow on hover |
| **Paragraphs** | Hover highlight | Background change + border glow |

#### Color Scheme
- **Primary**: `#42A5F5` (Light Blue)
- **Secondary**: `#1E88E5` (Dark Blue)
- **Accent**: `#60A5FA` (Sky Blue)
- **Background**: Gradient from `rgba(15, 52, 96, 0.6)` to `rgba(22, 33, 62, 0.7)`

#### Performance Optimizations
- **GPU-Accelerated**: All animations use `transform` and `opacity`
- **60 FPS**: Smooth animations with cubic-bezier easing
- **Responsive**: Mobile-optimized with media queries
- **Backdrop Blur**: 10px blur for depth effect

### Severity Indicator
- **Interactive Circles**: 5 circular indicators for DR stages
- **Color-Coded**: Each stage has a unique color
- **Hover Effects**: Scale animation (1.1x) with glow
- **Active State**: Highlighted with border and full color

### Image Display
- **Side-by-Side Layout**: Original image + Grad-CAM heatmap
- **Hover Zoom**: Images scale on hover (1.03x)
- **Smooth Transitions**: All interactions use cubic-bezier easing
- **Caption Styling**: Uppercase text with animated underline

---

## 📈 Results & Performance

### Model Metrics (Example)
```
Accuracy: 85-90% (depends on training data)
Precision: 0.87
Recall: 0.85
F1-Score: 0.86
```

### Inference Speed
- **CPU**: ~2-3 seconds per image
- **GPU**: ~0.5-1 second per image

### Explainability & AI Analysis
- **Grad-CAM Generation**: <1 second
- **Agentic AI Analysis**: 2-5 seconds (LLM-powered, depends on API)
- **UI Animations**: Hardware-accelerated CSS3 (60fps)

---

## 🔮 Future Enhancements

### Planned Features
- [ ] **Multi-Agent Collaboration**: Enhanced agent communication and decision fusion
- [ ] **Multi-Model Ensemble**: Combine multiple CNN architectures (EfficientNet, Vision Transformers)
- [ ] **Advanced LLMs**: Integration with GPT-4, Claude, or Gemini for deeper analysis
- [ ] **Agent Memory System**: Persistent learning from previous diagnoses
- [ ] **Real-time Monitoring**: Track patient progression over time with trend analysis
- [ ] **Mobile Application**: iOS/Android deployment with offline capabilities
- [ ] **DICOM Support**: Medical imaging standard compatibility
- [ ] **Multi-language Support**: Internationalization for global accessibility
- [ ] **Batch Processing**: Analyze multiple images simultaneously
- [ ] **Enhanced Report Generation**: PDF export with detailed AI analysis and visualizations
- [ ] **Doctor Dashboard**: Patient management system with AI insights
- [ ] **Federated Learning**: Privacy-preserving collaborative training across institutions
- [ ] **Voice Interface**: Natural language interaction with the AI agent

### Research Directions
- **Attention Mechanisms**: Transformer-based architectures
- **Few-shot Learning**: Reduce data requirements
- **Active Learning**: Intelligent data labeling
- **Uncertainty Quantification**: Confidence calibration

---

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## ⚠️ Disclaimer

**This AI tool is for educational and research purposes only.**

- Not a substitute for professional medical advice, diagnosis, or treatment
- Always consult qualified healthcare professionals for medical decisions
- Not FDA approved or clinically validated
- Use at your own risk

---

## 👥 Authors

- **Your Name** - *Initial work* - [YourGitHub](https://github.com/yourusername)

---

## 🙏 Acknowledgments

- **ResNet Architecture**: Kaiming He et al. (Microsoft Research)
- **Grad-CAM**: Ramprasaath R. Selvaraju et al.
- **OpenRouter**: LLM API infrastructure
- **Streamlit**: Web application framework
- **PyTorch**: Deep learning framework
- **Kaggle**: Diabetic retinopathy datasets

---

## 🆕 Recent Updates

### Version 2.0 - Agentic AI Framework Enhancement

#### Core Changes
1. **Autonomous Clinical Reasoning**
   - Shifted from generic clinical interpretation to AI-driven autonomous analysis
   - Updated LLM prompt to focus on classification reasoning and feature detection
   - Added 5-point structured analysis: reasoning, localization, confidence, recommendations, risk

2. **Enhanced UI/UX with CSS3 Animations**
   - Added pulsing glow effects on AI analysis container
   - Implemented shimmer animation for visual appeal
   - Created slide-in transitions for all content elements
   - Added interactive hover states for paragraphs and list items
   - Designed floating robot icon with glow animation

3. **Markdown to HTML Conversion**
   - Added `markdown` package for proper content rendering
   - Enabled CSS styling on AI-generated content (headings, lists, bold text)
   - Improved readability with formatted HTML output

4. **Updated Analysis Structure**
   - **Before**: Generic medical interpretation
   - **After**: Explainable AI analysis with autonomous decision-making
   
   | Old Structure | New Structure |
   |---------------|---------------|
   | Detailed interpretation | Classification Reasoning |
   | Pathophysiology | Feature Localization |
   | Clinical significance | Confidence & Uncertainty Analysis |
   | Recommended next steps | Autonomous Recommendations |
   | Patient counseling | Risk Stratification |

#### Technical Improvements
- Added `markdown` dependency to `requirements.txt`
- Updated system prompt for LLM to emphasize autonomous AI agent role
- Enhanced CSS with 10+ new animation keyframes
- Implemented GPU-accelerated animations for 60fps performance
- Added responsive design for mobile devices

---

## 📞 Contact

For questions or collaboration:
- **Email**: shreyashs5757@gmail.com
- **LinkedIn**: [shreyas](https://linkedin.com/in/shreyas)
- **GitHub**: [shreyas](https://github.com/shreyas)

---

## 📚 References

1. He, K., et al. (2016). "Deep Residual Learning for Image Recognition"
2. Selvaraju, R. R., et al. (2017). "Grad-CAM: Visual Explanations from Deep Networks"
3. Gulshan, V., et al. (2016). "Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy"
4. American Academy of Ophthalmology. "Diabetic Retinopathy Preferred Practice Pattern"

---

<div align="center">

**⭐ Star this repository if you find it helpful!**

Made with ❤️ for advancing AI in healthcare

</div>
