# 🚀 Quick Setup Commands Reference

This document contains all the commands used to set up and run the Diabetic Retinopathy Agentic AI project.

## 📋 Prerequisites
- Python 3.10.6
- ~2GB disk space
- Internet connection for package downloads

---

## 🔧 Complete Setup Commands (Windows)

### 1. Verify Python Installation
```cmd
python --version
```
**Expected Output:** `Python 3.10.6`

### 2. Install/Upgrade Streamlit
```cmd
pip install streamlit==1.48.0
pip install --upgrade streamlit==1.48.0
```

### 3. Verify Streamlit
```cmd
streamlit --version
```
**Expected Output:** `Streamlit, version 1.48.0`

### 4. Create Virtual Environment
```cmd
python -m venv venv
```

### 5. Install Core Dependencies (Quick)
```cmd
pip install streamlit torch torchvision pillow opencv-python matplotlib numpy
```

### 6. Activate Virtual Environment
```cmd
venv\Scripts\activate
```
**Note:** You should see `(venv)` prefix in your terminal

### 7. Navigate to Project Directory
```cmd
cd E:\dr_agentic_ai
```

### 8. Install All Requirements
```cmd
pip install -r requirements.txt
```

### 9. Download Dataset
- Visit: https://www.kaggle.com/datasets/mariaherrerot/indian-diabetic-retinopathy-image-dataset
- Download and extract to:
  - `train/` folder (413 images)
  - `test/` folder (103 images)
  - `train_labels.csv`
  - `test_labels.csv`

### 10. Configure API Key
Create `.streamlit/secrets.toml`:
```toml
OPENAI_API_KEY = "your-openrouter-api-key-here"
```

### 11. Train the Model
```cmd
python train.py
```
**Time:** ~30-60 minutes  
**Output:** `models/dr_resnet50.pth`

### 12. Test the Model
```cmd
python test.py
```
**Output:** Accuracy, Precision, Recall, F1-Score

### 13. Run the Application
```cmd
streamlit run app.py
```
**Access:** http://localhost:8501

---

## 🐧 Linux/Mac Commands

### Activate Virtual Environment
```bash
source venv/bin/activate
```

### All Other Commands
Same as Windows, just use forward slashes for paths.

---

## 🔄 Daily Usage (After Initial Setup)

```cmd
# 1. Navigate to project
cd E:\dr_agentic_ai

# 2. Activate environment
venv\Scripts\activate

# 3. Run the app
streamlit run app.py
```

---

## 📦 Package Versions

| Package | Version | Purpose |
|---------|---------|---------|
| Python | 3.10.6 | Core language |
| Streamlit | 1.48.0 | Web framework |
| PyTorch | Latest | Deep learning |
| TorchVision | Latest | Computer vision |
| OpenCV | Latest | Image processing |
| Pillow | Latest | Image handling |
| NumPy | Latest | Numerical computing |
| Matplotlib | Latest | Visualization |
| OpenAI | Latest | LLM API |
| Markdown | Latest | HTML conversion |

---

## 🛠️ Troubleshooting Commands

### Check Python Path
```cmd
where python
```

### Check Installed Packages
```cmd
pip list
```

### Reinstall Requirements
```cmd
pip install -r requirements.txt --force-reinstall
```

### Clear Cache and Reinstall
```cmd
pip cache purge
pip install -r requirements.txt
```

### Install PyTorch CPU Version (if GPU fails)
```cmd
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Check Streamlit Installation
```cmd
streamlit hello
```

---

## 📊 Dataset Information

### IDRiD Dataset Structure
```
train_labels.csv format:
Image name, Retinopathy grade, Risk of macular edema
IDRiD_001, 4, 0
IDRiD_002, 4, 1
...
```

### DR Grade Mapping
- **0** = No DR
- **1** = Mild NPDR
- **2** = Moderate NPDR
- **3** = Severe NPDR
- **4** = Proliferative DR

### Dataset Statistics
- **Training Images:** 413
- **Test Images:** 103
- **Total:** 516 retinal fundus images
- **Source:** Indian Diabetic Retinopathy Image Dataset (IDRiD)

---

## 🎯 Command Execution Order

```
1. python --version                          ✓ Verify Python
2. pip install streamlit==1.48.0            ✓ Install Streamlit
3. streamlit --version                       ✓ Verify Streamlit
4. python -m venv venv                       ✓ Create environment
5. venv\Scripts\activate                     ✓ Activate environment
6. pip install [packages]                    ✓ Install dependencies
7. pip install -r requirements.txt           ✓ Install all requirements
8. [Download dataset from Kaggle]            ✓ Get training data
9. [Create .streamlit/secrets.toml]          ✓ Configure API
10. python train.py                          ✓ Train model
11. python test.py                           ✓ Test model
12. streamlit run app.py                     ✓ Launch application
```

---

## 💡 Tips

1. **Always activate virtual environment** before running Python commands
2. **Keep API key secure** - never commit secrets.toml to Git
3. **GPU recommended** for faster training (but CPU works fine)
4. **Batch size** can be reduced if you run out of memory
5. **Model training** is one-time - reuse the saved model
6. **Streamlit auto-reloads** when you edit code files

---

## 🔗 Useful Links

- **Python 3.10.6:** https://www.python.org/downloads/release/python-3106/
- **Streamlit Docs:** https://docs.streamlit.io/
- **PyTorch Docs:** https://pytorch.org/docs/
- **IDRiD Dataset:** https://www.kaggle.com/datasets/mariaherrerot/indian-diabetic-retinopathy-image-dataset
- **OpenRouter:** https://openrouter.ai/

---

**Last Updated:** October 23, 2025  
**Project:** Agentic AI Framework for Diabetic Retinopathy Classification
