# 🔐 Keystroke Dynamics Authentication System

A biometric authentication system that identifies users based on their unique typing patterns (keystroke dynamics).

## 📋 Project Overview

This project implements multiple machine learning models to authenticate users based on their typing rhythm while typing a fixed password. It includes:

- **Statistical methods** (Manhattan Distance)
- **Machine Learning** (Random Forest, SVM)
- **Deep Learning** (LSTM)
- **Web UI** (Streamlit app with real-time capture)
- **Real-world deployment** with model persistence

### Key Results
- **Random Forest Binary Authentication**: 99.24% accuracy (EER = 0.0076)
- **Random Forest Multi-class (52 users)**: 93.44% accuracy
- **SVM Binary**: 97-98% accuracy
- **Manhattan Distance**: 85% accuracy

---

## 📁 Project Structure

```
keystroke-authentication-system/
├── keystroke-project.ipynb          # Main ML pipeline & experiments
├── keystroke_auth_app.py             # Streamlit web application
├── keystroke_processor.py            # Feature extraction from keystrokes
├── keystroke_capture_test.html       # Browser-based keystroke capture tool
├── Data/
│   └── DSL-StrongPasswordData.csv    # Dataset (52 users, 20,400 samples)
├── models/
│   ├── random_forest_model.pkl       # Trained Random Forest (multi-class)
│   ├── label_encoder.pkl             # User label encoding
│   └── scaler.pkl                    # Feature scaling
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore rules
├── REAL_TYPING_GUIDE.md              # Guide for real-time authentication
└── README.md                          # This file
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/DROP5136/keystroke-authentication-system.git
cd keystroke-authentication-system
```

### 2. Set Up Environment
```bash
# Create conda environment (Python 3.13)
conda create -n keystroke_env python=3.13
conda activate keystroke_env

# Install dependencies
pip install -r requirements.txt
```

### 3. Download Dataset
- Download `DSL-StrongPasswordData.csv` from [Kaggle](https://www.kaggle.com/datasets/onurtunali/keystroke-dynamics-benchmark-data-set)
- Place in `Data/` folder

### 4. Run the Jupyter Notebook
```bash
jupyter notebook keystroke-project.ipynb
```

Run cells sequentially from top to bottom:
1. Load and explore dataset
2. Statistical methods (Manhattan Distance)
3. Random Forest training (binary & multi-class)
4. SVM training
5. LSTM models
6. Save models for deployment

### 5. Launch Streamlit App
```bash
streamlit run keystroke_auth_app.py
```
Visit: `http://localhost:8502`

---

## 📊 Dataset Information

- **Size**: 20,400 rows × 34 columns
- **Users**: 52 (51 original + 1 "lakshay")
- **Password**: `.tie5Roanl` (fixed for all)
- **Features**: 31 timing measurements
  - 11 hold times (H.period, H.t, etc.)
  - 10 down-down latencies (DD.period.t, etc.)
  - 10 up-down latencies (UD.period.t, etc.)

### Feature Types
- **H.* (Hold Time)**: How long each key is pressed
- **DD.* (Down-Down)**: Time between consecutive key presses
- **UD.* (Up-Down)**: Flight time between keys

---

## 🤖 Models Implemented

### 1. Manhattan Distance (Baseline)
- Simple distance-based classifier
- EER: 0.1528 (85% accuracy)
- Best for: Lightweight, resource-constrained devices

### 2. Random Forest ⭐ **WINNER**
- 300 decision trees ensemble
- **Binary**: 99.24% accuracy
- **Multi-class**: 93.44% accuracy
- Best for: Production deployment

### 3. Support Vector Machine (SVM)
- RBF kernel for non-linear boundaries
- Binary: 97-98% accuracy
- Multi-class: 86.90% accuracy
- Best for: Theoretical foundation, backup model

### 4. LSTM (Deep Learning)
- Captures temporal patterns in keystroke sequences
- Expected accuracy: 95-97% (binary)
- **Note**: Requires Python 3.11 or lower (TensorFlow incompatible with 3.13)
- Best for: Long sequences, massive datasets

---

## 🔄 Key Concepts

### Binary Classification (Authentication)
**Question**: "Are you the person you claim to be?"

- One model per user
- Output: YES/NO (probability 0-1)
- Use case: Login verification
- 52 models trained (one per user)

### Multi-Class Classification (Identification)
**Question**: "Which user (out of 52) typed this?"

- Single model for all users
- Output: User ID (0-51)
- Use case: Unknown user identification, forensics
- 1 model trained

---

## 📈 Preprocessing Pipeline

1. **Feature Extraction**: Extract 31 timing features
2. **Label Encoding**: Convert user IDs to integers (0-51)
3. **Scaling** (LSTM only): StandardScaler (mean=0, std=1)
4. **Reshaping** (LSTM only): From (samples, 31) to (samples, 31, 1)
5. **One-Hot Encoding** (LSTM only): For softmax classification
6. **Train-Test Split**: 80/20 with stratification

---

## 📊 Evaluation Metrics

- **EER (Equal Error Rate)**: Balance between false accepts and false rejects
- **ROC Curve**: Trade-off between True Accept Rate and False Accept Rate
- **Confusion Matrix**: Per-class performance breakdown
- **Precision/Recall/F1**: For multi-class evaluation

---

## 🌐 Web Application

### Features
- Real-time keystroke capture (HTML + JavaScript)
- Live typing visualization
- Confidence score display
- Authentication history
- Demo mode with dataset samples

### Deployment
Models saved for production:
- `random_forest_model.pkl`: Multi-class Random Forest
- `label_encoder.pkl`: User label mapping
- `scaler.pkl`: Feature scaling

---

## 📝 Files to Ignore (in .gitignore)

```
# Large data files
Data/DSL-StrongPasswordData.csv

# Binary model files (regenerate from notebook)
models/*.pkl

# Cache and temporary
__pycache__/
.ipynb_checkpoints/
.streamlit/

# IDE and OS
.vscode/
.idea/
.DS_Store
```

---

## 📥 Files to Upload (in Git)

```
✅ Notebook code (keystroke-project.ipynb)
✅ Application code (keystroke_auth_app.py, keystroke_processor.py)
✅ HTML tools (keystroke_capture_test.html)
✅ Documentation (README.md, REAL_TYPING_GUIDE.md)
✅ Requirements (requirements.txt)
✅ Configuration (.gitignore)
```

---

## 🔧 Installation from Requirements

```bash
# Install all dependencies
pip install -r requirements.txt

# For LSTM support (Python 3.11 only)
pip install tensorflow==2.13.0 keras==2.13.0
```

---

## 📚 Additional Resources

- [DSL Keystroke Dataset](https://www.kaggle.com/datasets/onurtunali/keystroke-dynamics-benchmark-data-set)
- [Keystroke Dynamics - Wikipedia](https://en.wikipedia.org/wiki/Keystroke_dynamics)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 🤝 Contributing

Feel free to:
- Improve model accuracy
- Add new ML algorithms
- Enhance the web UI
- Optimize feature extraction
- Add more evaluation metrics

---

## ⚠️ Important Notes

1. **Python Version**: Project uses Python 3.13
   - LSTM/TensorFlow need Python 3.11 or lower
   - Other models work fine with 3.13

2. **Models Are Trained**: Pre-trained models included
   - Can regenerate by running notebook cells
   - Takes ~20 minutes for full training

3. **Data Privacy**: Dataset is public research data
   - For production: Use real user data
   - Implement proper consent/privacy measures

4. **Performance**: Results are on public dataset
   - Real-world performance may vary
   - Requires user enrollment (50-100 samples)

---

## 📄 License

[Add your license here]

---

## 👤 Author

**Your Name** - Keystroke Authentication System
- GitHub: [@DROP5136](https://github.com/DROP5136)

---

**Last Updated**: February 14, 2026
"# keystroke-authentication-system" 
