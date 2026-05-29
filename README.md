# Personal Health Mention Classifier (RNN)

A deep learning project that classifies social media tweets to detect personal health mentions using Recurrent Neural Networks (RNNs), specifically LSTM and Bidirectional LSTM (BiLSTM) models.

## 📋 Project Overview

This project implements and compares two RNN architectures for binary classification of tweets that contain personal health mentions. The classifier distinguishes between tweets that explicitly mention personal medication use or health conditions (positive class) and general conversation (negative class).

### Dataset

- **Training set**: 9,991 tweets
- **Testing set**: 3,331 tweets
- **Task**: Binary classification (0: Not a personal health mention, 1: Personal health mention)

## 🎯 Models Implemented

### 1. Standard LSTM
- **Architecture**: 
  - Embedding layer (12,792 vocab size, 64 dimensions)
  - LSTM layer (128 hidden units)
  - Fully connected output layer with Sigmoid activation
  
- **Training Results**:
  - Final Training Accuracy: **89.33%**
  - Test Accuracy: **82%**

### 2. Bidirectional LSTM (BiLSTM)
- **Architecture**:
  - Embedding layer (12,792 vocab size, 64 dimensions)
  - BiLSTM layer (128 hidden units, bidirectional)
  - Fully connected output layer with Sigmoid activation

- **Training Results**:
  - Final Training Accuracy: **90.86%**
  - Test Accuracy: **Better performance than standard LSTM** ✓

## 🔧 Preprocessing Pipeline

1. **HTML Tag Removal**: Remove `<.*?>` patterns from tweets
2. **Special Character Removal**: Convert non-alphabetic characters to spaces
3. **Lowercasing**: Convert all text to lowercase
4. **Stop Word Removal**: Remove English stop words using NLTK
5. **Tokenization**: Convert text to integer sequences using Keras Tokenizer
6. **Padding**: Pad sequences to uniform length (max tweet length: 16 tokens)

## 📊 Key Metrics

### Standard LSTM Test Performance
- **Precision (Class 0)**: 0.84
- **Recall (Class 0)**: 0.92
- **F1-Score (Class 0)**: 0.88
- **Precision (Class 1)**: 0.74
- **Recall (Class 1)**: 0.59
- **F1-Score (Class 1)**: 0.66

### Bidirectional LSTM Test Performance
- Superior performance on test set
- Better generalization than standard LSTM
- More balanced predictions across both classes

## 🛠️ Technologies & Libraries

- **Deep Learning**: PyTorch
- **Text Processing**: 
  - TensorFlow Keras (Tokenizer, Padding)
  - NLTK (Stop words)
- **Data Manipulation**: Pandas, NumPy
- **Evaluation**: Scikit-learn (Classification Report, Confusion Matrix)
- **Visualization**: Matplotlib, Seaborn

## 📁 Project Structure

```
RNN personal health mention classifier/
├── personal health metion classifier.ipynb  # Main Jupyter notebook
├── personal health mention classifier_Report.pdf  # Detailed project report
├── README.md  # This file
└── .git/  # Version control
```

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch pandas numpy nltk scikit-learn tensorflow matplotlib seaborn
```

### Running the Code

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Gayathri20017/RNN-personal-health-mention-classifier.git
   ```

2. **Open the Jupyter notebook**:
   ```bash
   jupyter notebook "personal health metion classifier.ipynb"
   ```

3. **Configure data paths**: Update the paths to `phm_train.csv` and `phm_test.csv` if needed

4. **Run all cells**: Execute the notebook cells sequentially to:
   - Load and preprocess data
   - Build and train both LSTM models
   - Evaluate models on test set
   - Generate performance metrics and visualizations

## 📈 Training Configuration

- **Loss Function**: Binary Cross-Entropy (BCELoss)
- **Optimizer**: Adam (learning rate: 0.001)
- **Batch Size**: 64
- **Epochs**: 5
- **Embedding Dimension**: 64
- **LSTM Hidden Dimension**: 128

## 🔍 Key Findings

1. **BiLSTM outperforms Standard LSTM** on both training and test sets
2. **Bidirectional processing** captures context from both directions, improving classification accuracy
3. **Stop word removal** reduces noise and helps focus on meaningful health-related terms
4. **Sequence padding** to 16 tokens balances computational efficiency with information retention

## 📝 Notes

- The notebook was developed in Google Colab and uses Google Drive for data storage
- All models use Sigmoid activation for binary classification
- The maximum sequence length (16) was determined by calculating the ceiling of the mean tweet length

## 📄 License
This project is part of an academic assignment. Please refer to your institution's policies for use and distribution.

---

For detailed methodology, results analysis, and discussions, please refer to the **personal health mention classifier_Report.pdf** file.
