# Responsible AI & Resource Optimization Prototype

![Version](https://img.shields.io/badge/version-1.1.0-blue)
![Tech](https://img.shields.io/badge/Tech-JS%20|%20TF.js%20|%20Chart.js-green)

A lightweight, browser-based dashboard designed to audit datasets for bias and optimize machine learning resource consumption. Built for the **Responsible AI and Resource Optimization** hackathon.

## 🌟 Features

- **Dataset Audit**: Upload CSV/JSON to view structure and statistics.
- **Bias Detection**: Severity-based detection of Gender, Age, and Category imbalances.
- **Visual Analytics**: Interactive distribution charts using Chart.js.
- **Resource HUD**: Real-time tracking of memory usage, execution time, and model parameters.
- **Model Comparison**: Evaluate Logistic Regression vs. Neural Networks using TensorFlow.js.
- **Smart Optimizer**: Context-aware suggestions to improve model ethics and efficiency.

## 🛠️ Technology Stack

- **HTML5/CSS3**: Modern responsive UI with a dark-mode aesthetic.
- **JavaScript (ES6)**: Modular architecture for clean, maintainable code.
- **TensorFlow.js**: Client-side machine learning (Privacy-preserving).
- **Chart.js**: High-performance data visualizations.

## 🚀 Quick Start

### 1. Prerequisites
- A modern web browser (Chrome, Edge, or Firefox).
- A local web server (required for ES Modules).

### 2. Installation
Clone or download this repository to your local machine.

### 3. Running the Project
Since the project uses ES Modules, you must serve it via a server:

**Using Python:**
```bash
python -m http.server 8000
```
Then navigate to `http://localhost:8000`.

**Using VS Code:**
Right-click `index.html` and select **"Open with Live Server"**.

## 📊 Usage Instructions

1. **Load Data**: Click "Upload CSV" or use the ✨ **Load Demo Dataset** button for an instant setup.
2. **Review Bias**: Check the "Bias Detection" panel for color-coded severity warnings.
3. **Compare Models**: Select a model type and click **Train**. Compare the Training Time and Model Size metrics.
4. **Implement Tips**: Follow the suggestions in the "Optimization Tips" list to refine your AI pipeline.

## 📄 License
This project is open-source under the MIT License.

---
*Built with ❤️ for the Responsible AI Hackathon.*
