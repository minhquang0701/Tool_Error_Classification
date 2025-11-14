# LLM Tool-Use Error Classifier

A deep learning project for classifying errors in Large Language Model (LLM) tool-use/function-calling scenarios. This project fine-tunes Llama-3.2-3B to classify tool calls into 8 distinct error categories, enabling better error detection and debugging in LLM agent systems.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Error Categories](#error-categories)
- [Installation](#installation)
- [Usage](#usage)
- [Project Milestones](#project-milestones)
- [API & Frontend](#api--frontend)
- [Model Training](#model-training)
- [Results](#results)

## 🎯 Overview

This project addresses the critical challenge of error detection in LLM function-calling systems. When LLMs interact with tools/APIs, they can make various types of errors:
- Incorrect function names
- Wrong argument types or values
- Syntax errors
- Selecting wrong tools

By fine-tuning Llama-3.2-3B on a curated dataset of 60,000 function-calling examples with ground truth labels, we create a classifier that can automatically detect and categorize these errors, improving the reliability of LLM agent systems.

## 📁 Project Structure

```
.
├── Initial_Phase/              # Initial setup and baseline evaluation
│   ├── Get_Llama_weight.py     # Download and prepare Llama-3.2-3B model
│   ├── preprocessing_data.py   # Data processing and ground truth generation
│   ├── Evaluate_baseline.py    # Baseline model evaluation
│   └── Llama-3.2-3B/          # Pre-trained model weights
│
├── Milestone_1/                # First training approach
│   ├── finetune_free_alll_backbone.ipynb  # Fine-tune with frozen backbone
│   └── models_on_all_dataset/  # Trained models
│
├── Milestone_2/                 # Gradual unfreezing approach
│   ├── Gradual_Unfreezing.ipynb  # Progressive layer unfreezing training
│   └── train_on_20_epochs/     # Final trained model
│
├── dataset/                     # Dataset files
│   └── xlam-function-calling-60k/
│       ├── xlam_function_calling_60k.json
│       ├── xlam_function_calling_60k_processed.json
│       ├── xlam_function_calling_60k_processed_with_ground_truth.json
│       └── README.md
│
├── llm-frontend-for-quang (1)/  # Web application
│   ├── api/                    # FastAPI backend
│   │   ├── main.py            # API server
│   │   └── requirements.txt
│   └── frontend/               # Next.js frontend
│       ├── app/
│       ├── components/
│       └── lib/
│
└── env/                        # Python virtual environment
```

## 📊 Dataset

The project uses the **xLAM Function-Calling 60K Dataset** from Salesforce's APIGen pipeline. This dataset contains 60,000 verified function-calling examples across 21 categories.

### Dataset Processing

The `preprocessing_data.py` script:
1. **Processes raw data**: Converts JSON strings to objects, deduplicates answers
2. **Generates ground truth labels**: Creates 8 error categories through systematic data modification
3. **Creates tool execution strings**: Formats function calls for training

### Ground Truth Generation Strategy

The preprocessing script systematically creates error examples:
- **Correct** (1/6): Properly formed tool calls
- **Incorrect_Function_Name** (1/6): Randomly modifies function names
- **Incorrect_Argument_Name** (1/6): Changes argument parameter names
- **Incorrect_Argument_Value** (1/6): Modifies argument values
- **Incorrect_Argument_Type** (1/6): Changes argument data types
- **Wrong_Syntax** (1/6): Introduces syntax errors
- **No_Tool_Available** (from complex cases): Removes required tools
- **Wrong_Tool** (from complex cases): Uses incorrect tool for task

## 🏷️ Error Categories

The classifier identifies 8 types of tool-use errors:

| Category | Description | Color Code |
|----------|-------------|------------|
| **Correct** | Properly formed tool call | 🟢 Green |
| **No_Tool_Available** | No matching tool exists for the request | 🟠 Orange |
| **Incorrect_Function_Name** | Wrong function/tool name used | 🔴 Red |
| **Incorrect_Argument_Name** | Invalid argument parameter name | 🟣 Pink |
| **Incorrect_Argument_Value** | Invalid argument value | 🟣 Purple |
| **Incorrect_Argument_Type** | Wrong argument data type | 🔵 Blue |
| **Wrong_Tool** | Wrong tool selected for task | 🟠 Orange |
| **Wrong_Syntax** | Malformed syntax | 🔴 Dark Red |

## 🚀 Installation

### Prerequisites

- Python 3.11+
- CUDA-capable GPU (recommended)

### Setup

1. **Clone or navigate to the project directory**:
   ```bash
   cd /work/cssema416/202610/12
   ```

2. **Create and activate virtual environment** (if not already created):
   ```bash
   python -m venv env
   source env/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install torch transformers tqdm datasets accelerate peft bitsandbytes scikit-learn fastapi uvicorn
   ```

4. **Download the Llama-3.2-3B model** (if not already present):
   ```bash
   cd Initial_Phase
   python Get_Llama_weight.py
   ```

## 💻 Usage

### Data Preprocessing

Process the raw dataset and generate ground truth labels:

```bash
cd Initial_Phase
python preprocessing_data.py
```

This will generate:
- `xlam_function_calling_60k_processed.json`
- `xlam_function_calling_60k_processed_with_ground_truth.json`
- Distribution visualization chart

### Model Training

#### Milestone 1: Frozen Backbone Training

Train with only the classification head unfrozen:

```bash
# Open and run the Jupyter notebook
jupyter notebook Milestone_1/finetune_free_alll_backbone.ipynb
```

#### Milestone 2: Gradual Unfreezing

Train using progressive layer unfreezing strategy:

```bash
# Open and run the Jupyter notebook
jupyter notebook Milestone_2/Gradual_Unfreezing.ipynb
```

The gradual unfreezing approach:
- Starts with only the classification head trainable
- Progressively unfreezes top-k transformer blocks
- Uses different learning rates for head vs. backbone layers
- Implements gradient checkpointing for memory efficiency

### Model Evaluation

Evaluate a trained model:

```bash
cd Initial_Phase
python Evaluate_baseline.py
```

## 📈 Project Milestones

### Initial Phase
- **Objective**: Setup baseline and data preparation
- **Tasks**:
  - Download Llama-3.2-3B model
  - Process and label the 60K dataset
  - Create evaluation framework
  - Establish baseline performance

### Milestone 1
- **Objective**: Fast training with frozen backbone
- **Approach**: Freeze all Llama layers, train only classification head
- **Benefits**: Fast training, low memory usage
- **Limitations**: Limited model adaptation

### Milestone 2
- **Objective**: Improved accuracy with gradual unfreezing
- **Approach**: 
  - Progressive unfreezing of transformer blocks
  - Separate learning rates for head and backbone
  - Gradient accumulation for effective large batch training
  - 20 epochs with cosine annealing
- **Benefits**: Better accuracy, more model adaptation
- **Training Strategy**:
  - Epochs 0-9: Gradually unfreeze top-k blocks (0→2→4→6→8)
  - Epochs 10-19: All top-8 blocks trainable with cosine decay

## 🌐 API & Frontend

### Backend API (FastAPI)

The API serves the fine-tuned model for real-time classification.

**Start the API server**:
```bash
cd llm-frontend-for-quang\ \(1\)/api
python main.py
```

**API Endpoints**:
- `POST /api/classify` - Classify a tool call
- `GET /api/examples` - Get example inputs by category
- `GET /health` - Health check

**Example Request**:
```python
import requests

response = requests.post("http://localhost:8000/api/classify", json={
    "query": "What's the weather in New York?",
    "enabled_tools": [...],
    "tool_calling": {
        "name": "get_weather",
        "arguments": {"location": "New York"}
    }
})
```

### Frontend (Next.js)

Modern web interface for interactive error classification.

**Start the frontend**:
```bash
cd llm-frontend-for-quang\ \(1\)/frontend
npm install
npm run dev
```

**Features**:
- Real-time classification
- Color-coded error categories
- Confidence visualization
- Pre-loaded examples
- Glassmorphic dark theme UI

## 🔬 Model Training Details

### Model Architecture
- **Base Model**: Llama-3.2-3B (Meta)
- **Task**: Sequence Classification
- **Num Labels**: 8
- **Input Format**: JSON string of query, tools, and tool_calling
- **Max Length**: 512 tokens

### Training Configuration (Milestone 2)

```python
{
    "batch_size": 8,
    "gradient_accumulation_steps": 8,
    "effective_batch_size": 64,
    "epochs": 20,
    "max_length": 512,
    "learning_rate_head": 2e-5 (decaying),
    "learning_rate_blocks": 1.2e-5 (decaying),
    "weight_decay": 0.01,
    "label_smoothing": 0.05,
    "warmup_ratio": 0.05,
    "optimizer": "PagedAdamW8bit",
    "mixed_precision": "fp16"
}
```

### Gradual Unfreezing Schedule

| Epoch | Unfrozen Blocks | Learning Rate Strategy |
|-------|----------------|------------------------|
| 0-1   | 0 (head only)  | Exponential decay |
| 2-3   | Top 2 blocks   | Exponential decay |
| 4-5   | Top 4 blocks    | Exponential decay |
| 6-7   | Top 6 blocks    | Exponential decay |
| 8-9   | Top 8 blocks    | Exponential decay |
| 10-19 | Top 8 blocks    | Cosine annealing |

## 📊 Results

The fine-tuned model achieves high accuracy in classifying tool-use errors. Training metrics and validation performance are saved in `training_metadata.json` after each epoch.

**Model Location**: 
- HuggingFace: `daoqm123/llm-error-classifier`
- Local: `Milestone_2/train_on_20_epochs/`

## 🛠️ Technical Stack

- **Deep Learning**: PyTorch, Transformers (HuggingFace)
- **Training**: Accelerate, BitsAndBytes (8-bit optimization)
- **Data Processing**: NumPy, JSON
- **API**: FastAPI, Uvicorn
- **Frontend**: Next.js 14, TypeScript, Tailwind CSS
- **Model**: Llama-3.2-3B (Meta)

## 📝 Key Files

- `Initial_Phase/preprocessing_data.py` - Data preprocessing and ground truth generation
- `Initial_Phase/Evaluate_baseline.py` - Model evaluation script
- `Milestone_2/Gradual_Unfreezing.ipynb` - Main training notebook with gradual unfreezing
- `llm-frontend-for-quang (1)/api/main.py` - FastAPI backend server
- `llm-frontend-for-quang (1)/frontend/` - Next.js frontend application

## 🔗 References

- **Dataset**: [Salesforce xLAM Function-Calling 60K](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
- **APIGen Paper**: [APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets](https://arxiv.org/abs/2406.18518)
- **Base Model**: [Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B)

## 📄 License

This project is for academic research purposes (CSSE/MA416 Deep Learning - Rose-Hulman Institute of Technology).

## 👥 Authors

Academic project for CSSE/MA416 Deep Learning course.

---

**Note**: This project requires GPU resources for training. For inference, CPU is acceptable but slower. The model can be deployed to HuggingFace Spaces or run locally via the FastAPI backend.

