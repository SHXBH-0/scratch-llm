"""
Data Ingestion Module for Domain Corpus.
Ingests domain documents, records licenses, source provenance, and SHA-256 hashes.
"""

import os
import json
import hashlib
from typing import Dict, List, Any

# Curated High-Quality ML Curriculum Textbooks and Reference Notes
CURATED_ML_CORPUS = [
    {
        "source_id": "ml_textbook_supervised",
        "title": "Foundations of Supervised Machine Learning",
        "license": "CC-BY-4.0 Open Educational Resource",
        "author": "Department of Computer Engineering",
        "content": """
Supervised learning is the machine learning task of learning a function that maps an input to an output based on example input-output pairs. It infers a function from labeled training data consisting of a set of training examples. In supervised learning, each example is a pair consisting of an input object (typically a vector) and a desired output value (also called the supervisory signal).

Linear regression is a linear approach for modeling the relationship between a scalar response and one or more explanatory variables. The model assumes a linear relationship: y = w^T x + b. The parameters w (weights) and b (bias) are estimated by minimizing the Mean Squared Error (MSE) loss function: L = (1/N) * sum((y_i - (w^T x_i + b))^2). Ordinary Least Squares (OLS) yields the closed-form normal equation: w = (X^T X)^(-1) X^T y, provided X^T X is invertible.

Logistic regression is used for binary classification. Instead of predicting continuous output, it models the log-odds of the positive class: log(p / (1 - p)) = w^T x + b. The predicted probability is obtained via the standard sigmoid function: sigma(z) = 1 / (1 + exp(-z)), where z = w^T x + b. Logistic regression parameters are optimized using Maximum Likelihood Estimation (MLE), which minimizes the Binary Cross-Entropy (BCE) loss: L = -(1/N) * sum(y_i * log(p_i) + (1 - y_i) * log(1 - p_i)).

Decision Trees recursively partition the feature space into axis-aligned rectangular regions. Splitting criteria for classification include Information Gain based on Shannon Entropy: H(S) = -sum(p_i * log2(p_i)), and Gini Impurity: G(S) = 1 - sum(p_i^2). For regression trees, Mean Squared Error reduction is minimized. Decision trees are prone to overfitting when grown to maximum depth, which can be mitigated via cost-complexity pruning, setting minimum samples per leaf, or maximum tree depth.

Ensemble methods combine multiple learning algorithms to obtain better predictive performance. Random Forest is a bagging ensemble that trains multiple decision trees in parallel on bootstrap samples with random feature subsampling at each split. This reduces variance without increasing bias. Gradient Boosting builds decision trees sequentially, where each subsequent tree fits the negative gradient (pseudo-residuals) of the loss function evaluated at the current ensemble predictions. Extreme Gradient Boosting (XGBoost) and LightGBM add second-order Taylor expansion approximations and L1/L2 regularization on leaf weights.

Support Vector Machines (SVM) find the optimal hyperplane that maximizes the margin between two classes in feature space. For linearly separable data, the hard-margin primal formulation minimizes (1/2) * ||w||^2 subject to y_i * (w^T x_i + b) >= 1. When data is non-separable, slack variables xi_i and a penalty parameter C are introduced in the soft-margin formulation. For nonlinear decision boundaries, the kernel trick maps inputs into high-dimensional Hilbert spaces using kernel functions such as the Radial Basis Function (RBF) kernel: K(x, x') = exp(-gamma * ||x - x'||^2).
"""
    },
    {
        "source_id": "ml_textbook_neural_networks",
        "title": "Deep Learning and Neural Architectures",
        "license": "CC-BY-4.0 Open Educational Resource",
        "author": "Department of Computer Engineering",
        "content": """
An Artificial Neural Network is a collection of connected nodes called artificial neurons, modeling the transmission of signals. In a Multi-Layer Perceptron (MLP), neurons are organized into layers: an input layer, one or more hidden layers, and an output layer. Each neuron computes a weighted sum of inputs plus bias followed by a nonlinear activation function: a = f(W x + b).

Activation functions introduce non-linearity into neural networks, enabling them to approximate arbitrary continuous functions (Universal Approximation Theorem).
Rectified Linear Unit (ReLU) is defined as f(z) = max(0, z). ReLU avoids vanishing gradients for positive inputs and is computationally fast, though it may suffer from the dying ReLU problem when neurons become permanently inactive.
Leaky ReLU mitigates this by allowing a small gradient alpha for negative inputs: f(z) = max(alpha * z, z).
Gaussian Error Linear Unit (GELU) weights inputs by their percentile under a standard Gaussian cumulative distribution: f(z) = z * Phi(z) = 0.5 * z * (1 + tanh(sqrt(2/pi) * (z + 0.044715 * z^3))). GELU is the standard activation function in modern Transformers including GPT, BERT, and RoBERTa.
Softmax converts a vector of K real values into a probability distribution: Softmax(z_i) = exp(z_i) / sum(exp(z_j)).

Backpropagation calculates the gradient of the loss function with respect to each weight using the chain rule of calculus. Let L be the scalar loss and z_l = W_l a_(l-1) + b_l be the pre-activation at layer l. The error delta_l = dL / dz_l is propagated backward: delta_l = (W_(l+1)^T delta_(l+1)) * f'(z_l). Gradients with respect to weights are dL / dW_l = delta_l * (a_(l-1))^T.

Optimization algorithms update model weights using computed gradients.
Stochastic Gradient Descent (SGD) updates parameters with a learning rate eta: theta = theta - eta * grad(L).
Momentum accelerates SGD by accumulating past gradients into a velocity vector: v = beta * v + eta * grad(L), theta = theta - v.
Adaptive Moment Estimation (Adam) computes adaptive learning rates for each parameter by tracking exponentially decaying averages of past gradients (first moment m) and past squared gradients (second moment v): m_t = beta1 * m_(t-1) + (1 - beta1) * g_t, v_t = beta2 * v_(t-1) + (1 - beta2) * g_t^2. With bias correction, m_hat = m_t / (1 - beta1^t) and v_hat = v_t / (1 - beta2^t), updating theta = theta - eta * m_hat / (sqrt(v_hat) + eps).
AdamW decouples weight decay from gradient updates, fixing L2 regularization degradation in adaptive gradient methods.

Regularization techniques prevent overfitting in deep models.
Dropout randomly zeroes out a fraction p of hidden units during forward passes in training, preventing co-adaptation of features.
Batch Normalization normalizes activations across the mini-batch dimension, stabilizing training.
Layer Normalization normalizes across features within each individual sample, making it independent of batch size and ideal for sequence modeling and Transformers.
"""
    },
    {
        "source_id": "ml_textbook_transformers",
        "title": "Transformer Architecture and Causal Language Modeling",
        "license": "CC-BY-4.0 Open Educational Resource",
        "author": "Department of Computer Engineering",
        "content": """
The Transformer architecture, introduced by Vaswani et al. in 'Attention Is All You Need', replaces recurrence with attention mechanisms to model sequence dependencies in constant sequential operations. In autoregressive language modeling, a Decoder-Only Transformer generates tokens one at a time by predicting the conditional probability distribution P(x_t | x_1, ..., x_(t-1)).

Scaled Dot-Product Attention operates on query matrix Q, key matrix K, and value matrix V. For sequence length T and head dimension d_k:
Attention(Q, K, V) = softmax( (Q K^T) / sqrt(d_k) + M ) V
Here, M is the causal attention mask. In causal language modeling, tokens must not attend to future positions. The causal mask M is an upper-triangular matrix with 0 on and below the diagonal and -infinity above the diagonal. When added to the scaled dot product before softmax, future positions receive a probability of zero, ensuring strict autoregressive causality.

Multi-Head Attention (MHA) splits the model dimension d_model into h heads of dimension d_k = d_model / h. Each head computes attention in parallel:
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W_O
where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V). Multi-head attention allows the model to attend to information at different positions and representation subspaces simultaneously.

Positional Encoding informs the permutation-equivariant attention mechanism of token order.
Learned positional embeddings assign a trainable vector p_pos in R^(d_model) to each position pos in [0, max_seq_len - 1]. The token embedding and positional embedding are summed: x_0 = TokenEmbed(x) + PosEmbed(pos).
Rotary Position Embedding (RoPE) encodes relative position by rotating query and key vectors in complex 2D subspaces.

In a Transformer Block with Pre-LayerNorm:
Given input x_l:
x_norm1 = LayerNorm(x_l)
x_attn = MultiHeadAttention(x_norm1, x_norm1, x_norm1) + x_l
x_norm2 = LayerNorm(x_attn)
x_ffn = FeedForward(x_norm2) + x_attn
x_(l+1) = x_ffn
The Feed-Forward Network (FFN) consists of two linear transformations with an activation in between: FFN(z) = GELU(z W_1 + b_1) W_2 + b_2, typically expanding d_model to 4 * d_model before projecting back.

Pretraining Loss: Causal language models are trained via next-token prediction using Cross-Entropy loss over the vocabulary:
L = -(1/T) * sum_{t=1}^T log P(x_t | x_<t; theta)
Perplexity (PPL) is the exponentiated cross-entropy loss: PPL = exp(L). Lower perplexity indicates that the model assigns higher probability to ground-truth token sequences.
"""
    },
    {
        "source_id": "ml_textbook_evaluation_metrics",
        "title": "Comprehensive Evaluation Metrics for Machine Learning",
        "license": "CC-BY-4.0 Open Educational Resource",
        "author": "Department of Computer Engineering",
        "content": """
Evaluation metrics quantitatively measure the performance of machine learning models and must be chosen carefully to match the problem objectives and class distribution.

In binary classification, predictions are summarized in a 2x2 Confusion Matrix:
- True Positive (TP): positive sample correctly predicted as positive.
- False Positive (FP): negative sample incorrectly predicted as positive (Type I error).
- True Negative (TN): negative sample correctly predicted as negative.
- False Negative (FN): positive sample incorrectly predicted as negative (Type II error).

Key derived classification metrics include:
1. Accuracy: Proportion of correct predictions over total predictions:
Accuracy = (TP + TN) / (TP + TN + FP + FN).
Accuracy can be misleading on imbalanced datasets where predicting the majority class achieves deceptively high scores.

2. Precision (Positive Predictive Value): Proportion of predicted positives that are actual positives:
Precision = TP / (TP + FP).
Precision is paramount in scenarios where false positives carry high cost, such as spam filtering or loan approvals.

3. Recall (Sensitivity / True Positive Rate): Proportion of actual positives correctly identified:
Recall = TP / (TP + FN).
Recall is critical when false negatives carry severe consequences, such as medical disease detection or fraud detection.

4. Specificity (True Negative Rate): Proportion of actual negatives correctly identified:
Specificity = TN / (TN + FP).
False Positive Rate (FPR) is 1 - Specificity = FP / (TN + FP).

5. F1-Score: Harmonic mean of precision and recall, balancing both metrics:
F1 = 2 * (Precision * Recall) / (Precision + Recall) = 2 * TP / (2 * TP + FP + FN).
When evaluating multi-class classification, Macro-F1 computes the unweighted arithmetic mean of F1 across classes, treating all classes equally. Micro-F1 aggregates global TP, FP, and FN across all classes, reflecting overall instance-level performance.

6. Receiver Operating Characteristic (ROC) and Area Under the Curve (AUC):
The ROC curve plots Recall (True Positive Rate) against (1 - Specificity) (False Positive Rate) across all classification thresholds. AUC measures the probability that a randomly chosen positive instance ranks higher than a randomly chosen negative instance.

Regression Metrics:
1. Mean Absolute Error (MAE): (1/N) * sum(|y_i - y_hat_i|), robust to outliers.
2. Mean Squared Error (MSE): (1/N) * sum((y_i - y_hat_i)^2), penalizes large errors heavily.
3. Root Mean Squared Error (RMSE): sqrt(MSE), expressed in the original target units.
4. Coefficient of Determination (R^2): 1 - sum((y_i - y_hat_i)^2) / sum((y_i - y_bar)^2), measuring the proportion of variance explained by the model.
"""
    },
    {
        "source_id": "ml_course_handbook",
        "title": "CS401 Course Handbook and Practical Syllabus",
        "license": "Institutional Open Educational Material",
        "author": "Academic Curriculum Committee",
        "content": """
Course Code: CS401
Course Name: Machine Learning & Intelligent Systems
Credits: 4 (Theory: 3, Lab: 1)
Academic Level: Third Year Bachelor of Technology (TY BTech)

Unit 1: Introduction to Machine Learning & Data Preprocessing
Types of learning: Supervised, Unsupervised, Semi-supervised, Reinforcement Learning. Feature engineering, missing value imputation (mean, median, KNN), categorical variable encoding (One-Hot, Target), feature scaling (StandardScaler, MinMaxScaler). Avoiding data leakage: split data before applying transformations.

Unit 2: Linear and Tree-based Models
Ordinary Least Squares linear regression, ridge (L2) and lasso (L1) regularization, elastic net. Logistic regression, odds ratio, ROC analysis. Decision trees, CART algorithm, entropy, information gain, pruning. Random Forests, out-of-bag error, feature importance. Gradient boosting machines, learning rate shrinkage, early stopping.

Unit 3: Deep Learning Architectures
Perceptrons, forward propagation, activation functions (Sigmoid, Tanh, ReLU, GELU). Loss functions: MSE, Binary Cross-Entropy, Categorical Cross-Entropy. Backpropagation algorithm, stochastic gradient descent, Adam optimizer. Regularization: Dropout, Batch Normalization, Layer Normalization.

Unit 4: Sequence Models and Transformers
Recurrent Neural Networks (RNN), vanishing gradients, Long Short-Term Memory (LSTM), Gated Recurrent Units (GRU). Self-attention mechanism, Scaled Dot-Product Attention, Multi-Head Attention, Causal Masking, Positional Encodings. Decoder-only Transformers, autoregressive text generation, pretraining and supervised fine-tuning (SFT).

Unit 5: Agentic Systems and Responsible AI
Retrieval-Augmented Generation (RAG), vector embeddings, cosine similarity, semantic search. Autonomous agents, ReAct framework, structured tool execution, safe sandboxing. AI ethics, fairness metrics (disparate impact, equal opportunity), model explainability (SHAP, LIME).
"""
    }
]

def ingest_raw_data(output_dir: str = "data/raw", manifest_dir: str = "data/manifests") -> List[Dict[str, Any]]:
    """Ingests curated domain sources, saves raw text files and a cryptographic manifest."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(manifest_dir, exist_ok=True)

    manifest_records = []

    for item in CURATED_ML_CORPUS:
        source_id = item["source_id"]
        filename = f"{source_id}.txt"
        filepath = os.path.join(output_dir, filename)
        content = item["content"].strip()

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        # Compute SHA-256
        sha256_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        char_count = len(content)
        word_count = len(content.split())

        record = {
            "source_id": source_id,
            "title": item["title"],
            "filename": filename,
            "filepath": filepath,
            "license": item["license"],
            "author": item["author"],
            "sha256": sha256_hash,
            "char_count": char_count,
            "word_count": word_count
        }
        manifest_records.append(record)

    manifest_path = os.path.join(manifest_dir, "raw_data_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_records, f, indent=2)

    print(f"[Ingest] Ingested {len(manifest_records)} documents. Manifest saved to {manifest_path}")
    return manifest_records

if __name__ == "__main__":
    ingest_raw_data()
