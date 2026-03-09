# Decision-Making with Auto-Encoding Variational Bayes – Project

## Introduction

This project was developed as part of the **MVA master course "Bayesian Machine Learning" (2025–2026) from ENS Paris-Saclay**.

The goal of the project is to study and experimentally analyze the paper:

> *Decision-Making with Auto-Encoding Variational Bayes*

The paper investigates how different **variational objectives** influence downstream **decision-making tasks** when models are trained using **variational inference**.

In particular, the authors highlight that the objective used to train a generative model (e.g., VAE, IWAE, or alternative divergences) can significantly affect the quality of posterior approximations used later for **importance sampling** and **decision rules**.

The proposed framework separates the process into three stages:

1. **Learning the generative model**
2. **Learning proposal distributions**
3. **Performing inference and decision-making using importance sampling**

---

## Project Overview

In this project, we reproduce and extend part of the experimental framework proposed in the paper.

To keep the analysis tractable, we focus on the **Probabilistic PCA (pPCA)** model, which allows exact computation of several quantities such as the marginal likelihood and the true posterior distribution.

Our implementation follows the three-step procedure described in the paper:

1. **Learning the generative model**

   We train the model using several variational objectives:

   - VAE (ELBO)
   - IWAE
   - Wake-Wake (WW)
   - ChiVAE

2. **Learning proposal distributions**

   Multiple inference networks are trained to produce different proposal distributions $q(z \mid x)$.

3. **Inference using importance sampling**

   The learned proposals are used to estimate decision quantities using **self-normalized importance sampling**.

   We also combine multiple proposals using **Multiple Importance Sampling (MIS)**.

---

## Proposed Extensions

Beyond reproducing the experimental setup, we introduce two extensions.

### 1. ESS-based proposal weighting

We propose a simple strategy to combine proposal distributions in MIS using the **Effective Sample Size (ESS)**.

Instead of using equal weights, we estimate the ESS of each proposal on a validation set and assign larger weights to proposals producing more stable importance weights.

This strategy improves the stability of the estimates and reduces the decision error.

---

### 2. MNIST vs Fashion-MNIST study

We also conduct an additional experiment on image datasets to study how **dataset difficulty affects model confidence and rejection performance**.

A convolutional classifier is trained on classes **0–8**, while class **9** is treated as an **unknown class to reject** at test time.

The same protocol is applied to:

- **MNIST**
- **Fashion-MNIST**

The results show that:

- MNIST allows clear separation between known and rejected samples
- Fashion-MNIST is significantly harder
- the classifier remains highly confident on rejected samples

This experiment highlights how **overconfidence increases on more complex datasets**, making them more challenging benchmarks for uncertainty-aware decision methods.

---

## Repository Structure
```
.
├── decision_making.ipynb # Main notebook containing experiments 
├── report/ # LaTeX report 
├── figures/ # Generated figures 
└── README.md # Project description
```



### 1. Install dependencies

```bash
pip install torch torchvision numpy matplotlib scikit-learn
```

### 2. Run the notebook

```bash
jupyter notebook BML_Project.ipynb
```

Run all cells sequentially to reproduce the experiments.

The notebook includes:

- the pPCA experiments

- proposal learning

- Multiple Importance Sampling (MIS)

- the ESS-weighted proposal extension

- the MNIST vs Fashion-MNIST comparison

### Authors

Ilyas Mhich - ENS Paris-Saclay

Amine Ould Hocine - ENS Paris-Saclay

MVA – Bayesian Machine Learning
Academic year 2025–2026
