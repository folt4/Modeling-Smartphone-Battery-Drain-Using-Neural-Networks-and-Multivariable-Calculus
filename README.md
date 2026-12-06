# Modeling Smartphone Battery Drain Using Neural Networks and Multivariable Calculus

A Python-based machine learning project developed as our **Calculus and Analytical Geometry (MT-1003) Semester Project – Fall 2026** at FAST-NUCES.

The project explores how smartphone screen brightness and CPU utilization affect hourly battery consumption using a feedforward neural network and concepts from multivariable calculus.

## Project Overview

Smartphone battery consumption is influenced by several factors. In this project, we investigate two important variables:

- **Screen Brightness:** Percentage of display brightness.
- **CPU Utilization:** Percentage of processor usage.

We developed a small neural network to predict battery drain per hour based on these two inputs.

The project combines mathematical concepts with practical Python implementation, demonstrating how calculus supports machine learning and optimization.

## Objectives

- Understand the relationship between screen brightness, CPU utilization, and battery consumption.
- Implement a 2–2–1 feedforward neural network.
- Apply multivariable calculus and partial derivatives.
- Understand the chain rule and gradient descent.
- Train and evaluate a neural network using Python.
- Compare neural network performance with linear regression.
- Investigate learning rates and momentum.
- Apply Lagrange multipliers to a constrained optimization problem.

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- SymPy (for mathematical and symbolic calculations)

## Neural Network Architecture

We implemented a **2–2–1 Feedforward Neural Network**.

- Input Layer: 2 neurons (brightness and CPU utilization)
- Hidden Layer: 2 neurons with tanh activation
- Output Layer: 1 linear neuron (predicted battery drain)
- Trainable Parameters: 9

The model uses Stochastic Gradient Descent (SGD) for optimization.

## Mathematical Concepts Covered

This project demonstrates the practical application of:

1. Multivariable Functions
2. Partial Derivatives
3. Chain Rule
4. Computational Graphs
5. Gradient Descent
6. Finite-Difference Approximation
7. Learning Rate Optimization
8. Momentum
9. Absolute-Error Loss and Subgradients
10. Lagrange Multipliers
11. Constrained Optimization

## Dataset

The project uses a simulated dataset containing **120 observations**.

| Dataset Split | Observations |
|---|---:|
| Training Data | 96 |
| Testing Data | 24 |
| Total | 120 |

Input variables are scaled between 0 and 1, while battery drain is measured in percentage points per hour.

**Note:** The dataset is simulated and does not represent measurements from an actual smartphone.

## Model Performance

We compared our neural network against a linear regression baseline.

| Model | Test RMSE |
|---|---:|
| Neural Network | 0.3122 |
| Linear Regression | 0.3660 |

The neural network achieved approximately **14.7% lower test RMSE** than the linear regression model on this dataset.

### Learning Rate Investigation

We tested three different learning rates while keeping the other training settings fixed.

| Learning Rate | Test RMSE |
|---|---:|
| 0.001 | 0.3751 |
| 0.01 | 0.3122 |
| 0.05 | 3.6174 |

A learning rate of 0.01 produced the best result in our experiments.

## Project Visualizations

The Python program generates the following visualizations:

- Training Loss Curve
- Learning Rate Comparison
- Actual vs Predicted Battery Drain
- Test Predictions Comparison

## Project Structure

```text
Calculus-Final-Project/
│
├── Calculus_Final_Year_Project.pdf
├── Calculus_Final_Year_Project.docx
├── Calculus_Final_Year_Project.py
├── MT1003_F26_Project_Dataset.csv
│
└── project_o.utputs/
    ├── training_loss_selected.png
    ├── learning_rate_comparison.png
    ├── actual_vs_predicted.png
    ├── test_predictions.png
    ├── test_predictions.csv
    └── scenario_predictions.csv
```

The dataset must be placed in the same directory as the Python script.

## How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Calculus-Final-Project
```

### 3. Install Required Libraries

```bash
pip install numpy pandas matplotlib scikit-learn sympy
```

### 4. Add the Dataset

Place `MT1003_F26_Project_Dataset.csv` in the same folder as the Python script.

### 5. Run the Python Program

```bash
python Calculus_Final_Year_Project.py
```

The program trains the models, evaluates their performance, displays results, and generates plots and CSV output files.

## Team Members

This project was completed collaboratively by three students.

| Name | Student ID |
|---|---|
| Azar Khan | 26I-3197 |
| Hadi Arsal | 26I-3191 |
| Abdul Rafay | 26I-3201 |

**Department:** Software Engineering  
**University:** FAST-NUCES  
**Course:** MT-1003 – Calculus and Analytical Geometry  
**Section:** D  
**Semester:** Fall 2026  
**Instructor:** Dr. Hamda Khan

## Limitations

- The dataset contains simulated rather than real-world smartphone measurements.
- Only two input variables are considered.
- Other factors, such as battery health, network signal, temperature, and background applications, are not included.
- The model should not be treated as a real-world smartphone battery prediction system without further testing.

## Conclusion

This project helped us connect mathematical concepts from calculus with practical applications in machine learning.

By implementing a neural network, calculating derivatives, applying gradient descent, and comparing different optimization settings, we explored how mathematical principles help train predictive models.

It was a valuable opportunity to combine mathematics, programming, data analysis, and teamwork in one project.

---

**Academic Project | FAST-NUCES | Fall 2026**
