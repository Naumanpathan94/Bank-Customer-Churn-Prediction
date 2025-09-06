# Bank Customer Churn Prediction App

## Table of Contents
- [About The Project](#about-the-project)
- [About the Data](#about-the-data)
  - [Target Variable](#target-variable)
  - [Dataset Source Link](#dataset-source-link)
- [Technology Stack](#technology-stack)
- [Getting Started](#getting-started)
  - [Option 1: Installation from GitHub](#option-1-installation-from-github)
- [Usage and Configuration](#usage-and-configuration)
- [Contributing](#contributing)
- [Contact](#contact)
- [Acknowledgements](#acknowledgements)


## About The Project

The **Bank Customer Churn Prediction** app is an enterprise-ready AI solution that uses an ensemble of a custom Deep Learning Artificial Neural Network (ANN) and the advanced TabPFN Foundation Model (Nature 2025) to accurately predict whether a bank customer will churn. The app analyzes customer demographics, account details, and behavioral patterns to deliver real-time predictive insights.

Built with TensorFlow for modeling and Streamlit for a dynamic web interface, the project includes robust preprocessing, model serialization, and a formal business dashboard for actionable results and sophisticated visualizations.


## About the Data

This dataset contains detailed records of bank customers and their behavior. It has been used for training high-accuracy models to predict customer churn.

### Key Features:
- CreditScore
- Geography (France, Spain, Germany)
- Gender
- Age
- Tenure (years with bank)
- Balance
- NumOfProducts
- HasCrCard (credit card possession)
- IsActiveMember
- EstimatedSalary

### Target Variable
- `Exited`: 1 if customer churned, 0 if retained.

### Dataset Source Link
Download the dataset from Kaggle:  
[Bank Customer Churn Prediction Dataset](https://www.kaggle.com/code/kmalit/bank-customer-churn-prediction)

---

## Technology Stack

- Python 3.8+
- Streamlit (Interactive Web Framework)
- TensorFlow (Deep Learning)
- TabPFN (Tabular Foundation Model)
- Scikit-learn (Preprocessing and Utilities)
- Pandas & NumPy (Data manipulation)
- Pickle (Model Serialization)
- Plotly (Advanced Interactive Visualization)

---

## Getting Started

### Option 1: Installation from GitHub

1. Clone the repository:
git clone https://github.com/Naumanpathan94/Bank-Customer-Churn-Prediction.git

text

2. (Optional) Create and activate a virtual environment:
conda create -p <env_name> python=3.8 -y
conda activate <env_name>

text

3. Install dependencies:
pip install -r requirements.txt

text

4. Run the Streamlit app:
streamlit run app.py

text

5. Access the app:
Open `http://localhost:8501` in your browser.

---

## Usage and Configuration

- Input customer details via the web form
- Select the ensemble prediction strategy (weighted average recommended)
- View the final churn prediction with formal business visualizations and action plans
- Update stored models and preprocessors by modifying files in the `Artifacts/` folder

---

## Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a new branch (`git checkout -b feature-name`).
3. Implement your changes.
4. Commit (`git commit -am 'Add new feature'`).
5. Push (`git push origin feature-name`).
6. Open a pull request.

---


## Acknowledgements

- TensorFlow for deep learning framework.  
- Streamlit for interactive web application.  
- Scikit-learn for data preprocessing.  
- Kaggle for inspiration from the dataset.  
- PriorLabs for the TabPFN foundation model technology.

---

This README provides a professional overview and a comprehensive guide to set up, use, and contribute to the Bank Customer Churn Prediction project with the latest AI ensemble technology.