# Intelligent SMS Spam Detection System Using NLP and Machine Learning

**Qassim University – College of Computer**  

**CS432 – Artificial Intelligence**

## Team Members and Task Distribution

| Part | Student | Responsibility |

|------|---------|----------------|

| Part 1 | Rawan | Introduction & Dataset Analysis |

| Part 2 | Reem | Data Preprocessing & NLP |

| Part 3 | Jouri | Algorithms & Model Training |

| Part 4 | Maryam | Model Evaluation & Results |

| Part 5 | Aliyah | System Implementation, Ethics & Integration |

## Project Overview

This project aims to develop an intelligent system that automatically classifies SMS messages as legitimate (Ham) or unwanted (Spam) using Natural Language Processing (NLP) and Machine Learning techniques.

## Project Objectives

- Explore and analyze the SMS dataset

- Clean and preprocess text messages

- Extract numerical features using TF-IDF

- Train and compare three machine learning algorithms

- Evaluate model performance

- Develop an interactive SMS spam detection system

## Dataset

- Source: UCI Machine Learning Repository

- Dataset: SMS Spam Collection

- Original messages: 5,574

- Messages after preprocessing: 5,159

- Ham: 4,517

- Spam: 642

- Training set: 80% (4,127 messages)

- Testing set: 20% (1,032 messages)

Dataset link:

https://doi.org/10.24432/C5CC84

## Selected Machine Learning Algorithms

- Multinomial Naive Bayes

- Logistic Regression

- Support Vector Machine (SVM)

## Technologies and Libraries

- Python

- Scikit-learn

- Pandas

- NumPy

- Matplotlib

- Seaborn

- WordCloud

- Jupyter Notebook

- Streamlit (planned)

- GitHub

## Project Structure

- `data/` - Original dataset

- `figures/` - Data analysis and NLP visualizations

- `models/` - Trained machine learning models (planned)

- `results/` - Model evaluation results (planned)

- `SMS_Spam_Detection.ipynb` - Main project notebook

- `preprocessing.py` - Text preprocessing functions

- `requirements.txt` - Required Python libraries

- `README.md` - Project documentation

## How to Run the Project

1. Download or clone the repository

2. Open the project folder in Visual Studio Code

3. Create a Python virtual environment:

   `py -3.12 -m venv .venv`

4. Activate the virtual environment on Windows:

   `.venv\Scripts\activate`

5. Install the required libraries:

   `pip install -r requirements.txt`

6. Open `SMS_Spam_Detection.ipynb`

7. Select the virtual environment as the notebook kernel

8. Run the completed notebook cells in order

## Version Control

GitHub is used to manage project files, track changes, document team contributions, and support collaboration among team members.
