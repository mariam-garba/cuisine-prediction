# 🍽️ Cuisine Prediction

This project predicts the cuisine type of a dish based on its ingredients using **Logistic Regression**.  
The goal is to classify dishes into **Chinese, Japanese, Thai, Indian, or Korean** cuisine.

---

## Project Overview

- Collected and prepared a cuisine dataset with ingredients for 5 cuisines  
- Explored ingredient patterns for different cuisines  
- Built a **Logistic Regression** model to predict cuisine type  
- Deployed an interactive **Streamlit app** for real-time predictions  

## Tools & Libraries

- **Python** (VS Code / Jupyter Notebook)  
- **Pandas, NumPy** – data manipulation  
- **Scikit-learn** – machine learning model  
- **Streamlit** – web app deployment  

---

## Dataset Columns

| Column        | Description                          |
|---------------|--------------------------------------|
| Ingredients   | List of ingredients in the dish      |
| Cuisine       | Target label: Chinese, Japanese, Thai, Indian, Korean |

## Key Insights

- Certain ingredients strongly indicate specific cuisines (e.g., soy sauce → Chinese, gochujang → Korean)  
- **Logistic Regression** performs well for multi-class cuisine classification  
- Users can predict cuisine type by entering ingredients in the app  

