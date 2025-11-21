import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(
    page_title="Cuisine Classifier",
    page_icon="🍽️",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF6B6B;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 0.5rem 1rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #FF5252;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin-top: 1rem;
    }
    h1 {
        color: #FF6B6B;
        text-align: center;
    }
    .ingredient-chip {
        display: inline-block;
        background-color: #e8f4f8;
        padding: 0.3rem 0.8rem;
        margin: 0.2rem;
        border-radius: 15px;
        font-size: 0.9rem;
    }
    </style>
    """, unsafe_allow_html=True)

# Load the model
@st.cache_resource
def load_model():
    try:
        model = joblib.load('cuisine_model.pkl')
        return model
    except FileNotFoundError:
        st.error("Model file 'cuisine_model.pkl' not found. Please ensure it's in the same directory.")
        return None

# Load ingredient list from the dataset
@st.cache_data
def load_ingredients():
    try:
        df = pd.read_csv("cleaned_cuisines.csv")
        # Get all column names except 'Unnamed: 0' and 'cuisine'
        ingredients = [col for col in df.columns if col not in ['Unnamed: 0', 'cuisine']]
        return sorted(ingredients)
    except FileNotFoundError:
        st.error("Dataset file 'cleaned_cuisines.csv' not found.")
        return []


def main():
    # Title and description
    st.title("🍽️ Cuisine Classification App")
    st.markdown("### Predict the cuisine type based on ingredients!")
    st.markdown("---")
    
    # Load model and ingredients
    model = load_model()
    all_ingredients = load_ingredients()
    
    if model is None or not all_ingredients:
        st.stop()
    
    # Create two columns for layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 🥘 Select Ingredients")
        
        # Search box for ingredients
        search = st.text_input("🔍 Search ingredients:", placeholder="Type to search...")
        
        # Filter ingredients based on search
        if search:
            filtered_ingredients = [ing for ing in all_ingredients if search.lower() in ing.lower()]
        else:
            filtered_ingredients = all_ingredients
        
        # Multi-select for ingredients
        selected_ingredients = st.multiselect(
            "Choose ingredients from the list:",
            options=filtered_ingredients,
            help="Select multiple ingredients that make up your dish"
        )
        
        # Display selected ingredients as chips
        if selected_ingredients:
            st.markdown("**Selected Ingredients:**")
            chips_html = "".join([f'<span class="ingredient-chip">{ing}</span>' 
                                for ing in selected_ingredients])
            st.markdown(chips_html, unsafe_allow_html=True)
        
        # Predict button
        predict_button = st.button("🎯 Predict Cuisine", type="primary")
    
    with col2:
        st.markdown("### 📊 Prediction Results")
        
        if predict_button:
            if not selected_ingredients:
                st.warning("⚠️ Please select at least one ingredient!")
            else:
                # Create feature vector
                feature_vector = np.zeros(len(all_ingredients))
                for ingredient in selected_ingredients:
                    if ingredient in all_ingredients:
                        idx = all_ingredients.index(ingredient)
                        feature_vector[idx] = 1
                
                # Reshape for prediction
                feature_vector = feature_vector.reshape(1, -1)
                
                # Make prediction
                with st.spinner("Analyzing ingredients..."):
                    prediction = model.predict(feature_vector)[0]
                    
                    # Get prediction probabilities if available
                    if hasattr(model, 'decision_function'):
                        scores = model.decision_function(feature_vector)[0]
                        classes = model.classes_
                        
                        # Create DataFrame for probabilities
                        prob_df = pd.DataFrame({
                            'Cuisine': classes,
                            'Score': scores
                        }).sort_values('Score', ascending=False)
                        
                        # Display main prediction
                        st.success(f"### 🎉 Predicted Cuisine: **{prediction.upper()}**")
                        
                        # Display probability chart
                        st.markdown("**Confidence Scores:**")
                        for idx, row in prob_df.iterrows():
                            score_normalized = (row['Score'] - prob_df['Score'].min()) / (prob_df['Score'].max() - prob_df['Score'].min())
                            st.progress(float(score_normalized), text=f"{row['Cuisine']}: {score_normalized:.2%}")
                    else:
                        st.success(f"### 🎉 Predicted Cuisine: **{prediction.upper()}**")
                
                # Additional information
                st.markdown("---")
                st.info(f"📝 Based on {len(selected_ingredients)} ingredient(s)")
    
    # Sidebar with information
    with st.sidebar:
        st.markdown("## About This App")
        st.markdown("""
        This application uses a **Support Vector Machine (SVM)** model 
        to classify cuisines based on ingredients.
        
        ### Supported Cuisines:
        - 🇮🇳 Indian
        - 🇨🇳 Chinese
        - 🇯🇵 Japanese
        - 🇰🇷 Korean
        - 🇹🇭 Thai
        
        ### How to Use:
        1. Search and select ingredients
        2. Click "Predict Cuisine"
        3. View the classification results
        
        ### Model Information:
        - **Algorithm:** SVM with Linear Kernel
        - **Accuracy:** ~77.8%
        - **Features:** 380+ ingredients
        """)
        
        st.markdown("---")
        st.markdown("**💡 Tip:** The more ingredients you add, the more accurate the prediction!")

if __name__ == "__main__":
    main()