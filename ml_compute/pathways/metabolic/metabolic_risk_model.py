import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def train_metabolic_pathway_model():
    """
    Trains the 'Metabolic Pathway' model using XGBoost.
    """
    # Create a dummy dataset
    data = {
        'Glucose': np.random.uniform(70, 180, 1000),
        'BMI': np.random.uniform(18, 40, 1000),
        'BloodPressure': np.random.uniform(110, 180, 1000),
        'ClinicalRisk': np.random.randint(0, 2, 1000)
    }
    df = pd.DataFrame(data)

    # Define features and target
    features = ['Glucose', 'BMI', 'BloodPressure']
    target = 'ClinicalRisk'

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(df[features], df[target], test_size=0.2, random_state=42)

    # Initialize and train the XGBoost classifier
    model = xgb.XGBClassifier(objective='binary:logistic', use_label_encoder=False, eval_metric='logloss')
    
    # Define feature weights as per the prompt
    feature_weights = {
        'Glucose': 0.25,
        'BMI': 0.20,
        'BloodPressure': 0.55 # The rest of the importance
    }
    
    # Create a sample weight array for training
    # This is a simplified way to represent feature importance during training.
    # A more complex approach would involve feature engineering or more advanced modeling techniques.
    sample_weights = np.ones(len(X_train))
    for feature, weight in feature_weights.items():
        sample_weights *= (X_train[feature] * weight)
        
    model.fit(X_train, y_train, sample_weight=sample_weights)


    # Get feature importance
    feature_importance = model.get_booster().get_score(importance_type='weight')
    
    print("Metabolic Pathway Model Trained.")
    print("Feature Importance:", feature_importance)
    
    return model



if __name__ == '__main__':
    # Train the metabolic pathway model
    metabolic_model = train_metabolic_pathway_model()
    
    # Example of using the metabolic model for prediction
    new_data = pd.DataFrame({
        'Glucose': [150],
        'BMI': [30],
        'BloodPressure': [140]
    })
    prediction = metabolic_model.predict(new_data)
    print("\nPrediction for new data:", "High Risk" if prediction[0] == 1 else "Low Risk")
