import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

def detect_anomalies(data):
    """
    Detects anomalies in user-reported data using an Isolation Forest.
    """
    # Initialize and train the Isolation Forest
    iso_forest = IsolationForest(contamination='auto', random_state=42)
    
    # Fit the model
    iso_forest.fit(data)
    
    # Predict anomalies
    anomaly_scores = iso_forest.decision_function(data)
    predictions = iso_forest.predict(data)
    
    # Anomaly score threshold is > 0.5, but decision_function gives scores where lower is more anomalous.
    # We will use the predict function where -1 is an anomaly and 1 is not.
    anomalies = data[predictions == -1]
    
    print("\nAnomaly Detection Ran.")
    print("Number of anomalies detected:", len(anomalies))
    
    return anomalies, anomaly_scores

if __name__ == '__main__':
    # Create some dummy data for anomaly detection
    user_data = {
        'Glucose': [120, 130, 80, 500, 110],
        'BMI': [25, 22, 28, 60, 24],
        'BloodPressure': [120, 130, 115, 200, 125]
    }
    user_df = pd.DataFrame(user_data)
    
    # Detect anomalies in the user data
    anomalies, anomaly_scores = detect_anomalies(user_df)
    
    print("\nAnomalous Data Points:")
    print(anomalies)
