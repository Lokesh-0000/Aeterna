import unittest
import sys
import os
import pandas as pd
import numpy as np

# Add the project root to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from ml_compute.anomaly.anomaly_detection import detect_anomalies

class TestAnomalyDetection(unittest.TestCase):

    def generate_gaming_data(self):
        """
        Generates synthetic data representing 'gaming' scenarios.
        """
        # This data represents impossible or highly unlikely values
        gaming_data = {
            'Glucose': [1000, 20, 5000],
            'BMI': [5, 100, 80],
            'BloodPressure': [50, 250, 300]
        }
        return pd.DataFrame(gaming_data)

    def test_gaming_scenario_detection(self):
        """
        Tests if the anomaly detection layer can identify 'gaming' scenarios.
        """
        gaming_df = self.generate_gaming_data()
        
        # Detect anomalies
        anomalies, anomaly_scores = detect_anomalies(gaming_df)
        
        # In a 'gaming' scenario, we expect all data points to be anomalies.
        self.assertEqual(len(anomalies), len(gaming_df), "Not all gaming scenarios were detected as anomalies.")

if __name__ == '__main__':
    unittest.main()
