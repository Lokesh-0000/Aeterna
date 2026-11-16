import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def simulate_data_drift(data):
    """
    Simulates data drift by shifting the distribution of the 'Glucose' feature.
    """
    drifted_data = data.copy()
    drifted_data['Glucose'] += np.random.normal(0, 5, len(data))
    return drifted_data

def evaluate_master_clock_accuracy(y_true, y_pred_proba):
    """
    Evaluates the 'Master Clock' accuracy using AUC-ROC and F1-score.
    """
    auc_roc = roc_auc_score(y_true, y_pred_proba)
    
    # Convert probabilities to binary predictions for F1-score
    y_pred = (y_pred_proba > 0.5).astype(int)
    f1 = f1_score(y_true, y_pred)
    
    return auc_roc, f1

def create_monitoring_dashboard(initial_data, drifted_data, y_true, y_pred_proba):
    """
    Creates a monitoring dashboard using Plotly.
    """
    auc_roc, f1 = evaluate_master_clock_accuracy(y_true, y_pred_proba)

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Glucose Distribution (Initial vs. Drifted)", "AUC-ROC", "F1-Score", "Model Predictions"),
        specs=[[{"type": "histogram"}, {"type": "indicator"}],
               [{"type": "indicator"}, {"type": "scatter"}]]
    )

    # Glucose Distribution
    fig.add_trace(go.Histogram(x=initial_data['Glucose'], name='Initial', opacity=0.75), row=1, col=1)
    fig.add_trace(go.Histogram(x=drifted_data['Glucose'], name='Drifted', opacity=0.75), row=1, col=1)

    # AUC-ROC Indicator
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=auc_roc,
        title={'text': "AUC-ROC"},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={'axis': {'range': [0, 1]}}
    ), row=1, col=2)

    # F1-Score Indicator
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=f1,
        title={'text': "F1-Score"},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={'axis': {'range': [0, 1]}}
    ), row=2, col=1)
    
    # Predictions Scatter Plot
    fig.add_trace(go.Scatter(
        x=np.arange(len(y_true)), 
        y=y_pred_proba, 
        mode='markers', 
        name='Predictions',
        marker=dict(color=y_true, colorscale='Viridis', showscale=True)
    ), row=2, col=2)

    fig.update_layout(title_text="AETERNA Model Monitoring Dashboard")
    fig.show()

if __name__ == '__main__':
    # Create dummy data
    initial_data = pd.DataFrame({
        'Glucose': np.random.normal(100, 10, 1000),
        'BMI': np.random.normal(25, 3, 1000),
        'BloodPressure': np.random.normal(120, 15, 1000)
    })
    
    # Simulate data drift
    drifted_data = simulate_data_drift(initial_data)
    
    # Dummy truth labels and predictions
    y_true = np.random.randint(0, 2, 1000)
    y_pred_proba = np.random.rand(1000)
    
    # Create the dashboard
    create_monitoring_dashboard(initial_data, drifted_data, y_true, y_pred_proba)
