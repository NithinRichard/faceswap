import gradio as gr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import io

# Global variables to store models and data
models = {}
datasets = {}
scalers = {}

def load_sample_datasets():
    """Load sample datasets for demonstration"""
    global datasets

    # Load sklearn datasets
    iris = load_iris()
    wine = load_wine()
    cancer = load_breast_cancer()

    datasets['iris'] = {
        'data': iris.data,
        'target': iris.target,
        'feature_names': iris.feature_names,
        'target_names': iris.target_names,
        'description': 'Iris flower classification dataset'
    }

    datasets['wine'] = {
        'data': wine.data,
        'target': wine.target,
        'feature_names': wine.feature_names,
        'target_names': wine.target_names,
        'description': 'Wine quality classification dataset'
    }

    datasets['cancer'] = {
        'data': cancer.data,
        'target': cancer.target,
        'feature_names': cancer.feature_names,
        'target_names': cancer.target_names,
        'description': 'Breast cancer classification dataset'
    }

def train_model(dataset_name, model_type, test_size=0.2):
    """Train a machine learning model on selected dataset"""
    global models, scalers

    if dataset_name not in datasets:
        return "Dataset not found!", None

    # Get dataset
    data = datasets[dataset_name]
    X, y = data['data'], data['target']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Initialize model
    if model_type == "Random Forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_type == "Logistic Regression":
        model = LogisticRegression(random_state=42, max_iter=1000)
    elif model_type == "SVM":
        model = SVC(random_state=42, probability=True)
    else:
        return "Model type not supported!", None

    # Train model
    model.fit(X_train_scaled, y_train)

    # Make predictions
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    # Store model and scaler
    model_key = f"{dataset_name}_{model_type.replace(' ', '_')}"
    models[model_key] = model
    scalers[model_key] = scaler

    # Generate classification report
    report = classification_report(y_test, y_pred, target_names=data['target_names'])

    # Create confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=data['target_names'],
                yticklabels=data['target_names'])
    plt.title(f'Confusion Matrix - {model_type} on {dataset_name.title()}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    # Save plot to PIL Image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    confusion_matrix_image = Image.open(buf)
    plt.close()

    result_text = f"""Model: {model_type}
Dataset: {dataset_name.title()}
Accuracy: {accuracy:.4f}

Classification Report:
{report}

Model saved as: {model_key}
"""

    return result_text, confusion_matrix_image

def predict_iris(model_choice, sepal_length, sepal_width, petal_length, petal_width):
    """Make prediction for Iris dataset"""
    model_key = f"iris_{model_choice.replace(' ', '_')}"

    if model_key not in models:
        return "Model not trained! Please train the model first."

    model = models[model_key]
    scaler = scalers[model_key]

    # Prepare features
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    features_scaled = scaler.transform(features)

    # Make prediction
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]

    target_names = datasets['iris']['target_names']

    result = f"Predicted Class: {target_names[prediction]}\n\n"
    result += "Class Probabilities:\n"
    for class_name, prob in zip(target_names, probabilities):
        result += f"{class_name}: {prob:.4f}\n"

    return result

def make_prediction(model_key, *features):
    """Make prediction for any trained model"""
    if model_key not in models:
        return "Model not found or not trained!"

    model = models[model_key]
    scaler = scalers[model_key]

    # Determine dataset from model_key
    dataset_name = model_key.split('_')[0]

    if dataset_name not in datasets:
        return f"Dataset info not found for {dataset_name}!"

    data_info = datasets[dataset_name]
    feature_names = data_info['feature_names']
    expected_features_count = len(feature_names)

    # The features argument will contain 10 values from the UI (some might be 0/hidden).
    # We should take the first `expected_features_count`.
    if len(features) < expected_features_count:
        return f"Not enough features provided. Expected {expected_features_count}, got {len(features)}."

    current_features = list(features)[:expected_features_count]

    # Prepare features
    features_array = np.array([current_features])
    try:
        features_scaled = scaler.transform(features_array)
    except Exception as e:
        return f"Error scaling features: {str(e)}"

    # Make prediction
    try:
        prediction = model.predict(features_scaled)[0]
    except Exception as e:
        return f"Error making prediction: {str(e)}"

    target_names = data_info['target_names']

    result = f"Predicted Class: {target_names[prediction]}\n\n"

    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(features_scaled)[0]
            result += "Class Probabilities:\n"
            for class_name, prob in zip(target_names, probabilities):
                result += f"{class_name}: {prob:.4f}\n"
        except Exception:
            pass

    return result

def create_feature_importance_plot(model_key):
    """Create feature importance plot for tree-based models"""
    if model_key not in models:
        return None

    model = models[model_key]
    if not hasattr(model, 'feature_importances_'):
        return None

    dataset_name = model_key.split('_')[0]
    feature_names = datasets[dataset_name]['feature_names']

    # Create feature importance plot
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig = go.Figure(data=[
        go.Bar(x=[feature_names[i] for i in indices],
               y=[importances[i] for i in indices])
    ])
    fig.update_layout(
        title=f'Feature Importance - {model_key}',
        xaxis_title='Features',
        yaxis_title='Importance',
        xaxis_tickangle=-45
    )

    return fig

def explore_dataset(dataset_name):
    """Explore and visualize dataset"""
    if dataset_name not in datasets:
        return "Dataset not found!", None

    data = datasets[dataset_name]
    X, y = data['data'], data['target']

    # Create DataFrame
    df = pd.DataFrame(X, columns=data['feature_names'])
    df['target'] = y
    df['target_name'] = [data['target_names'][i] for i in y]

    # Basic statistics
    stats = df.describe()

    # Create correlation heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    correlation_matrix = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=0.5)
    plt.title(f'Feature Correlation Matrix - {dataset_name.title()}')
    plt.tight_layout()

    # Save plot to PIL Image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    correlation_image = Image.open(buf)
    plt.close()

    # Create distribution plots
    if len(data['feature_names']) >= 2:
        fig_dist = px.scatter_matrix(
            df,
            dimensions=data['feature_names'][:4],  # First 4 features
            color='target_name',
            title=f'Feature Distribution - {dataset_name.title()}'
        )
        fig_dist.update_layout(height=600)
    else:
        fig_dist = None

    stats_text = f"""
    Dataset: {dataset_name.title()}
    Description: {data['description']}

    Shape: {X.shape}
    Features: {len(data['feature_names'])}
    Classes: {len(data['target_names'])}
    Class Names: {', '.join(data['target_names'])}

    Basic Statistics:
    {stats.to_string()}
    """

    return stats_text, correlation_image, fig_dist

# Initialize datasets
load_sample_datasets()

# Create Gradio interface with tabs
with gr.Blocks(title="Machine Learning Playground", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🤖 Machine Learning Playground")
    gr.Markdown("Explore datasets, train models, and make predictions with this interactive ML app!")

    with gr.Tabs():
        # Dataset Exploration Tab
        with gr.TabItem("📊 Dataset Exploration"):
            gr.Markdown("## Explore Sample Datasets")

            with gr.Row():
                dataset_dropdown = gr.Dropdown(
                    choices=list(datasets.keys()),
                    value="iris",
                    label="Select Dataset"
                )
                explore_btn = gr.Button("Explore Dataset", variant="primary")

            with gr.Row():
                with gr.Column():
                    dataset_info = gr.Textbox(
                        label="Dataset Information",
                        lines=15,
                        max_lines=20
                    )
                with gr.Column():
                    correlation_plot = gr.Image(label="Correlation Matrix")

            distribution_plot = gr.Plot(label="Feature Distributions")

            explore_btn.click(
                explore_dataset,
                inputs=[dataset_dropdown],
                outputs=[dataset_info, correlation_plot, distribution_plot]
            )

        # Model Training Tab
        with gr.TabItem("🎯 Model Training"):
            gr.Markdown("## Train Machine Learning Models")

            with gr.Row():
                train_dataset = gr.Dropdown(
                    choices=list(datasets.keys()),
                    value="iris",
                    label="Select Dataset"
                )
                model_type = gr.Dropdown(
                    choices=["Random Forest", "Logistic Regression", "SVM"],
                    value="Random Forest",
                    label="Select Model"
                )
                test_size_slider = gr.Slider(
                    minimum=0.1,
                    maximum=0.5,
                    value=0.2,
                    step=0.05,
                    label="Test Size"
                )

            train_btn = gr.Button("Train Model", variant="primary")

            with gr.Row():
                with gr.Column():
                    training_results = gr.Textbox(
                        label="Training Results",
                        lines=15,
                        max_lines=20
                    )
                with gr.Column():
                    confusion_matrix_plot = gr.Image(label="Confusion Matrix")

            feature_importance_plot = gr.Plot(label="Feature Importance (Random Forest only)")
            trained_model_key = gr.State()

            def train_and_plot(dataset, model, test_size):
                result_text, cm_plot, model_key = train_model(dataset, model, test_size)
                importance_plot = create_feature_importance_plot(model_key) if model == "Random Forest" else None
                return result_text, cm_plot, importance_plot, model_key

            train_btn.click(
                train_and_plot,
                inputs=[train_dataset, model_type, test_size_slider],
                outputs=[training_results, confusion_matrix_plot, feature_importance_plot, trained_model_key]
            )

        # Prediction Tab
        with gr.TabItem("🔮 Make Predictions"):
            gr.Markdown("## Make Predictions with Trained Models")

            model_selector = gr.Dropdown(
                choices=[],
                label="Select Trained Model",
                info="Train a model first in the Model Training tab"
            )

            # Dynamic input creation based on selected model
            prediction_inputs = gr.State([])
            prediction_output = gr.Textbox(
                label="Prediction Results",
                lines=8,
                max_lines=10
            )

            def update_model_choices():
                return gr.Dropdown(choices=list(models.keys()))

            def create_prediction_interface(model_key):
                if not model_key or model_key not in models:
                    # Return 10 invisible inputs + message
                    return (*[gr.Number(visible=False, value=0.0) for _ in range(10)], "Please select a valid model")

                dataset_name = model_key.split('_')[0]
                feature_names = datasets[dataset_name]['feature_names']

                # Create list of updates for each input
                updates = []
                for i in range(10):
                    if i < len(feature_names):
                        updates.append(gr.Number(
                            label=feature_names[i],
                            visible=True,
                            value=0.0
                        ))
                    else:
                        updates.append(gr.Number(visible=False, value=0.0))

                return (*updates, f"Enter values for {len(feature_names)} features")

            # Create 10 number inputs (will be shown/hidden based on dataset)
            feature_inputs = []
            for i in range(10):
                feature_inputs.append(gr.Number(label=f"Feature {i+1}", visible=False))

            predict_btn = gr.Button("Make Prediction", variant="primary")
            refresh_models_btn = gr.Button("Refresh Model List", variant="secondary")

            # Update model choices when refresh button is clicked
            refresh_models_btn.click(
                lambda: gr.Dropdown(choices=list(models.keys())),
                outputs=[model_selector]
            )

            # Update input fields when model is selected
            model_selector.change(
                create_prediction_interface,
                inputs=[model_selector],
                outputs=feature_inputs + [prediction_output]
            )

            # Make prediction
            predict_btn.click(
                lambda model_key, *features: make_prediction(model_key, *features) if model_key else "Please select a model",
                inputs=[model_selector] + feature_inputs,
                outputs=[prediction_output]
            )

        # Data Upload Tab
        with gr.TabItem("📁 Upload Your Data"):
            gr.Markdown("## Upload and Analyze Your Own Dataset")
            gr.Markdown("Upload a CSV file with your data. The last column should be the target variable.")

            file_upload = gr.File(
                label="Upload CSV File",
                file_types=[".csv"]
            )

            upload_info = gr.Textbox(
                label="Upload Information",
                lines=10,
                max_lines=15
            )

            def process_uploaded_file(file):
                if file is None:
                    return "No file uploaded"

                try:
                    # Read CSV file
                    df = pd.read_csv(file.name)

                    info = f"""
                    File uploaded successfully!

                    Dataset Shape: {df.shape}
                    Columns: {list(df.columns)}

                    First 5 rows:
                    {df.head().to_string()}

                    Data Types:
                    {df.dtypes.to_string()}

                    Missing Values:
                    {df.isnull().sum().to_string()}

                    Basic Statistics:
                    {df.describe().to_string()}
                    """

                    return info

                except Exception as e:
                    return f"Error processing file: {str(e)}"

            file_upload.change(
                process_uploaded_file,
                inputs=[file_upload],
                outputs=[upload_info]
            )

# Launch the app
if __name__ == "__main__":
    demo.launch(share=True, debug=True)
