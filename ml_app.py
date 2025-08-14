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

    try:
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

        result_text = f"""✅ Model Training Complete!

Model: {model_type}
Dataset: {dataset_name.title()}
Accuracy: {accuracy:.4f}
Training Samples: {len(X_train)}
Test Samples: {len(X_test)}

Classification Report:
{report}

Model saved as: {model_key}
You can now use this model for predictions!
"""

        return result_text, confusion_matrix_image

    except Exception as e:
        return f"Error training model: {str(e)}", None

def predict_iris(model_choice, sepal_length, sepal_width, petal_length, petal_width):
    """Make prediction for Iris dataset"""
    try:
        model_key = f"iris_{model_choice.replace(' ', '_')}"

        if model_key not in models:
            return f"❌ Model not trained! Please train the '{model_choice}' model on the Iris dataset first."

        model = models[model_key]
        scaler = scalers[model_key]

        # Prepare features
        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        features_scaled = scaler.transform(features)

        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]

        target_names = datasets['iris']['target_names']

        result = f"🌸 Iris Species Prediction\n\n"
        result += f"Input Features:\n"
        result += f"• Sepal Length: {sepal_length} cm\n"
        result += f"• Sepal Width: {sepal_width} cm\n"
        result += f"• Petal Length: {petal_length} cm\n"
        result += f"• Petal Width: {petal_width} cm\n\n"
        result += f"🎯 Predicted Species: {target_names[prediction]}\n\n"
        result += "📊 Class Probabilities:\n"
        for class_name, prob in zip(target_names, probabilities):
            result += f"• {class_name}: {prob:.4f} ({prob*100:.1f}%)\n"

        return result

    except Exception as e:
        return f"Error making prediction: {str(e)}"

def explore_dataset(dataset_name):
    """Explore and visualize dataset"""
    try:
        if dataset_name not in datasets:
            return "Dataset not found!", None, None

        data = datasets[dataset_name]
        X, y = data['data'], data['target']

        # Create DataFrame
        df = pd.DataFrame(X, columns=data['feature_names'])
        df['target'] = y
        df['target_name'] = [data['target_names'][i] for i in y]

        # Basic statistics
        stats = df.describe()

        # Create correlation heatmap
        plt.figure(figsize=(10, 8))
        correlation_matrix = df.select_dtypes(include=[np.number]).corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                    square=True, linewidths=0.5, fmt='.2f')
        plt.title(f'Feature Correlation Matrix - {dataset_name.title()}')
        plt.tight_layout()

        # Save plot to PIL Image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        correlation_image = Image.open(buf)
        plt.close()

        # Create distribution plot using plotly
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

        stats_text = f"""📊 Dataset: {dataset_name.title()}
📝 Description: {data['description']}

📏 Shape: {X.shape[0]} samples, {X.shape[1]} features
🎯 Classes: {len(data['target_names'])}
🏷️  Class Names: {', '.join(data['target_names'])}

📈 Feature Names:
{chr(10).join([f"• {name}" for name in data['feature_names']])}

📊 Basic Statistics:
{stats.to_string()}
"""

        return stats_text, correlation_image, fig_dist

    except Exception as e:
        return f"Error exploring dataset: {str(e)}", None, None

def process_uploaded_file(file):
    """Process uploaded CSV file"""
    if file is None:
        return "No file uploaded"

    try:
        # Read CSV file
        df = pd.read_csv(file.name)

        info = f"""📁 File uploaded successfully!

📏 Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns
📋 Columns: {', '.join(df.columns)}

🔍 First 5 rows:
{df.head().to_string()}

📊 Data Types:
{df.dtypes.to_string()}

❓ Missing Values:
{df.isnull().sum().to_string()}

📈 Basic Statistics:
{df.describe().to_string()}
"""

        return info

    except Exception as e:
        return f"❌ Error processing file: {str(e)}"

# Initialize datasets
load_sample_datasets()

# Create Gradio interface with tabs
with gr.Blocks(title="🤖 ML Playground", theme=gr.themes.Soft()) as demo:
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
                        lines=20,
                        max_lines=25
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
                        lines=20,
                        max_lines=25
                    )
                with gr.Column():
                    confusion_matrix_plot = gr.Image(label="Confusion Matrix")

            train_btn.click(
                train_model,
                inputs=[train_dataset, model_type, test_size_slider],
                outputs=[training_results, confusion_matrix_plot]
            )

        # Iris Prediction Tab
        with gr.TabItem("🌸 Iris Prediction"):
            gr.Markdown("## Make Predictions on Iris Dataset")
            gr.Markdown("Train a model on the Iris dataset first, then enter flower measurements to predict the species.")

            with gr.Row():
                iris_model_choice = gr.Dropdown(
                    choices=["Random Forest", "Logistic Regression", "SVM"],
                    value="Random Forest",
                    label="Select Model Type"
                )

            with gr.Row():
                with gr.Column():
                    sepal_length = gr.Number(label="Sepal Length (cm)", value=5.1)
                    sepal_width = gr.Number(label="Sepal Width (cm)", value=3.5)
                with gr.Column():
                    petal_length = gr.Number(label="Petal Length (cm)", value=1.4)
                    petal_width = gr.Number(label="Petal Width (cm)", value=0.2)

            predict_iris_btn = gr.Button("Predict Iris Species", variant="primary")
            iris_prediction_output = gr.Textbox(
                label="Prediction Results",
                lines=12,
                max_lines=15
            )

            predict_iris_btn.click(
                predict_iris,
                inputs=[iris_model_choice, sepal_length, sepal_width, petal_length, petal_width],
                outputs=[iris_prediction_output]
            )

        # Data Upload Tab
        with gr.TabItem("📁 Upload Your Data"):
            gr.Markdown("## Upload and Analyze Your Own Dataset")
            gr.Markdown("Upload a CSV file with your data for analysis.")

            file_upload = gr.File(
                label="Upload CSV File",
                file_types=[".csv"]
            )

            upload_info = gr.Textbox(
                label="File Analysis",
                lines=20,
                max_lines=25
            )

            file_upload.change(
                process_uploaded_file,
                inputs=[file_upload],
                outputs=[upload_info]
            )

# Initialize datasets
load_sample_datasets()

# Launch the app
if __name__ == "__main__":
    demo.launch(share=True, debug=True)