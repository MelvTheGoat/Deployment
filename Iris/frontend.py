import gradio as gr
import requests

# The live URL of your deployed Google Cloud Run API
API_URL = "https://iris-api-939427658637.us-central1.run.app/predict/"

def predict_flower(sepal_length, sepal_width, petal_length, petal_width):
    # 1. Package the inputs exactly how your FastAPI Pydantic model expects them
    payload = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width
    }
    
    # 2. Send the POST request to your cloud server
    try:
        response = requests.post(API_URL, json=payload)
        response.raise_for_status() # Check for errors
        data = response.json()
        
        # 3. Return a clean string combining the prediction and confidence
        species = data.get("species", "Unknown")
        return f"Predicted Species: {species.capitalize()}"
        
    except Exception as e:
        return f"Error connecting to API: {e}"

# Create the interactive UI with sliders
interface = gr.Interface(
    fn=predict_flower,
    inputs=[
        gr.Slider(minimum=0.1, maximum=10.0, step=0.1, value=5.1, label="Sepal Length (cm)"),
        gr.Slider(minimum=0.1, maximum=10.0, step=0.1, value=3.5, label="Sepal Width (cm)"),
        gr.Slider(minimum=0.1, maximum=10.0, step=0.1, value=3.4, label="Petal Length (cm)"),
        gr.Slider(minimum=0.1, maximum=10.0, step=0.1, value=2.2, label="Petal Width (cm)"),
    ],
    outputs=gr.Textbox(label="Model Output"),
    title="Iris Flower Classification Engine",
    description="Adjust the sliders to send live data to the FastAPI server on Google Cloud."
)

# Start the web app
if __name__ == "__main__":
    interface.launch(share=True)