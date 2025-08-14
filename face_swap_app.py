import gradio as gr
import cv2
import numpy as np
from PIL import Image
import io

# Load OpenCV's pre-trained face detection model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def detect_faces_opencv(image):
    """Detect faces using OpenCV's Haar Cascade"""
    if image is None:
        return []

    # Convert PIL to numpy array and then to grayscale
    img_array = np.array(image)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    return faces

def simple_face_swap(source_image, target_image):
    """Perform a simple face swap between two images using OpenCV"""
    try:
        if source_image is None or target_image is None:
            return None, "Please upload both source and target images"

        # Convert PIL images to numpy arrays
        source_array = np.array(source_image)
        target_array = np.array(target_image)

        # Convert to grayscale for face detection
        source_gray = cv2.cvtColor(source_array, cv2.COLOR_RGB2GRAY)
        target_gray = cv2.cvtColor(target_array, cv2.COLOR_RGB2GRAY)

        # Detect faces
        source_faces = face_cascade.detectMultiScale(source_gray, 1.1, 4)
        target_faces = face_cascade.detectMultiScale(target_gray, 1.1, 4)

        if len(source_faces) == 0:
            return None, "No face detected in source image"

        if len(target_faces) == 0:
            return None, "No face detected in target image"

        # Get the largest face from each image
        source_face = max(source_faces, key=lambda x: x[2] * x[3])  # largest by area
        target_face = max(target_faces, key=lambda x: x[2] * x[3])

        # Extract face coordinates
        sx, sy, sw, sh = source_face
        tx, ty, tw, th = target_face

        # Extract face from source image
        source_face_img = source_array[sy:sy+sh, sx:sx+sw]

        # Resize source face to match target face dimensions
        source_face_resized = cv2.resize(source_face_img, (tw, th))

        # Create result image (copy of target)
        result_array = target_array.copy()

        # Replace target face with source face
        result_array[ty:ty+th, tx:tx+tw] = source_face_resized

        # Convert back to PIL Image
        result_image = Image.fromarray(result_array)

        return result_image, "Face swap completed successfully!"

    except Exception as e:
        return None, f"Error during face swap: {str(e)}"

def advanced_face_swap(source_image, target_image, blend_ratio=0.8):
    """Perform advanced face swap with blending"""
    try:
        if source_image is None or target_image is None:
            return None, "Please upload both source and target images"

        # Convert PIL images to numpy arrays
        source_array = np.array(source_image)
        target_array = np.array(target_image)

        # Convert to grayscale for face detection
        source_gray = cv2.cvtColor(source_array, cv2.COLOR_RGB2GRAY)
        target_gray = cv2.cvtColor(target_array, cv2.COLOR_RGB2GRAY)

        # Detect faces
        source_faces = face_cascade.detectMultiScale(source_gray, 1.1, 4)
        target_faces = face_cascade.detectMultiScale(target_gray, 1.1, 4)

        if len(source_faces) == 0:
            return None, "No face detected in source image"

        if len(target_faces) == 0:
            return None, "No face detected in target image"

        # Get the largest face from each image
        source_face = max(source_faces, key=lambda x: x[2] * x[3])
        target_face = max(target_faces, key=lambda x: x[2] * x[3])

        # Extract face coordinates with padding
        sx, sy, sw, sh = source_face
        tx, ty, tw, th = target_face

        # Add padding
        padding = 10
        sx = max(0, sx - padding)
        sy = max(0, sy - padding)
        sw = min(source_array.shape[1] - sx, sw + 2*padding)
        sh = min(source_array.shape[0] - sy, sh + 2*padding)

        tx = max(0, tx - padding)
        ty = max(0, ty - padding)
        tw = min(target_array.shape[1] - tx, tw + 2*padding)
        th = min(target_array.shape[0] - ty, th + 2*padding)

        # Extract face regions
        source_face_img = source_array[sy:sy+sh, sx:sx+sw]

        # Resize source face to match target face dimensions
        source_face_resized = cv2.resize(source_face_img, (tw, th))

        # Create result image
        result_array = target_array.copy()

        # Get target face region
        target_face_region = result_array[ty:ty+th, tx:tx+tw]

        # Ensure dimensions match
        if target_face_region.shape[:2] == source_face_resized.shape[:2]:
            # Blend the faces
            blended_face = cv2.addWeighted(
                target_face_region, 1 - blend_ratio,
                source_face_resized, blend_ratio,
                0
            )

            # Replace target face with blended face
            result_array[ty:ty+th, tx:tx+tw] = blended_face
        else:
            # Fallback to simple replacement if dimensions don't match
            result_array[ty:ty+th, tx:tx+tw] = source_face_resized

        # Convert back to PIL Image
        result_image = Image.fromarray(result_array)

        return result_image, f"Advanced face swap completed with {blend_ratio:.1f} blend ratio!"

    except Exception as e:
        return None, f"Error during advanced face swap: {str(e)}"

def detect_and_highlight_faces(image):
    """Detect faces in an image and highlight them using OpenCV"""
    try:
        if image is None:
            return None, "Please upload an image"

        # Convert PIL to numpy array
        img_array = np.array(image)

        # Convert to grayscale for face detection
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) == 0:
            return image, "No faces detected in the image"

        # Draw rectangles around faces
        result_array = img_array.copy()

        for i, (x, y, w, h) in enumerate(faces):
            # Draw rectangle
            cv2.rectangle(result_array, (x, y), (x+w, y+h), (0, 255, 0), 3)

            # Add face number
            cv2.putText(result_array, f"Face {i+1}", (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        result_image = Image.fromarray(result_array)

        return result_image, f"Detected {len(faces)} face(s) in the image"

    except Exception as e:
        return None, f"Error detecting faces: {str(e)}"

def create_sample_images():
    """Create sample images for demonstration"""
    # Create simple colored rectangles as placeholder images
    sample1 = Image.new('RGB', (300, 300), color='lightblue')
    sample2 = Image.new('RGB', (300, 300), color='lightcoral')
    
    return sample1, sample2

# Create the Gradio interface
with gr.Blocks(title="🎭 Face Swap App", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎭 Face Swap Application")
    gr.Markdown("Upload images to detect faces and perform face swapping!")
    gr.Markdown("⚠️ **Note**: This app requires images with clear, front-facing faces for best results.")
    
    with gr.Tabs():
        # Face Detection Tab
        with gr.TabItem("👁️ Face Detection"):
            gr.Markdown("## Detect and Highlight Faces")
            gr.Markdown("Upload an image to detect and highlight all faces in it.")
            
            with gr.Row():
                with gr.Column():
                    detect_input = gr.Image(
                        label="Upload Image for Face Detection",
                        type="pil"
                    )
                    detect_btn = gr.Button("Detect Faces", variant="primary")
                
                with gr.Column():
                    detect_output = gr.Image(label="Faces Detected")
                    detect_status = gr.Textbox(label="Detection Status", lines=3)
            
            detect_btn.click(
                detect_and_highlight_faces,
                inputs=[detect_input],
                outputs=[detect_output, detect_status]
            )
        
        # Simple Face Swap Tab
        with gr.TabItem("🔄 Simple Face Swap"):
            gr.Markdown("## Simple Face Swap")
            gr.Markdown("Swap faces between two images. The face from the source image will replace the face in the target image.")
            
            with gr.Row():
                with gr.Column():
                    source_input = gr.Image(
                        label="Source Image (face to copy)",
                        type="pil"
                    )
                with gr.Column():
                    target_input = gr.Image(
                        label="Target Image (face to replace)",
                        type="pil"
                    )
            
            simple_swap_btn = gr.Button("Perform Simple Face Swap", variant="primary")
            
            with gr.Row():
                with gr.Column():
                    simple_result = gr.Image(label="Face Swap Result")
                with gr.Column():
                    simple_status = gr.Textbox(label="Swap Status", lines=5)
            
            simple_swap_btn.click(
                simple_face_swap,
                inputs=[source_input, target_input],
                outputs=[simple_result, simple_status]
            )
        
        # Advanced Face Swap Tab
        with gr.TabItem("✨ Advanced Face Swap"):
            gr.Markdown("## Advanced Face Swap with Blending")
            gr.Markdown("Perform face swap with adjustable blending for more natural results.")
            
            with gr.Row():
                with gr.Column():
                    adv_source_input = gr.Image(
                        label="Source Image (face to copy)",
                        type="pil"
                    )
                with gr.Column():
                    adv_target_input = gr.Image(
                        label="Target Image (face to replace)",
                        type="pil"
                    )
            
            blend_slider = gr.Slider(
                minimum=0.1,
                maximum=1.0,
                value=0.8,
                step=0.1,
                label="Blend Ratio (higher = more source face)"
            )
            
            advanced_swap_btn = gr.Button("Perform Advanced Face Swap", variant="primary")
            
            with gr.Row():
                with gr.Column():
                    advanced_result = gr.Image(label="Advanced Face Swap Result")
                with gr.Column():
                    advanced_status = gr.Textbox(label="Swap Status", lines=5)
            
            advanced_swap_btn.click(
                advanced_face_swap,
                inputs=[adv_source_input, adv_target_input, blend_slider],
                outputs=[advanced_result, advanced_status]
            )
        
        # Instructions Tab
        with gr.TabItem("📖 Instructions"):
            gr.Markdown("""
            ## How to Use the Face Swap App
            
            ### 🎯 **Best Practices for Good Results:**
            
            1. **Image Quality**:
               - Use high-resolution images (at least 512x512 pixels)
               - Ensure good lighting and clear visibility
               - Avoid blurry or low-quality images
            
            2. **Face Requirements**:
               - Faces should be front-facing (not profile views)
               - Eyes, nose, and mouth should be clearly visible
               - Avoid heavy shadows or extreme lighting
               - One clear face per image works best
            
            3. **Image Format**:
               - Supported formats: JPG, PNG, WEBP
               - Square or portrait orientation works best
               - Avoid very wide landscape images
            
            ### 🔧 **How Each Tab Works:**
            
            **👁️ Face Detection**: 
            - Upload any image to see if faces can be detected
            - Green rectangles will highlight detected faces
            - Use this to test if your images are suitable
            
            **🔄 Simple Face Swap**: 
            - Direct face replacement without blending
            - Faster processing but less natural results
            - Good for testing and quick swaps
            
            **✨ Advanced Face Swap**: 
            - Uses blending for more natural results
            - Adjustable blend ratio for fine-tuning
            - Better quality but slightly slower
            
            ### ⚠️ **Troubleshooting:**
            
            - **"No face detected"**: Try images with clearer, front-facing faces
            - **Poor results**: Adjust blend ratio or try different images
            - **App errors**: Ensure images are not corrupted and in supported formats
            
            ### 🎨 **Tips for Best Results:**
            
            - Use images where faces are similar in size
            - Ensure both faces have similar lighting conditions
            - Experiment with different blend ratios (0.6-0.9 usually works well)
            - For best quality, use images with similar face angles
            """)

# Launch the app
if __name__ == "__main__":
    demo.launch(share=True, debug=True)
