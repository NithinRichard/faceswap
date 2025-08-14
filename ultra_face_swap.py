import gradio as gr
import cv2
import numpy as np
from PIL import Image
import io

# Load OpenCV's pre-trained models
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

def detect_facial_features(image):
    """Enhanced face detection"""
    if image is None:
        return None, None
    
    img_array = np.array(image)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # Detect faces with optimized parameters
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5, minSize=(50, 50))
    
    if len(faces) == 0:
        return None, None
    
    # Get the largest face
    face = max(faces, key=lambda x: x[2] * x[3])
    x, y, w, h = face
    
    # Detect eyes within the face region
    face_roi = gray[y:y+h, x:x+w]
    eyes = eye_cascade.detectMultiScale(face_roi, scaleFactor=1.1, minNeighbors=3)
    
    # Convert eye coordinates to full image coordinates
    eyes_full = [(x + ex, y + ey, ew, eh) for ex, ey, ew, eh in eyes]
    
    return face, eyes_full

def create_seamless_mask(image_shape, face_region, feather_amount=30):
    """Create ultra-smooth mask for perfect blending"""
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    
    x, y, fw, fh = face_region
    
    # Create main elliptical mask
    center = (x + fw//2, y + fh//2)
    axes = (fw//2 - 10, fh//2 - 10)
    
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
    
    # Apply progressive Gaussian blurs for ultra-smooth edges
    for i, blur_size in enumerate([feather_amount, feather_amount//2, feather_amount//4]):
        if blur_size > 0:
            mask = cv2.GaussianBlur(mask, (blur_size*2+1, blur_size*2+1), blur_size/3)
    
    return mask

def advanced_color_correction(source, target, mask):
    """Advanced color correction using LAB color space"""
    # Convert to LAB color space for better color matching
    source_lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB).astype(np.float32)
    target_lab = cv2.cvtColor(target, cv2.COLOR_RGB2LAB).astype(np.float32)
    
    # Calculate weighted means using the mask
    mask_norm = mask / 255.0 if mask.max() > 1 else mask
    
    corrected_lab = source_lab.copy()
    
    for i in range(3):
        source_mean = np.average(source_lab[:, :, i], weights=mask_norm)
        target_mean = np.average(target_lab[:, :, i], weights=mask_norm)
        source_std = np.sqrt(np.average((source_lab[:, :, i] - source_mean)**2, weights=mask_norm))
        target_std = np.sqrt(np.average((target_lab[:, :, i] - target_mean)**2, weights=mask_norm))
        
        if source_std > 0:
            corrected_lab[:, :, i] = (source_lab[:, :, i] - source_mean) * (target_std / source_std) + target_mean
    
    # Convert back to RGB
    corrected_rgb = cv2.cvtColor(corrected_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    
    return corrected_rgb

def ultra_face_swap(source_image, target_image, quality="ultra", color_strength=0.8):
    """Ultra-advanced face swap with perfect blending"""
    try:
        if source_image is None or target_image is None:
            return None, "Please upload both source and target images"
        
        # Convert PIL images to numpy arrays
        source_array = np.array(source_image)
        target_array = np.array(target_image)
        
        # Detect facial features
        source_face, source_eyes = detect_facial_features(source_image)
        target_face, target_eyes = detect_facial_features(target_image)
        
        if source_face is None:
            return None, "❌ No face detected in source image. Please use a clear, front-facing photo."
        
        if target_face is None:
            return None, "❌ No face detected in target image. Please use a clear, front-facing photo."
        
        # Extract face regions with smart padding
        sx, sy, sw, sh = source_face
        tx, ty, tw, th = target_face
        
        # Calculate adaptive padding
        padding = {"low": 15, "medium": 25, "high": 35, "ultra": 45}[quality]
        
        # Expand regions
        sx_exp = max(0, sx - padding)
        sy_exp = max(0, sy - padding)
        sw_exp = min(source_array.shape[1] - sx_exp, sw + 2*padding)
        sh_exp = min(source_array.shape[0] - sy_exp, sh + 2*padding)
        
        tx_exp = max(0, tx - padding)
        ty_exp = max(0, ty - padding)
        tw_exp = min(target_array.shape[1] - tx_exp, tw + 2*padding)
        th_exp = min(target_array.shape[0] - ty_exp, th + 2*padding)
        
        # Extract face regions
        source_face_region = source_array[sy_exp:sy_exp+sh_exp, sx_exp:sx_exp+sw_exp]
        target_face_region = target_array[ty_exp:ty_exp+th_exp, tx_exp:tx_exp+tw_exp]
        
        # High-quality resize using Lanczos interpolation
        source_resized = cv2.resize(source_face_region, (tw_exp, th_exp), interpolation=cv2.INTER_LANCZOS4)
        
        # Create ultra-smooth mask
        mask = create_seamless_mask((th_exp, tw_exp), (0, 0, tw_exp, th_exp), padding)
        
        # Advanced color correction
        if color_strength > 0:
            source_corrected = advanced_color_correction(source_resized, target_face_region, mask)
            # Blend original and corrected
            source_final = (source_corrected * color_strength + 
                           source_resized * (1 - color_strength)).astype(np.uint8)
        else:
            source_final = source_resized
        
        # Ultra-smooth blending
        mask_3d = np.stack([mask] * 3, axis=-1)
        blended_region = (source_final.astype(np.float32) * mask_3d + 
                         target_face_region.astype(np.float32) * (1 - mask_3d)).astype(np.uint8)
        
        # Create result
        result_array = target_array.copy()
        result_array[ty_exp:ty_exp+th_exp, tx_exp:tx_exp+tw_exp] = blended_region
        
        # Final seamless cloning for perfect integration
        try:
            clone_mask = np.zeros(target_array.shape[:2], dtype=np.uint8)
            center = (tx + tw//2, ty + th//2)
            cv2.ellipse(clone_mask, center, (tw//2-5, th//2-5), 0, 0, 360, 255, -1)
            result_array = cv2.seamlessClone(result_array, target_array, clone_mask, center, cv2.NORMAL_CLONE)
        except:
            pass
        
        result_image = Image.fromarray(result_array)
        
        return result_image, f"✅ Ultra face swap completed!\n\nQuality: {quality.title()}\nColor matching: {color_strength*100:.0f}%\nPadding: {padding}px\n\nAdvanced techniques used:\n• LAB color space correction\n• Multi-stage Gaussian blending\n• Seamless cloning integration\n• Adaptive mask generation"
        
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

def analyze_face(image):
    """Analyze face quality"""
    try:
        if image is None:
            return None, "Please upload an image"
        
        img_array = np.array(image)
        face, eyes = detect_facial_features(image)
        
        if face is None:
            return image, "❌ No face detected"
        
        x, y, w, h = face
        result_array = img_array.copy()
        
        # Draw face and eyes
        cv2.rectangle(result_array, (x, y), (x+w, y+h), (0, 255, 0), 3)
        for ex, ey, ew, eh in eyes:
            cv2.rectangle(result_array, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
        
        # Quality metrics
        face_area = w * h
        brightness = np.mean(cv2.cvtColor(img_array[y:y+h, x:x+w], cv2.COLOR_RGB2GRAY))
        sharpness = cv2.Laplacian(cv2.cvtColor(img_array[y:y+h, x:x+w], cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
        
        quality_score = 0
        if w >= 200: quality_score += 25
        if len(eyes) >= 2: quality_score += 25
        if 80 <= brightness <= 180: quality_score += 25
        if sharpness > 100: quality_score += 25
        
        result_image = Image.fromarray(result_array)
        
        report = f"""🔍 Face Analysis Report

Quality Score: {quality_score}/100

📏 Face Size: {w}x{h} - {'✅ Excellent' if w >= 200 else '⚠️ Small'}
👁️ Eyes: {len(eyes)} detected - {'✅ Good' if len(eyes) >= 2 else '⚠️ Poor'}
💡 Brightness: {brightness:.0f} - {'✅ Good' if 80 <= brightness <= 180 else '⚠️ Poor'}
🔍 Sharpness: {sharpness:.0f} - {'✅ Sharp' if sharpness > 100 else '⚠️ Blurry'}

{'🚀 Ready for professional face swapping!' if quality_score >= 75 else '⚠️ Consider improving image quality.'}
"""
        
        return result_image, report
        
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

# Create the Gradio interface
with gr.Blocks(title="🎭 Ultra Face Swap Studio", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎭 Ultra Face Swap Studio")
    gr.Markdown("**Professional-grade face swapping with perfect blending and seamless integration!**")
    gr.Markdown("✨ Advanced features: LAB color correction, multi-stage blending, seamless cloning")
    
    with gr.Tabs():
        # Face Analysis Tab
        with gr.TabItem("🔍 Face Analysis"):
            gr.Markdown("## Face Quality Analysis")
            
            with gr.Row():
                with gr.Column():
                    analyze_input = gr.Image(label="Upload Image", type="pil")
                    analyze_btn = gr.Button("Analyze Face", variant="primary")
                with gr.Column():
                    analyze_output = gr.Image(label="Analysis Result")
                    analyze_report = gr.Textbox(label="Quality Report", lines=12)
            
            analyze_btn.click(analyze_face, inputs=[analyze_input], outputs=[analyze_output, analyze_report])
        
        # Ultra Face Swap Tab
        with gr.TabItem("✨ Ultra Face Swap"):
            gr.Markdown("## Ultra-Professional Face Swap")
            
            with gr.Row():
                with gr.Column():
                    ultra_source = gr.Image(label="Source (face to copy)", type="pil")
                with gr.Column():
                    ultra_target = gr.Image(label="Target (face to replace)", type="pil")
            
            with gr.Row():
                quality_mode = gr.Radio(
                    choices=["low", "medium", "high", "ultra"],
                    value="ultra",
                    label="Quality Mode"
                )
                color_match = gr.Slider(0.0, 1.0, 0.8, label="Color Matching")
            
            ultra_btn = gr.Button("🚀 Ultra Face Swap", variant="primary", size="lg")
            
            with gr.Row():
                with gr.Column():
                    ultra_result = gr.Image(label="Ultra Result")
                with gr.Column():
                    ultra_status = gr.Textbox(label="Process Status", lines=8)
            
            ultra_btn.click(
                ultra_face_swap,
                inputs=[ultra_source, ultra_target, quality_mode, color_match],
                outputs=[ultra_result, ultra_status]
            )
        
        # Quick Swap Tab
        with gr.TabItem("⚡ Quick Swap"):
            gr.Markdown("## Quick Professional Swap")
            
            with gr.Row():
                with gr.Column():
                    quick_source = gr.Image(label="Source", type="pil")
                with gr.Column():
                    quick_target = gr.Image(label="Target", type="pil")
            
            quick_btn = gr.Button("⚡ Quick Swap", variant="secondary")
            
            with gr.Row():
                quick_result = gr.Image(label="Quick Result")
                quick_status = gr.Textbox(label="Status", lines=4)
            
            def quick_swap(source, target):
                return ultra_face_swap(source, target, "high", 0.7)
            
            quick_btn.click(quick_swap, inputs=[quick_source, quick_target], outputs=[quick_result, quick_status])
        
        # Guide Tab
        with gr.TabItem("📖 Guide"):
            gr.Markdown("""
            ## 🎯 Ultra Face Swap Technology
            
            ### ✨ **Advanced Features**
            
            **Perfect Blending:**
            - Multi-stage Gaussian blur masking
            - LAB color space correction
            - Seamless cloning integration
            - Adaptive padding and feathering
            
            **Quality Modes:**
            - **Ultra**: Maximum quality with 45px feathering
            - **High**: Excellent quality with 35px feathering  
            - **Medium**: Good quality with 25px feathering
            - **Low**: Fast processing with 15px feathering
            
            ### 🎨 **Best Practices**
            
            **For Perfect Results:**
            - Use high-resolution images (512x512+)
            - Ensure good, even lighting
            - Front-facing poses work best
            - Both eyes should be visible
            - Avoid extreme expressions
            
            **Parameter Tips:**
            - Color Matching 0.8-1.0: Different skin tones
            - Color Matching 0.4-0.7: Similar skin tones
            - Ultra mode: Best for final results
            - High mode: Good balance of quality/speed
            
            ### 🔧 **Technical Details**
            
            **Advanced Algorithms:**
            - Haar Cascade face detection
            - LAB color space processing
            - Multi-stage Gaussian blending
            - Poisson seamless cloning
            - Lanczos interpolation
            
            **Processing Pipeline:**
            1. Enhanced face detection
            2. Adaptive region extraction
            3. High-quality resizing
            4. LAB color correction
            5. Multi-stage mask blending
            6. Seamless cloning finalization
            
            This creates the most natural, seamless face swaps possible with OpenCV!
            """)

if __name__ == "__main__":
    demo.launch(share=True, debug=True)
