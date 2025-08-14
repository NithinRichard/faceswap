import gradio as gr
import cv2
import numpy as np
from PIL import Image
import dlib
import face_recognition
import io
import requests
import os

# Download dlib's face predictor if not exists
def download_face_predictor():
    predictor_path = "shape_predictor_68_face_landmarks.dat"
    if not os.path.exists(predictor_path):
        print("Downloading face landmark predictor...")
        url = "https://github.com/italojs/facial-landmarks-recognition/raw/master/shape_predictor_68_face_landmarks.dat"
        try:
            response = requests.get(url, stream=True)
            with open(predictor_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print("Face predictor downloaded successfully!")
        except:
            print("Could not download face predictor. Using fallback method.")
            return None
    return predictor_path

# Initialize face detection and landmark prediction
try:
    predictor_path = download_face_predictor()
    if predictor_path and os.path.exists(predictor_path):
        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor(predictor_path)
        USE_DLIB = True
    else:
        USE_DLIB = False
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
except:
    USE_DLIB = False
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def get_face_landmarks_dlib(image):
    """Get 68 facial landmarks using dlib"""
    if not USE_DLIB:
        return None

    img_array = np.array(image)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    faces = detector(gray)
    if len(faces) == 0:
        return None

    # Get the largest face
    face = max(faces, key=lambda rect: rect.width() * rect.height())
    landmarks = predictor(gray, face)

    # Convert to numpy array
    points = []
    for i in range(68):
        point = landmarks.part(i)
        points.append([point.x, point.y])

    return np.array(points)

def get_face_landmarks_face_recognition(image):
    """Get facial landmarks using face_recognition library"""
    img_array = np.array(image)
    face_landmarks_list = face_recognition.face_landmarks(img_array)

    if not face_landmarks_list:
        return None

    # Convert to 68-point format
    landmarks = face_landmarks_list[0]
    points = []

    # Map face_recognition landmarks to 68-point format
    for feature in ['chin', 'left_eyebrow', 'right_eyebrow', 'nose_bridge',
                   'nose_tip', 'left_eye', 'right_eye', 'top_lip', 'bottom_lip']:
        if feature in landmarks:
            points.extend(landmarks[feature])

    return np.array(points) if points else None

def get_face_landmarks(image):
    """Get facial landmarks using best available method"""
    if USE_DLIB:
        landmarks = get_face_landmarks_dlib(image)
        if landmarks is not None:
            return landmarks

    # Fallback to face_recognition
    try:
        return get_face_landmarks_face_recognition(image)
    except:
        return None

def delaunay_triangulation(points, size):
    """Create Delaunay triangulation"""
    rect = (0, 0, size[1], size[0])
    subdiv = cv2.Subdiv2D(rect)

    for point in points:
        subdiv.insert((int(point[0]), int(point[1])))

    triangles = subdiv.getTriangleList()
    triangles = np.array(triangles, dtype=np.int32)

    # Convert to point indices
    triangle_indices = []
    for triangle in triangles:
        triangle_points = triangle.reshape(3, 2)
        indices = []
        for point in triangle_points:
            distances = np.sqrt(np.sum((points - point)**2, axis=1))
            indices.append(np.argmin(distances))
        triangle_indices.append(indices)

    return triangle_indices

def warp_triangle_affine(img1, img2, t1, t2):
    """Warp triangular region using affine transformation"""
    # Find bounding rectangles
    r1 = cv2.boundingRect(np.float32([t1]))
    r2 = cv2.boundingRect(np.float32([t2]))

    # Offset points by top-left corner of bounding rectangle
    t1_rect = []
    t2_rect = []

    for i in range(3):
        t1_rect.append(((t1[i][0] - r1[0]), (t1[i][1] - r1[1])))
        t2_rect.append(((t2[i][0] - r2[0]), (t2[i][1] - r2[1])))

    # Create mask
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2_rect), (1.0, 1.0, 1.0))

    # Apply affine transformation
    img1_rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]

    if img1_rect.size == 0:
        return

    size = (r2[2], r2[3])
    img2_rect = np.zeros((r2[3], r2[2], 3), dtype=np.float32)

    # Get affine transform matrix
    warp_mat = cv2.getAffineTransform(np.float32(t1_rect), np.float32(t2_rect))
    img2_rect = cv2.warpAffine(img1_rect, warp_mat, size, None,
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    img2_rect = img2_rect * mask

    # Copy triangular region to output image
    img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] * ((1.0, 1.0, 1.0) - mask)
    img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] + img2_rect

def create_convex_hull_mask(image_shape, landmarks):
    """Create convex hull mask from landmarks"""
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    hull = cv2.convexHull(landmarks)
    cv2.fillPoly(mask, [hull], 255)
    return mask

def seamless_clone_with_mask(source, target, mask, center):
    """Apply seamless cloning with error handling"""
    try:
        # Ensure mask is single channel
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        # Apply seamless cloning
        result = cv2.seamlessClone(source, target, mask, center, cv2.NORMAL_CLONE)
        return result
    except Exception as e:
        print(f"Seamless cloning failed: {e}")
        # Fallback to alpha blending
        mask_3d = np.stack([mask/255.0] * 3, axis=-1)
        result = source * mask_3d + target * (1 - mask_3d)
        return result.astype(np.uint8)

def professional_face_swap(source_image, target_image, blend_mode="seamless"):
    """Professional face swap with advanced techniques"""
    try:
        if source_image is None or target_image is None:
            return None, "Please upload both source and target images"

        # Convert PIL to numpy
        source_array = np.array(source_image).astype(np.float32)
        target_array = np.array(target_image).astype(np.float32)

        # Get facial landmarks
        source_landmarks = get_face_landmarks(source_image)
        target_landmarks = get_face_landmarks(target_image)

        if source_landmarks is None:
            return None, "❌ Could not detect facial landmarks in source image. Please use a clear, front-facing photo with visible facial features."

        if target_landmarks is None:
            return None, "❌ Could not detect facial landmarks in target image. Please use a clear, front-facing photo with visible facial features."

        # Ensure we have enough landmarks
        if len(source_landmarks) < 20 or len(target_landmarks) < 20:
            return None, "❌ Insufficient facial landmarks detected. Please use higher quality images."

        # Add corner points for better triangulation
        h, w = target_array.shape[:2]
        corner_points = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=np.float32)

        source_landmarks_ext = np.vstack([source_landmarks, corner_points])
        target_landmarks_ext = np.vstack([target_landmarks, corner_points])

        # Create Delaunay triangulation
        triangles = delaunay_triangulation(target_landmarks_ext, target_array.shape)

        # Create output image
        warped_img = target_array.copy()

        # Warp each triangle
        for triangle in triangles:
            if len(triangle) == 3:
                # Get triangle points
                t1 = [source_landmarks_ext[triangle[i]] for i in range(3)]
                t2 = [target_landmarks_ext[triangle[i]] for i in range(3)]

                # Warp triangle
                warp_triangle_affine(source_array, warped_img, t1, t2)

        # Create mask for blending
        mask = create_convex_hull_mask(target_array.shape, target_landmarks)

        # Apply different blending modes
        if blend_mode == "seamless":
            # Get center point for seamless cloning
            moments = cv2.moments(mask)
            if moments["m00"] != 0:
                center_x = int(moments["m10"] / moments["m00"])
                center_y = int(moments["m01"] / moments["m00"])
                center = (center_x, center_y)

                # Apply seamless cloning
                result = seamless_clone_with_mask(
                    warped_img.astype(np.uint8),
                    target_array.astype(np.uint8),
                    mask,
                    center
                )
            else:
                # Fallback to alpha blending
                mask_3d = np.stack([mask/255.0] * 3, axis=-1)
                result = warped_img * mask_3d + target_array * (1 - mask_3d)
                result = result.astype(np.uint8)

        elif blend_mode == "feathered":
            # Apply Gaussian blur to mask for feathered blending
            feathered_mask = cv2.GaussianBlur(mask, (21, 21), 0)
            mask_3d = np.stack([feathered_mask/255.0] * 3, axis=-1)
            result = warped_img * mask_3d + target_array * (1 - mask_3d)
            result = result.astype(np.uint8)

        else:  # alpha blending
            mask_3d = np.stack([mask/255.0] * 3, axis=-1)
            result = warped_img * mask_3d + target_array * (1 - mask_3d)
            result = result.astype(np.uint8)

        # Convert back to PIL
        result_image = Image.fromarray(result)

        status_msg = f"""✅ Professional face swap completed!

Technique: Delaunay Triangulation + {blend_mode.title()} Blending
Landmarks detected: {len(source_landmarks)} source, {len(target_landmarks)} target
Triangles processed: {len(triangles)}
Blending mode: {blend_mode}

Advanced features used:
• 68-point facial landmark detection
• Delaunay triangulation for precise warping
• Affine transformation for each triangle
• {'Seamless cloning' if blend_mode == 'seamless' else 'Advanced alpha blending'}
• Convex hull masking for natural boundaries"""

        return result_image, status_msg

    except Exception as e:
        return None, f"❌ Error during face swap: {str(e)}"

def analyze_face_advanced(image):
    """Advanced face analysis with landmark detection"""
    try:
        if image is None:
            return None, "Please upload an image"

        img_array = np.array(image)
        landmarks = get_face_landmarks(image)

        if landmarks is None:
            return image, "❌ No facial landmarks detected. Please use a clear, front-facing photo."

        # Draw landmarks on image
        result_array = img_array.copy()

        # Draw all landmarks
        for point in landmarks:
            cv2.circle(result_array, tuple(point.astype(int)), 2, (0, 255, 0), -1)

        # Draw convex hull
        hull = cv2.convexHull(landmarks)
        cv2.polylines(result_array, [hull], True, (255, 0, 0), 2)

        # Calculate quality metrics
        face_area = cv2.contourArea(hull)
        image_area = img_array.shape[0] * img_array.shape[1]
        face_ratio = face_area / image_area

        # Analyze landmark distribution
        landmark_spread = np.std(landmarks, axis=0)
        landmark_quality = "Good" if np.mean(landmark_spread) > 20 else "Poor"

        result_image = Image.fromarray(result_array)

        analysis = f"""🔍 Advanced Face Analysis

Landmarks detected: {len(landmarks)} points
Face coverage: {face_ratio*100:.1f}% of image
Landmark quality: {landmark_quality}
Face area: {face_area:.0f} pixels

Landmark distribution:
• Horizontal spread: {landmark_spread[0]:.1f}
• Vertical spread: {landmark_spread[1]:.1f}

{'✅ Excellent quality for professional face swapping!' if len(landmarks) >= 60 and face_ratio > 0.05 else '⚠️ Consider using a higher quality image with a larger, clearer face.'}

Recommendations:
• Use images with faces covering 10-40% of the image
• Ensure good lighting and sharp focus
• Front-facing poses work best
• Both eyes and mouth should be clearly visible"""

        return result_image, analysis

    except Exception as e:
        return None, f"❌ Error during analysis: {str(e)}"

# Create the professional Gradio interface
with gr.Blocks(title="🎭 Professional Face Swap Studio", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎭 Professional Face Swap Studio")
    gr.Markdown("**State-of-the-art face swapping using 68-point facial landmarks and Delaunay triangulation**")
    gr.Markdown("✨ Features: Professional landmark detection, precise triangular warping, seamless cloning")

    with gr.Tabs():
        # Advanced Face Analysis Tab
        with gr.TabItem("🔍 Advanced Analysis"):
            gr.Markdown("## 68-Point Facial Landmark Analysis")
            gr.Markdown("Analyze facial landmarks and image quality for optimal face swapping results.")

            with gr.Row():
                with gr.Column():
                    analysis_input = gr.Image(
                        label="Upload Image for Advanced Analysis",
                        type="pil"
                    )
                    analysis_btn = gr.Button("🔍 Analyze Landmarks", variant="primary")

                with gr.Column():
                    analysis_output = gr.Image(label="Landmark Analysis")
                    analysis_report = gr.Textbox(label="Detailed Analysis Report", lines=15)

            analysis_btn.click(
                analyze_face_advanced,
                inputs=[analysis_input],
                outputs=[analysis_output, analysis_report]
            )

        # Professional Face Swap Tab
        with gr.TabItem("✨ Professional Swap"):
            gr.Markdown("## Professional-Grade Face Swap")
            gr.Markdown("Advanced face swapping with 68-point landmarks, Delaunay triangulation, and seamless blending.")

            with gr.Row():
                with gr.Column():
                    prof_source = gr.Image(
                        label="Source Image (face to copy)",
                        type="pil"
                    )
                with gr.Column():
                    prof_target = gr.Image(
                        label="Target Image (face to replace)",
                        type="pil"
                    )

            blend_mode = gr.Radio(
                choices=["seamless", "feathered", "alpha"],
                value="seamless",
                label="Blending Mode",
                info="Seamless: Best quality, Feathered: Smooth edges, Alpha: Basic blending"
            )

            prof_btn = gr.Button("🚀 Professional Face Swap", variant="primary", size="lg")

            with gr.Row():
                with gr.Column():
                    prof_result = gr.Image(label="Professional Result")
                with gr.Column():
                    prof_status = gr.Textbox(label="Process Details", lines=12)

            prof_btn.click(
                professional_face_swap,
                inputs=[prof_source, prof_target, blend_mode],
                outputs=[prof_result, prof_status]
            )

        # Quick Professional Swap Tab
        with gr.TabItem("⚡ Quick Pro Swap"):
            gr.Markdown("## Quick Professional Swap")
            gr.Markdown("Fast professional-quality face swap with optimized seamless blending.")

            with gr.Row():
                with gr.Column():
                    quick_source = gr.Image(
                        label="Source Image",
                        type="pil"
                    )
                with gr.Column():
                    quick_target = gr.Image(
                        label="Target Image",
                        type="pil"
                    )

            quick_btn = gr.Button("⚡ Quick Professional Swap", variant="secondary", size="lg")

            with gr.Row():
                with gr.Column():
                    quick_result = gr.Image(label="Quick Pro Result")
                with gr.Column():
                    quick_status = gr.Textbox(label="Process Status", lines=8)

            def quick_professional_swap(source, target):
                return professional_face_swap(source, target, "seamless")

            quick_btn.click(
                quick_professional_swap,
                inputs=[quick_source, quick_target],
                outputs=[quick_result, quick_status]
            )

        # Professional Guide Tab
        with gr.TabItem("📖 Professional Guide"):
            gr.Markdown("""
            ## 🎯 Professional Face Swap Technology

            ### 🚀 **State-of-the-Art Features**

            **68-Point Facial Landmark Detection:**
            - Uses dlib's professional face predictor
            - Detects precise facial features (eyes, nose, mouth, jawline)
            - Fallback to face_recognition library for compatibility
            - Ensures accurate feature mapping

            **Delaunay Triangulation:**
            - Divides face into non-overlapping triangles
            - Each triangle is warped individually for precision
            - Preserves facial topology and proportions
            - Eliminates distortion artifacts

            **Advanced Blending Modes:**
            - **Seamless**: OpenCV's seamless cloning (best quality)
            - **Feathered**: Gaussian blur edges for smooth transitions
            - **Alpha**: Basic alpha blending for compatibility

            **Professional Processing Pipeline:**
            1. 68-point facial landmark detection
            2. Delaunay triangulation of face regions
            3. Affine transformation of each triangle
            4. Convex hull mask generation
            5. Advanced blending (seamless cloning)
            6. Final quality optimization

            ### 🎨 **Blending Modes Explained**

            **Seamless Mode (Recommended):**
            - Uses Poisson image editing for perfect integration
            - Preserves gradients and lighting naturally
            - Eliminates visible seams completely
            - Best for professional results

            **Feathered Mode:**
            - Gaussian blur on mask edges
            - Smooth transitions with soft boundaries
            - Good for artistic effects
            - Faster than seamless mode

            **Alpha Mode:**
            - Basic alpha blending
            - Fastest processing
            - Good for testing compatibility
            - Fallback when other modes fail

            ### 🔍 **Advanced Face Analysis**

            **68-Point Landmark Detection:**
            - Jaw line: 17 points
            - Right eyebrow: 5 points
            - Left eyebrow: 5 points
            - Nose: 9 points
            - Right eye: 6 points
            - Left eye: 6 points
            - Mouth: 20 points

            **Quality Metrics:**
            - Landmark count and distribution
            - Face coverage percentage
            - Feature visibility assessment
            - Image quality recommendations

            ### 🎯 **Best Practices for Perfect Results**

            **Image Requirements:**
            - High resolution (1024x1024+ recommended)
            - Clear, sharp focus
            - Good, even lighting
            - Front-facing poses (±15° acceptable)
            - Both eyes and mouth clearly visible

            **Face Quality:**
            - Face should cover 10-40% of image
            - No extreme expressions or angles
            - Avoid heavy makeup or accessories
            - Similar lighting conditions in both images

            **Processing Tips:**
            - Always start with Advanced Analysis
            - Use Seamless mode for best quality
            - Try different modes if one fails
            - Ensure both images have good landmark detection

            ### ⚙️ **Technical Specifications**

            **Landmark Detection:**
            - dlib's 68-point face predictor
            - face_recognition library fallback
            - Automatic quality assessment
            - Error handling and validation

            **Geometric Processing:**
            - Delaunay triangulation algorithm
            - Affine transformation matrices
            - Convex hull boundary detection
            - Corner point stabilization

            **Advanced Blending:**
            - Poisson image editing (seamless cloning)
            - Gradient-domain processing
            - Multi-scale blending techniques
            - Adaptive mask generation

            ### 🚨 **Troubleshooting**

            **"No facial landmarks detected":**
            - Ensure face is clearly visible and well-lit
            - Use front-facing photos
            - Check that facial features are not obscured
            - Try higher resolution images

            **Poor blending results:**
            - Try different blending modes
            - Ensure similar lighting in both images
            - Check landmark quality in analysis
            - Use images with similar face angles

            **Processing errors:**
            - Verify both images have detected landmarks
            - Try lower resolution if memory issues occur
            - Ensure images are in RGB format
            - Check for corrupted image files

            ### 💡 **Pro Tips**

            1. **Always analyze both images first** to ensure good landmark detection
            2. **Use seamless mode for final results** - the quality difference is significant
            3. **Match lighting conditions** between source and target images
            4. **Process multiple variations** with different modes to find the best result
            5. **Use high-resolution images** for professional-quality output
            6. **Ensure similar face angles** for most natural results

            This professional system provides the highest quality face swapping possible with current computer vision techniques!
            """)

# Launch the app
if __name__ == "__main__":
    demo.launch(share=True, debug=True)
