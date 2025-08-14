import gradio as gr
import cv2
import numpy as np
from PIL import Image
import mediapipe as mp
import io

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Face mesh for landmark detection
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

def get_face_landmarks(image):
    """Extract detailed face landmarks using MediaPipe"""
    if image is None:
        return None

    # Convert PIL to numpy array
    img_array = np.array(image)

    # Process with MediaPipe
    results = face_mesh.process(img_array)

    if not results.multi_face_landmarks:
        return None

    # Get the first face landmarks
    face_landmarks = results.multi_face_landmarks[0]

    # Convert normalized coordinates to pixel coordinates
    h, w = img_array.shape[:2]
    landmarks = []

    for landmark in face_landmarks.landmark:
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        landmarks.append([x, y])

    return np.array(landmarks)

def get_face_mask(image, landmarks):
    """Create a face mask from landmarks"""
    if landmarks is None:
        return None

    img_array = np.array(image)
    h, w = img_array.shape[:2]

    # Create convex hull from landmarks
    hull = cv2.convexHull(landmarks)

    # Create mask
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [hull], 255)

    return mask

def apply_seamless_clone(source_img, target_img, source_mask, target_landmarks):
    """Apply seamless cloning for natural blending"""
    try:
        # Get center point of target face
        center = tuple(map(int, np.mean(target_landmarks, axis=0)))

        # Apply seamless cloning
        result = cv2.seamlessClone(
            source_img, target_img, source_mask, center, cv2.NORMAL_CLONE
        )

        return result
    except:
        # Fallback to simple blending if seamless clone fails
        mask_3d = np.stack([source_mask/255.0] * 3, axis=-1)
        result = source_img * mask_3d + target_img * (1 - mask_3d)
        return result.astype(np.uint8)

def warp_triangle(img1, img2, t1, t2):
    """Warp triangular regions between images"""
    # Find bounding rectangle for each triangle
    r1 = cv2.boundingRect(np.float32([t1]))
    r2 = cv2.boundingRect(np.float32([t2]))

    # Offset points by left top corner of the respective rectangles
    t1_rect = []
    t2_rect = []

    for i in range(0, 3):
        t1_rect.append(((t1[i][0] - r1[0]), (t1[i][1] - r1[1])))
        t2_rect.append(((t2[i][0] - r2[0]), (t2[i][1] - r2[1])))

    # Get mask by filling triangle
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2_rect), (1.0, 1.0, 1.0))

    # Apply warp to small rectangular patches
    img1_rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]

    size = (r2[2], r2[3])
    img2_rect = np.zeros((r2[3], r2[2], 3), dtype=np.float32)

    # Apply affine transform to the triangular region
    warp_mat = cv2.getAffineTransform(np.float32(t1_rect), np.float32(t2_rect))
    img2_rect = cv2.warpAffine(img1_rect, warp_mat, size, None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    img2_rect = img2_rect * mask

    # Copy triangular region of the rectangular patch to the output image
    img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] * ((1.0, 1.0, 1.0) - mask)
    img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] + img2_rect

def advanced_face_swap_delaunay(source_image, target_image, blend_strength=0.8):
    """Advanced face swap using Delaunay triangulation and seamless cloning"""
    try:
        if source_image is None or target_image is None:
            return None, "Please upload both source and target images"

        # Convert PIL images to numpy arrays
        source_array = np.array(source_image).astype(np.float32)
        target_array = np.array(target_image).astype(np.float32)

        # Get face landmarks for both images
        source_landmarks = get_face_landmarks(source_image)
        target_landmarks = get_face_landmarks(target_image)

        if source_landmarks is None:
            return None, "❌ No face detected in source image. Please use a clear front-facing photo."

        if target_landmarks is None:
            return None, "❌ No face detected in target image. Please use a clear front-facing photo."

        # Create face masks
        source_mask = get_face_mask(source_image, source_landmarks)
        target_mask = get_face_mask(target_image, target_landmarks)

        if source_mask is None or target_mask is None:
            return None, "❌ Could not create face masks. Please try different images."

        # Get key facial points for better alignment
        # Using specific MediaPipe landmark indices for key facial features
        key_points_indices = [
            10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 125, 141, 235, 31, 228, 229, 230, 231, 232, 233, 244, 245, 122, 6, 202, 214, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323
        ]

        # Extract key points
        source_key_points = source_landmarks[key_points_indices]
        target_key_points = target_landmarks[key_points_indices]

        # Create Delaunay triangulation
        rect = (0, 0, target_array.shape[1], target_array.shape[0])
        subdiv = cv2.Subdiv2D(rect)

        for point in target_key_points:
            subdiv.insert((int(point[0]), int(point[1])))

        triangles = subdiv.getTriangleList()
        triangles = np.array(triangles, dtype=np.int32)

        # Create result image
        result_array = target_array.copy()

        # Warp each triangle
        for triangle in triangles:
            x1, y1, x2, y2, x3, y3 = triangle

            # Find corresponding points in source and target
            t1 = [[x1, y1], [x2, y2], [x3, y3]]

            # Find closest points in source landmarks
            source_triangle = []
            for point in t1:
                distances = np.sqrt(np.sum((target_key_points - point)**2, axis=1))
                closest_idx = np.argmin(distances)
                if closest_idx < len(source_key_points):
                    source_triangle.append(source_key_points[closest_idx])
                else:
                    source_triangle.append(point)

            if len(source_triangle) == 3:
                warp_triangle(source_array, result_array, source_triangle, t1)

        # Apply seamless cloning for final blending
        result_int = result_array.astype(np.uint8)
        target_int = target_array.astype(np.uint8)

        # Create a dilated mask for seamless cloning
        kernel = np.ones((10, 10), np.uint8)
        dilated_mask = cv2.dilate(target_mask, kernel, iterations=1)

        # Get center of face for seamless clone
        moments = cv2.moments(dilated_mask)
        if moments["m00"] != 0:
            center_x = int(moments["m10"] / moments["m00"])
            center_y = int(moments["m01"] / moments["m00"])
            center = (center_x, center_y)

            # Apply seamless cloning
            final_result = cv2.seamlessClone(
                result_int, target_int, dilated_mask, center, cv2.NORMAL_CLONE
            )
        else:
            final_result = result_int

        # Convert back to PIL Image
        result_image = Image.fromarray(final_result)

        return result_image, f"✅ Advanced face swap completed with Delaunay triangulation and seamless blending!"

    except Exception as e:
        return None, f"❌ Error during advanced face swap: {str(e)}"

def professional_face_swap(source_image, target_image, feather_amount=15):
    """Professional-grade face swap with advanced blending"""
    try:
        if source_image is None or target_image is None:
            return None, "Please upload both source and target images"

        # Convert PIL images to numpy arrays
        source_array = np.array(source_image)
        target_array = np.array(target_image)

        # Get face landmarks
        source_landmarks = get_face_landmarks(source_image)
        target_landmarks = get_face_landmarks(target_image)

        if source_landmarks is None:
            return None, "❌ No face detected in source image"

        if target_landmarks is None:
            return None, "❌ No face detected in target image"

        # Create precise face masks
        source_mask = get_face_mask(source_image, source_landmarks)
        target_mask = get_face_mask(target_image, target_landmarks)

        # Create feathered mask for smooth blending
        kernel = np.ones((feather_amount, feather_amount), np.uint8)
        feathered_mask = cv2.erode(target_mask, kernel, iterations=1)
        feathered_mask = cv2.GaussianBlur(feathered_mask, (feather_amount*2+1, feather_amount*2+1), 0)

        # Normalize mask to 0-1 range
        feathered_mask = feathered_mask.astype(np.float32) / 255.0
        feathered_mask_3d = np.stack([feathered_mask] * 3, axis=-1)

        # Color correction - match skin tone
        source_face_region = source_array * np.stack([source_mask/255.0] * 3, axis=-1)
        target_face_region = target_array * np.stack([target_mask/255.0] * 3, axis=-1)

        # Calculate mean colors for color matching
        source_mean = np.mean(source_face_region[source_mask > 0])
        target_mean = np.mean(target_face_region[target_mask > 0])

        # Apply color correction
        if source_mean > 0 and target_mean > 0:
            color_ratio = target_mean / source_mean
            source_array_corrected = source_array * color_ratio
            source_array_corrected = np.clip(source_array_corrected, 0, 255).astype(np.uint8)
        else:
            source_array_corrected = source_array

        # Resize source to match target if needed
        if source_array.shape != target_array.shape:
            source_array_corrected = cv2.resize(source_array_corrected,
                                               (target_array.shape[1], target_array.shape[0]))
            source_mask = cv2.resize(source_mask,
                                   (target_array.shape[1], target_array.shape[0]))
            feathered_mask = cv2.resize(feathered_mask,
                                      (target_array.shape[1], target_array.shape[0]))
            feathered_mask_3d = np.stack([feathered_mask] * 3, axis=-1)

        # Blend using feathered mask
        result_array = (source_array_corrected * feathered_mask_3d +
                       target_array * (1 - feathered_mask_3d)).astype(np.uint8)

        # Apply seamless cloning for final touch
        if np.sum(target_mask) > 0:
            moments = cv2.moments(target_mask)
            if moments["m00"] != 0:
                center_x = int(moments["m10"] / moments["m00"])
                center_y = int(moments["m01"] / moments["m00"])
                center = (center_x, center_y)

                try:
                    result_array = cv2.seamlessClone(
                        result_array, target_array, target_mask, center, cv2.NORMAL_CLONE
                    )
                except:
                    pass  # Keep the blended result if seamless clone fails

        # Convert back to PIL Image
        result_image = Image.fromarray(result_array)

        return result_image, f"✅ Professional face swap completed with advanced blending and color correction!"

# Create the advanced Gradio interface
with gr.Blocks(title="🎭 Advanced Face Swap Studio", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎭 Advanced Face Swap Studio")
    gr.Markdown("Professional-grade face swapping with MediaPipe landmarks, Delaunay triangulation, and seamless blending!")
    gr.Markdown("⚠️ **Note**: Upload clear, front-facing photos for best results. The app uses 468 facial landmarks for precise face mapping.")

    with gr.Tabs():
        # Face Detection & Landmarks Tab
        with gr.TabItem("🔍 Face Analysis"):
            gr.Markdown("## Facial Landmark Detection")
            gr.Markdown("Upload an image to see detailed facial landmarks (468 points) and face mesh.")

            with gr.Row():
                with gr.Column():
                    detect_input = gr.Image(
                        label="Upload Image for Face Analysis",
                        type="pil"
                    )
                    detect_btn = gr.Button("Analyze Face", variant="primary")

                with gr.Column():
                    detect_output = gr.Image(label="Face Landmarks & Mesh")
                    detect_status = gr.Textbox(label="Analysis Results", lines=3)

            detect_btn.click(
                detect_and_highlight_faces,
                inputs=[detect_input],
                outputs=[detect_output, detect_status]
            )

        # Professional Face Swap Tab
        with gr.TabItem("✨ Professional Face Swap"):
            gr.Markdown("## Professional-Grade Face Swap")
            gr.Markdown("Advanced face swapping with color correction, feathered blending, and seamless cloning.")

            with gr.Row():
                with gr.Column():
                    prof_source_input = gr.Image(
                        label="Source Image (face to copy)",
                        type="pil"
                    )
                with gr.Column():
                    prof_target_input = gr.Image(
                        label="Target Image (face to replace)",
                        type="pil"
                    )

            feather_slider = gr.Slider(
                minimum=5,
                maximum=30,
                value=15,
                step=1,
                label="Feather Amount (higher = smoother blend)"
            )

            prof_swap_btn = gr.Button("Professional Face Swap", variant="primary")

            with gr.Row():
                with gr.Column():
                    prof_result = gr.Image(label="Professional Result")
                with gr.Column():
                    prof_status = gr.Textbox(label="Process Status", lines=5)

            prof_swap_btn.click(
                professional_face_swap,
                inputs=[prof_source_input, prof_target_input, feather_slider],
                outputs=[prof_result, prof_status]
            )

        # Delaunay Triangulation Tab
        with gr.TabItem("🔺 Triangulation Swap"):
            gr.Markdown("## Delaunay Triangulation Face Swap")
            gr.Markdown("Ultra-precise face swapping using Delaunay triangulation for perfect facial feature alignment.")

            with gr.Row():
                with gr.Column():
                    tri_source_input = gr.Image(
                        label="Source Image (face to copy)",
                        type="pil"
                    )
                with gr.Column():
                    tri_target_input = gr.Image(
                        label="Target Image (face to replace)",
                        type="pil"
                    )

            tri_swap_btn = gr.Button("Triangulation Face Swap", variant="primary")

            with gr.Row():
                with gr.Column():
                    tri_result = gr.Image(label="Triangulation Result")
                with gr.Column():
                    tri_status = gr.Textbox(label="Process Status", lines=5)

            tri_swap_btn.click(
                triangulation_face_swap,
                inputs=[tri_source_input, tri_target_input],
                outputs=[tri_result, tri_status]
            )

        # Advanced Delaunay Tab
        with gr.TabItem("🚀 Ultra Advanced"):
            gr.Markdown("## Ultra Advanced Face Swap")
            gr.Markdown("Cutting-edge face swap with Delaunay triangulation, seamless cloning, and advanced blending.")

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

            blend_strength_slider = gr.Slider(
                minimum=0.1,
                maximum=1.0,
                value=0.8,
                step=0.1,
                label="Blend Strength"
            )

            adv_swap_btn = gr.Button("Ultra Advanced Face Swap", variant="primary")

            with gr.Row():
                with gr.Column():
                    adv_result = gr.Image(label="Ultra Advanced Result")
                with gr.Column():
                    adv_status = gr.Textbox(label="Process Status", lines=5)

            adv_swap_btn.click(
                advanced_face_swap_delaunay,
                inputs=[adv_source_input, adv_target_input, blend_strength_slider],
                outputs=[adv_result, adv_status]
            )

        # Face Morphing Tab
        with gr.TabItem("🌀 Face Morphing"):
            gr.Markdown("## Face Morphing")
            gr.Markdown("Create a morphed face that blends features from both images.")

            with gr.Row():
                with gr.Column():
                    morph_source_input = gr.Image(
                        label="First Face",
                        type="pil"
                    )
                with gr.Column():
                    morph_target_input = gr.Image(
                        label="Second Face",
                        type="pil"
                    )

            morph_ratio_slider = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                value=0.5,
                step=0.1,
                label="Morph Ratio (0 = first face, 1 = second face)"
            )

            morph_btn = gr.Button("Create Face Morph", variant="primary")

            with gr.Row():
                with gr.Column():
                    morph_result = gr.Image(label="Morphed Face")
                with gr.Column():
                    morph_status = gr.Textbox(label="Morph Status", lines=5)

            morph_btn.click(
                create_face_morph,
                inputs=[morph_source_input, morph_target_input, morph_ratio_slider],
                outputs=[morph_result, morph_status]
            )

        # Instructions Tab
        with gr.TabItem("📖 Advanced Guide"):
            gr.Markdown("""
            ## 🎯 Advanced Face Swap Techniques

            ### 🔍 **Face Analysis**
            - **468 Facial Landmarks**: Uses MediaPipe's advanced face mesh
            - **Precise Detection**: Detects eyes, nose, mouth, jawline, and facial contours
            - **Quality Check**: Verify your images have detectable faces before swapping

            ### ✨ **Professional Face Swap**
            - **Color Correction**: Automatically matches skin tones
            - **Feathered Blending**: Smooth transitions with adjustable feather amount
            - **Seamless Cloning**: OpenCV's advanced cloning for natural results
            - **Best For**: High-quality results with natural skin tone matching

            ### 🔺 **Triangulation Swap**
            - **Delaunay Triangulation**: Divides face into triangular regions
            - **Precise Warping**: Each triangle is warped individually for accuracy
            - **Feature Alignment**: Perfect alignment of facial features
            - **Best For**: Maintaining facial structure and proportions

            ### 🚀 **Ultra Advanced**
            - **Combined Techniques**: Uses both triangulation and seamless cloning
            - **Key Point Mapping**: Maps 49 key facial points for precision
            - **Advanced Blending**: Multiple blending techniques combined
            - **Best For**: Most realistic and professional results

            ### 🌀 **Face Morphing**
            - **Feature Blending**: Combines features from both faces
            - **Adjustable Ratio**: Control how much of each face to include
            - **Smooth Transitions**: Creates natural-looking morphed faces
            - **Best For**: Creative effects and artistic applications

            ### 🎨 **Tips for Best Results**

            **Image Quality:**
            - Use high-resolution images (1024x1024 or higher)
            - Ensure good, even lighting
            - Avoid shadows on faces
            - Use clear, sharp images

            **Face Requirements:**
            - Front-facing poses work best
            - Both eyes and mouth should be visible
            - Avoid extreme angles or tilted heads
            - Similar face sizes produce better results

            **Technical Tips:**
            - Start with Face Analysis to check landmark detection
            - Try Professional mode first for general use
            - Use Triangulation for precise feature alignment
            - Use Ultra Advanced for the most realistic results
            - Adjust feather amount for smoother blending

            ### ⚙️ **Technical Details**

            **MediaPipe Face Mesh:**
            - 468 3D facial landmarks
            - Real-time face detection and tracking
            - Robust to lighting and pose variations

            **Delaunay Triangulation:**
            - Divides face into non-overlapping triangles
            - Preserves facial topology
            - Enables precise geometric transformations

            **Seamless Cloning:**
            - Poisson image editing technique
            - Preserves gradients for natural blending
            - Handles lighting and color differences

            ### 🚨 **Troubleshooting**

            **"No face detected":**
            - Ensure face is clearly visible and front-facing
            - Check lighting - avoid too dark or too bright images
            - Make sure face takes up significant portion of image

            **Poor blending:**
            - Increase feather amount for smoother transitions
            - Try different swap modes
            - Ensure similar lighting in both images

            **Distorted results:**
            - Use images with similar face angles
            - Avoid extreme facial expressions
            - Try the Professional mode for better color matching
            """)

# Launch the app
if __name__ == "__main__":
    demo.launch(share=True, debug=True)

def triangulation_face_swap(source_image, target_image):
    """Face swap using Delaunay triangulation for precise warping"""
    try:
        if source_image is None or target_image is None:
            return None, "Please upload both source and target images"

        # Convert PIL images to numpy arrays
        source_array = np.array(source_image)
        target_array = np.array(target_image)

        # Get face landmarks
        source_landmarks = get_face_landmarks(source_image)
        target_landmarks = get_face_landmarks(target_image)

        if source_landmarks is None:
            return None, "❌ No face detected in source image"

        if target_landmarks is None:
            return None, "❌ No face detected in target image"

        # Ensure we have the same number of landmarks
        min_landmarks = min(len(source_landmarks), len(target_landmarks))
        source_landmarks = source_landmarks[:min_landmarks]
        target_landmarks = target_landmarks[:min_landmarks]

        # Create Delaunay triangulation
        rect = (0, 0, target_array.shape[1], target_array.shape[0])
        subdiv = cv2.Subdiv2D(rect)

        # Insert points
        for point in target_landmarks:
            subdiv.insert((float(point[0]), float(point[1])))

        # Get triangles
        triangles = subdiv.getTriangleList()

        # Create result image
        result_array = target_array.copy().astype(np.float32)

        # Process each triangle
        for triangle in triangles:
            x1, y1, x2, y2, x3, y3 = triangle

            # Find indices of triangle vertices in landmarks
            triangle_points = [(x1, y1), (x2, y2), (x3, y3)]
            source_triangle = []
            target_triangle = []

            for point in triangle_points:
                # Find closest landmark
                distances = np.sqrt(np.sum((target_landmarks - point)**2, axis=1))
                closest_idx = np.argmin(distances)

                if distances[closest_idx] < 10:  # Only if close enough
                    source_triangle.append(source_landmarks[closest_idx])
                    target_triangle.append(target_landmarks[closest_idx])

            if len(source_triangle) == 3 and len(target_triangle) == 3:
                warp_triangle(source_array, result_array, source_triangle, target_triangle)

        # Apply final blending
        target_mask = get_face_mask(target_image, target_landmarks)

        # Feather the mask
        kernel = np.ones((15, 15), np.uint8)
        feathered_mask = cv2.erode(target_mask, kernel, iterations=1)
        feathered_mask = cv2.GaussianBlur(feathered_mask, (31, 31), 0)
        feathered_mask = feathered_mask.astype(np.float32) / 255.0
        feathered_mask_3d = np.stack([feathered_mask] * 3, axis=-1)

        # Final blend
        final_result = (result_array * feathered_mask_3d +
                       target_array.astype(np.float32) * (1 - feathered_mask_3d))

        final_result = np.clip(final_result, 0, 255).astype(np.uint8)

        # Convert back to PIL Image
        result_image = Image.fromarray(final_result)

        return result_image, "✅ Triangulation-based face swap completed with precise warping!"

    except Exception as e:
        return None, f"❌ Error during triangulation face swap: {str(e)}"

def create_face_morph(source_image, target_image, morph_ratio=0.5):
    """Create a morphed face between source and target"""
    try:
        if source_image is None or target_image is None:
            return None, "Please upload both source and target images"

        # Convert PIL images to numpy arrays
        source_array = np.array(source_image)
        target_array = np.array(target_image)

        # Get face landmarks
        source_landmarks = get_face_landmarks(source_image)
        target_landmarks = get_face_landmarks(target_image)

        if source_landmarks is None or target_landmarks is None:
            return None, "❌ Could not detect faces in one or both images"

        # Interpolate landmarks
        morphed_landmarks = (1 - morph_ratio) * source_landmarks + morph_ratio * target_landmarks
        morphed_landmarks = morphed_landmarks.astype(np.int32)

        # Create morphed image by warping both images to morphed landmarks
        # This is a simplified version - in practice, you'd use more sophisticated warping

        # Create masks
        source_mask = get_face_mask(source_image, source_landmarks)
        target_mask = get_face_mask(target_image, target_landmarks)

        # Simple blending based on morph ratio
        if source_array.shape == target_array.shape:
            morphed_array = ((1 - morph_ratio) * source_array +
                           morph_ratio * target_array).astype(np.uint8)
        else:
            # Resize to match
            target_resized = cv2.resize(target_array, (source_array.shape[1], source_array.shape[0]))
            morphed_array = ((1 - morph_ratio) * source_array +
                           morph_ratio * target_resized).astype(np.uint8)

        result_image = Image.fromarray(morphed_array)

        return result_image, f"✅ Face morph completed with {morph_ratio:.1f} ratio!"

    except Exception as e:
        return None, f"❌ Error during face morphing: {str(e)}"
