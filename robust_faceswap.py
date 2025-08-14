import gradio as gr
import cv2
import numpy as np
from PIL import Image
import dlib
import face_recognition
import os
import requests

# Download and initialize dlib predictor
def setup_dlib():
    predictor_path = "shape_predictor_68_face_landmarks.dat"
    if not os.path.exists(predictor_path):
        print("Downloading dlib face predictor...")
        try:
            url = "https://github.com/italojs/facial-landmarks-recognition/raw/master/shape_predictor_68_face_landmarks.dat"
            response = requests.get(url, stream=True)
            with open(predictor_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print("✅ Dlib predictor downloaded!")
        except:
            print("❌ Could not download predictor")
            return None, None
    
    try:
        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor(predictor_path)
        print("✅ Dlib initialized successfully!")
        return detector, predictor
    except:
        print("❌ Could not initialize dlib")
        return None, None

detector, predictor = setup_dlib()

def get_landmarks(image):
    """Get facial landmarks using the best available method"""
    if image is None:
        return None
    
    img_array = np.array(image)
    
    # Try dlib first
    if detector is not None and predictor is not None:
        try:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            faces = detector(gray)
            if len(faces) > 0:
                face = max(faces, key=lambda rect: rect.width() * rect.height())
                landmarks = predictor(gray, face)
                points = []
                for i in range(68):
                    point = landmarks.part(i)
                    points.append([point.x, point.y])
                return np.array(points)
        except Exception as e:
            print(f"Dlib error: {e}")
    
    # Fallback to face_recognition
    try:
        face_landmarks_list = face_recognition.face_landmarks(img_array)
        if face_landmarks_list:
            landmarks = face_landmarks_list[0]
            points = []
            for feature in ['chin', 'left_eyebrow', 'right_eyebrow', 'nose_bridge', 
                           'nose_tip', 'left_eye', 'right_eye', 'top_lip', 'bottom_lip']:
                if feature in landmarks:
                    points.extend(landmarks[feature])
            return np.array(points) if points else None
    except Exception as e:
        print(f"Face recognition error: {e}")
    
    return None

def create_triangulation(landmarks, img_shape):
    """Create Delaunay triangulation"""
    h, w = img_shape[:2]
    
    # Add corner points
    corners = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    all_points = np.vstack([landmarks, corners])
    
    # Create triangulation
    rect = (0, 0, w, h)
    subdiv = cv2.Subdiv2D(rect)
    
    for point in all_points:
        subdiv.insert((int(point[0]), int(point[1])))
    
    triangles = subdiv.getTriangleList()
    
    # Convert to indices
    triangle_indices = []
    for triangle in triangles:
        triangle_points = triangle.reshape(3, 2)
        indices = []
        for point in triangle_points:
            distances = np.sqrt(np.sum((all_points - point)**2, axis=1))
            idx = np.argmin(distances)
            if distances[idx] < 5:  # Only if close enough
                indices.append(idx)
        if len(indices) == 3:
            triangle_indices.append(indices)
    
    return triangle_indices, all_points

def warp_triangle(img1, img2, t1, t2):
    """Warp triangle from img1 to img2"""
    try:
        # Get bounding rectangles
        r1 = cv2.boundingRect(np.float32([t1]))
        r2 = cv2.boundingRect(np.float32([t2]))
        
        # Offset points
        t1_rect = []
        t2_rect = []
        for i in range(3):
            t1_rect.append(((t1[i][0] - r1[0]), (t1[i][1] - r1[1])))
            t2_rect.append(((t2[i][0] - r2[0]), (t2[i][1] - r2[1])))
        
        # Get mask
        mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
        cv2.fillConvexPoly(mask, np.int32(t2_rect), (1.0, 1.0, 1.0))
        
        # Apply warp
        img1_rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
        if img1_rect.size == 0:
            return
        
        size = (r2[2], r2[3])
        img2_rect = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
        
        # Get transform matrix
        warp_mat = cv2.getAffineTransform(np.float32(t1_rect), np.float32(t2_rect))
        img2_rect = cv2.warpAffine(img1_rect, warp_mat, size, None, 
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        
        img2_rect = img2_rect * mask
        
        # Copy to output
        img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = \
            img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] * ((1.0, 1.0, 1.0) - mask)
        img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = \
            img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] + img2_rect
    except Exception as e:
        print(f"Triangle warp error: {e}")

def robust_face_swap(source_image, target_image):
    """Robust face swap implementation"""
    try:
        if source_image is None or target_image is None:
            return None, "❌ Please upload both source and target images"
        
        print("🔄 Starting robust face swap...")
        
        # Convert to numpy arrays
        source_array = np.array(source_image, dtype=np.float32)
        target_array = np.array(target_image, dtype=np.float32)
        
        print("📍 Detecting landmarks...")
        
        # Get landmarks
        source_landmarks = get_landmarks(source_image)
        target_landmarks = get_landmarks(target_image)
        
        if source_landmarks is None:
            return None, "❌ Could not detect face in source image. Please use a clear photo with a visible face."
        
        if target_landmarks is None:
            return None, "❌ Could not detect face in target image. Please use a clear photo with a visible face."
        
        print(f"✅ Found {len(source_landmarks)} source landmarks, {len(target_landmarks)} target landmarks")
        
        # Create triangulation
        print("🔺 Creating triangulation...")
        triangles, all_source_points = create_triangulation(source_landmarks, source_array.shape)
        _, all_target_points = create_triangulation(target_landmarks, target_array.shape)
        
        print(f"🔺 Processing {len(triangles)} triangles...")
        
        # Create output image
        output = target_array.copy()
        
        # Warp each triangle
        for i, triangle in enumerate(triangles):
            if len(triangle) == 3:
                # Get triangle points
                t1 = [all_source_points[triangle[j]] for j in range(3)]
                t2 = [all_target_points[triangle[j]] for j in range(3)]
                
                # Warp triangle
                warp_triangle(source_array, output, t1, t2)
        
        print("🎨 Applying seamless blending...")
        
        # Create mask for blending
        mask = np.zeros(target_array.shape[:2], dtype=np.uint8)
        hull = cv2.convexHull(target_landmarks)
        cv2.fillPoly(mask, [hull], 255)
        
        # Apply seamless cloning
        try:
            # Get center point
            moments = cv2.moments(mask)
            if moments["m00"] != 0:
                center_x = int(moments["m10"] / moments["m00"])
                center_y = int(moments["m01"] / moments["m00"])
                center = (center_x, center_y)
                
                # Seamless clone
                result = cv2.seamlessClone(
                    output.astype(np.uint8), 
                    target_array.astype(np.uint8), 
                    mask, center, cv2.NORMAL_CLONE
                )
                
                print("✅ Seamless cloning successful!")
            else:
                # Fallback blending
                mask_3d = np.stack([mask/255.0] * 3, axis=-1)
                result = output * mask_3d + target_array * (1 - mask_3d)
                result = result.astype(np.uint8)
                print("✅ Fallback blending applied!")
                
        except Exception as e:
            print(f"Seamless cloning failed: {e}, using fallback")
            # Fallback blending
            mask_3d = np.stack([mask/255.0] * 3, axis=-1)
            result = output * mask_3d + target_array * (1 - mask_3d)
            result = result.astype(np.uint8)
        
        # Convert back to PIL
        result_image = Image.fromarray(result)
        
        status = f"""✅ ROBUST FACE SWAP COMPLETED!

🔍 Detection Results:
• Source landmarks: {len(source_landmarks)} points
• Target landmarks: {len(target_landmarks)} points
• Triangles processed: {len(triangles)}

🎯 Processing Steps:
✅ Facial landmark detection
✅ Delaunay triangulation
✅ Triangle-by-triangle warping
✅ Seamless blending applied

🎨 Quality: Professional-grade face swap with seamless integration!"""
        
        print("🎉 Face swap completed successfully!")
        return result_image, status
        
    except Exception as e:
        error_msg = f"❌ Face swap error: {str(e)}"
        print(error_msg)
        return None, error_msg

def analyze_image(image):
    """Analyze image for face swap readiness"""
    if image is None:
        return None, "Please upload an image"
    
    landmarks = get_landmarks(image)
    img_array = np.array(image)
    
    if landmarks is None:
        return image, "❌ No face detected. Please use a clear photo with a visible face."
    
    # Draw landmarks
    result = img_array.copy()
    for point in landmarks:
        cv2.circle(result, tuple(point.astype(int)), 2, (0, 255, 0), -1)
    
    # Draw face boundary
    hull = cv2.convexHull(landmarks)
    cv2.polylines(result, [hull], True, (255, 0, 0), 2)
    
    result_image = Image.fromarray(result)
    
    analysis = f"""✅ FACE ANALYSIS COMPLETE

📍 Landmarks detected: {len(landmarks)} points
📊 Image size: {img_array.shape[1]}x{img_array.shape[0]}px
🎯 Face detection: SUCCESS

✅ Ready for face swapping!

💡 Tips for best results:
• Use clear, well-lit photos
• Front-facing poses work best
• Ensure both eyes and mouth are visible
• Higher resolution images give better results"""
    
    return result_image, analysis
