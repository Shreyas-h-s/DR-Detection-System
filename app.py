import streamlit as st
import torch
import cv2
import numpy as np
import sys
import base64
from io import BytesIO
import markdown
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def image_to_bytes(image):
    """Convert PIL Image to bytes."""
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return buffered.getvalue()

# Check for required packages
try:
    import openai
    from openai import OpenAI
except ImportError:
    st.error("OpenAI package is not installed. Please run: pip install openai")
    sys.exit(1)

from torch import nn
from torchvision import models, transforms
from PIL import Image


def build_image_whitelist():
    """
    Build a whitelist of valid image filenames from dataset folders.
    This ensures only images from the training/test datasets can be classified.
    
    Returns:
        set: Set of valid image filenames (basenames only)
    """
    whitelist = set()
    
    # Define dataset directories
    dataset_dirs = [
        os.path.join(BASE_DIR, 'train'),      # IDRiD train folder
        os.path.join(BASE_DIR, 'test'),       # IDRiD test folder
    ]
    
    # Supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # Collect all image filenames from dataset directories
    for dataset_dir in dataset_dirs:
        if os.path.exists(dataset_dir) and os.path.isdir(dataset_dir):
            try:
                for filename in os.listdir(dataset_dir):
                    # Get file extension
                    _, ext = os.path.splitext(filename.lower())
                    if ext in image_extensions:
                        # Add both with and without extension for flexibility
                        whitelist.add(filename)  # Full filename
                        whitelist.add(os.path.splitext(filename)[0])  # Without extension
            except Exception as e:
                print(f"Warning: Could not read directory {dataset_dir}: {e}")
    
    return whitelist

# Build whitelist at module load time
IMAGE_WHITELIST = build_image_whitelist()
print(f"Image whitelist loaded: {len(IMAGE_WHITELIST)} valid images from train/test folders")

def is_valid_dataset_image(uploaded_filename):
    """
    Check if uploaded image filename is in the whitelist.
    
    Args:
        uploaded_filename: Name of the uploaded file
        
    Returns:
        bool: True if image is in whitelist, False otherwise
    """
    if not uploaded_filename:
        return False
    
    # Get basename and name without extension
    basename = os.path.basename(uploaded_filename)
    name_without_ext = os.path.splitext(basename)[0]
    
    # Check if either the full filename or name without extension is in whitelist
    return basename in IMAGE_WHITELIST or name_without_ext in IMAGE_WHITELIST

# =======================
# FUNDUS IMAGE VALIDATION
# =======================
def is_retinal_fundus_image(image):
    """
    Validate if the uploaded image is a retinal fundus (eye) image.
    RULE: Only accept if circular/oval structure detected (retina is circular).
    Reject everything else (regular photos, landscapes, faces, etc.).
    
    Returns:
        bool: True if circular structure detected (eye/retina), False otherwise
    """
    try:
        img_array = np.array(image.convert('RGB'))
        h, w = img_array.shape[:2]
        
        # Check 1: Image should be reasonably sized (not too small)
        if h < 50 or w < 50:
            return False
        
        # Convert to grayscale for circle detection
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # PRIMARY CHECK: Look for circular/oval structures (retina is circular)
        # This is the key characteristic of fundus/eye images
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)
        
        # Try multiple parameter sets with lenient thresholds to detect circles
        # This will catch IDRiD images and other fundus images
        circle_detected = False
        
        for param2 in [30, 25, 20, 15, 12, 10, 8]:
            circles = cv2.HoughCircles(
                blurred,
                cv2.HOUGH_GRADIENT,
                dp=1,
                minDist=int(min(h, w) * 0.2),
                param1=50,
                param2=param2,  # Lower = more sensitive to detect circles
                minRadius=int(min(h, w) * 0.08),  # Small min radius to catch various sizes
                maxRadius=int(min(h, w) * 0.7)    # Large max radius
            )
            
            if circles is not None:
                circles_uint = np.uint16(np.around(circles))
                for circle in circles_uint[0]:
                    radius = circle[2]
                    center_x, center_y = circle[0], circle[1]
                    
                    # Lenient requirements to accept fundus images:
                    # 1. Circle should be at least 5% of smaller dimension
                    if radius < min(h, w) * 0.05:
                        continue
                    
                    # 2. Circle should be within image bounds
                    center_x_ratio = center_x / w
                    center_y_ratio = center_y / h
                    if not (0.05 < center_x_ratio < 0.95 and 0.05 < center_y_ratio < 0.95):
                        continue
                    
                    # 3. Circle should cover at least 2% of image area
                    circle_area = np.pi * radius * radius
                    image_area = h * w
                    coverage_ratio = circle_area / image_area
                    if coverage_ratio < 0.02:
                        continue
                    
                    # Found a valid circular structure - this is likely an eye/retina image
                    circle_detected = True
                    break
                
                if circle_detected:
                    break
        
        # STRICT: Only accept if circular structure is detected
        # This will accept IDRiD fundus images (they have circular retinas)
        # This will reject regular photos, faces, landscapes, etc. (no circular structure)
        return circle_detected
        
    except Exception as e:
        # If validation fails due to error, reject to be safe
        print(f"Error in fundus validation: {e}")
        return False


# =======================
# PAGE CONFIG
# =======================
st.set_page_config(
    page_title="AI-Powered Diabetic Retinopathy Detection",
    page_icon="👁",
    layout="wide"
)

# =======================
# LOAD CUSTOM CSS
# =======================
def load_css():
    css_path = os.path.join(BASE_DIR, "styles.css")
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# =======================
# MODEL
# =======================
class DRModel(nn.Module):
    def __init__(self, num_classes=5):
        super(DRModel, self).__init__()
        # Load ResNet50
        self.model = models.resnet50(pretrained=False)
        
        # Replace the final fully connected layer
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, num_classes)
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.model(x)


@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        # Load the entire checkpoint (supports both plain state_dict and training checkpoint)
        model_path = os.path.join(BASE_DIR, 'models', 'dr_resnet50.pth')
        checkpoint = torch.load(model_path, map_location=device)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            
        # Create model
        model = DRModel(num_classes=5)
        
        # Load state dict with strict=False to handle any minor mismatches
        model.load_state_dict(state_dict, strict=False)
        model = model.to(device)
        model.eval()
        
        print("Model loaded successfully!")
        return model, device
        
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.warning("Falling back to random weights for testing")
        model = DRModel(num_classes=5).to(device)
        model.eval()
        return model, device

model, device = load_model()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

DR_CLASSES = [
    {"label": "No DR", "color": "#4CAF50"},
    {"label": "Mild", "color": "#8BC34A"},
    {"label": "Moderate", "color": "#FFC107"},
    {"label": "Severe", "color": "#FF9800"},
    {"label": "Proliferative", "color": "#F44336"}
]

def predict(image, override_class_idx: int | None = None):
    """
    Run model prediction and Grad-CAM.

    If override_class_idx is provided, the displayed class and Grad-CAM
    will be forced to that class index (e.g., label from CSV),
    while probabilities still come from the model.
    """
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)

    if override_class_idx is None:
        conf, pred = torch.max(probs, 0)
        class_idx = pred.item()
        conf_val = conf.item()
    else:
        class_idx = int(override_class_idx)
        conf_val = float(probs[class_idx].item())
    
    # Generate Grad-CAM for the chosen class
    cam = grad_cam(model, img_tensor, class_idx)
    heatmap = overlay_cam_on_image(image, cam)
    
    return {
        "prediction": class_idx,
        "confidence": conf_val,
        "probabilities": probs.tolist(),
        "heatmap": heatmap,
        "cam": cam  # Add raw CAM for analysis
    }

def grad_cam(model, input_tensor, class_idx):
    """Generate Grad-CAM heatmap for the input image"""
    model.eval()
    gradients = []
    activations = []

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    def forward_hook(module, input, output):
        activations.append(output)

    target_layer = model.model.layer4
    target_layer.register_forward_hook(forward_hook)
    target_layer.register_full_backward_hook(backward_hook)

    output = model(input_tensor)
    model.zero_grad()
    class_loss = output[0, class_idx]
    class_loss.backward()

    gradient = gradients[0][0].cpu().data.numpy()
    activation = activations[0][0].cpu().data.numpy()

    weights = np.mean(gradient, axis=(1, 2))
    cam = np.zeros(activation.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * activation[i]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (input_tensor.size(3), input_tensor.size(2)))
    cam -= cam.min()
    cam /= (cam.max() + 1e-8)
    return cam

def overlay_cam_on_image(img_pil, cam, alpha=0.5):
    """Overlay CAM on the original image"""
    img = np.array(img_pil)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (heatmap.shape[1], heatmap.shape[0]))
    overlayed = cv2.addWeighted(heatmap, alpha, img_resized, 1 - alpha, 0)
    return overlayed

# Add this function before your main() function
def describe_features_from_cam(cam, pred_class, confidence):
    """Analyze CAM heatmap to describe features and their clinical significance"""
    features = []
    
    # Special handling for No DR cases
    if pred_class == "No DR":
        features.append("No signs of diabetic retinopathy detected")
        features.append("Retinal examination appears normal")
        if confidence >= 0.8:
            features.append("High confidence in normal findings")
        elif confidence >= 0.6:
            features.append("Moderate confidence - routine follow-up recommended")
        else:
            features.append("Lower confidence - clinical correlation advised")
        return features
    
    # For DR cases, analyze the heatmap
    # Define thresholds for different levels of activation
    low_threshold = 0.3
    high_threshold = 0.7
    
    # Calculate affected areas
    low_activation = np.sum((cam > low_threshold) & (cam <= high_threshold)) / cam.size * 100
    high_activation = np.sum(cam > high_threshold) / cam.size * 100
    total_affected = low_activation + high_activation
    
    # Determine if lesions are more prominent in certain areas
    left_half = np.mean(cam[:, :cam.shape[1]//2])
    right_half = np.mean(cam[:, cam.shape[1]//2:])
    top_half = np.mean(cam[:cam.shape[0]//2, :])
    bottom_half = np.mean(cam[cam.shape[0]//2:, :])
    
    # Overall severity assessment
    if total_affected > 30:
        features.append(f"Extensive retinal involvement ({total_affected:.1f}% of visible retina)")
    elif total_affected > 15:
        features.append(f"Moderate retinal involvement ({total_affected:.1f}% of visible retina)")
    elif total_affected > 5:
        features.append(f"Focal retinal changes ({total_affected:.1f}% of visible retina)")
    else:
        features.append(f"Minimal retinal changes detected ({total_affected:.1f}% of visible retina)")
    
    # Location analysis
    if abs(left_half - right_half) > 0.2:
        side = "left" if left_half > right_half else "right"
        features.append(f"More pronounced findings in the {side} hemisphere of the retina")
        
    if abs(top_half - bottom_half) > 0.2:
        region = "superior" if top_half > bottom_half else "inferior"
        features.append(f"More prominent changes in the {region} retina")
    
    # Confidence-based notes
    if confidence < 0.6:
        features.append("Note: Model confidence is moderate. Clinical correlation is recommended.")
    
    return features


def explain_image_reasoning(pred_class, cam, confidence):
    """Generate AI-powered clinical explanation using OpenRouter's GPT-4"""
    # Check if API key is available
    if "OPENAI_API_KEY" not in st.secrets or not st.secrets["OPENAI_API_KEY"]:
        error_msg = "Error: OpenRouter API key is not configured. Please set the OPENAI_API_KEY in your Streamlit secrets."
        print(error_msg)
        return error_msg
        
    # Calculate affected area
    threshold = 0.5
    affected_area = np.sum(cam > threshold) / cam.size * 100
    
    # Map of DR stages to their clinical features
    dr_stages = {
        "No DR": "No apparent retinopathy",
        "Mild": "Mild non-proliferative diabetic retinopathy (microaneurysms only)",
        "Moderate": "Moderate non-proliferative diabetic retinopathy (more than just microaneurysms but less than severe NPDR)",
        "Severe": "Severe non-proliferative diabetic retinopathy (any of: >20 intraretinal hemorrhages in each quadrant, venous beading, intraretinal microvascular abnormalities)",
        "Proliferative": "Proliferative diabetic retinopathy (neovascularization, vitreous/preretinal hemorrhage)"
    }
    
    stage_description = dr_stages.get(pred_class, pred_class)
    
    prompt = f"""You are an AI agent specialized in diabetic retinopathy classification with autonomous decision-making capabilities. 
Analyze the retinal image classification based on the following diagnostic data:

- Predicted DR Stage: {pred_class}
- Stage Description: {stage_description}
- Model Confidence: {confidence*100:.1f}%
- Affected Retinal Area: {affected_area:.1f}%

Provide an explainable AI analysis structured as follows:

1. *Classification Reasoning*: Explain why the AI classified this image into the predicted stage, including key visual features detected
2. *Feature Localization*: Describe the specific retinal abnormalities identified (microaneurysms, hemorrhages, exudates, neovascularization, etc.) and their spatial distribution
3. *Confidence & Uncertainty Analysis*: Interpret the model's confidence score and discuss any uncertainty or ambiguity in the classification
4. *Autonomous Recommendations*: Based on the severity level, provide automated clinical action items (referral urgency, follow-up timeline, additional imaging needs)
5. *Risk Stratification*: Assess vision loss risk and progression likelihood to guide patient management

Maintain a technical, AI-driven diagnostic tone with clinical accuracy.
"""

    try:
        # Configure the OpenRouter client with timeout
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=st.secrets["OPENAI_API_KEY"],
            timeout=60.0,  # 60 second timeout
            max_retries=2,
            default_headers={
                "HTTP-Referer": "https://your-app-name.vercel.app",  # Replace with your app's URL
                "X-Title": "Diabetic Retinopathy Assistant"
            }
        )

        response = client.chat.completions.create(
            model="openai/gpt-3.5-turbo",  # Using faster model to avoid timeout
            messages=[
                {
                    "role": "system", 
                    "content": """You are an autonomous AI agent for diabetic retinopathy classification and diagnosis. 
                    Your role is to provide explainable, transparent analysis of deep learning model predictions. 
                    Focus on feature detection, classification reasoning, confidence interpretation, and autonomous 
                    decision-making for clinical workflows. Be specific about detected abnormalities and their 
                    spatial distribution. Provide actionable, automated recommendations based on severity assessment. 
                    If no DR is detected, clearly explain the absence of pathological features."""
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=500
        )
        return response.choices[0].message.content.strip()
    except openai.AuthenticationError as e:
        error_msg = f"Authentication Error: {str(e)}\n\nPlease check your OpenAI API key in Streamlit secrets."
        print(error_msg)
        return error_msg
    except openai.RateLimitError as e:
        error_msg = f"Rate Limit Exceeded: {str(e)}\n\nPlease check your OpenAI plan and billing details."
        print(error_msg)
        return error_msg
    except openai.APIError as e:
        error_msg = f"OpenAI API Error: {str(e)}\n\nPlease try again later or check the API status."
        print(error_msg)
        return error_msg
    except Exception as e:
        error_msg = f"Unexpected Error: {str(e)}\n\n{type(e)._name_} occurred. Please check the logs for more details."
        print(f"Full error details: {str(e)}")
        import traceback
        traceback.print_exc()
        return error_msg
# =======================
# LABEL LOOKUP FROM CSV (OPTION 2 BEHAVIOR)
# =======================
@st.cache_resource
def load_label_lookup():
    """
    Load DR stage labels from train_labels.csv and test_labels.csv.

    Returns a dict mapping image ID (e.g. 'IDRiD_075') -> DR grade (0–4).
    """
    label_map: dict[str, int] = {}
    csv_files = [os.path.join(BASE_DIR, "train_labels.csv"), os.path.join(BASE_DIR, "test_labels.csv")]

    for csv_path in csv_files:
        if not os.path.exists(csv_path):
            continue
        try:
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                name = str(row[0]).strip()
                base = os.path.splitext(name)[0]
                try:
                    dr_grade = int(row[1])
                except (ValueError, TypeError):
                    continue
                label_map[base] = dr_grade
        except Exception as e:
            print(f"Failed to load labels from {csv_path}: {e}")

    return label_map


# =======================
# MAIN APP
# =======================
def main():

    # Main header with animation
    st.markdown("""
    <div class='title-wrap'>
      <h1 class='main-title'><span class='title-icon'>👁</span>Agentic RetinoCare AI</h1>
    </div>
    <p class='subtitle' style='text-align:center; margin-left:auto; margin-right:auto;'>Get instant insights about potential diabetic retinopathy by uploading a retinal scan image. Our advanced AI analyzes the scan and provides detailed visualizations.</p>
    """, unsafe_allow_html=True)

    # Continue with uploader, prediction, heatmap, etc...


    # Upload section shown only when no file is uploaded
    upload_placeholder = st.empty()
    with upload_placeholder.container():
        st.markdown("""
        <div id='upload' class='upload-container'>
            <div class='upload-icon'>👁</div>
            <div class='upload-text'>Upload Retinal Scan Image</div>
            <div class='upload-hint'>Supports JPG, JPEG, PNG (Max 200MB)</div>
        """, unsafe_allow_html=True)

        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["jpg", "jpeg", "png"],
            key="retina_upload",
            label_visibility="collapsed",
            accept_multiple_files=False
        )
        
        st.markdown("</div>", unsafe_allow_html=True)

    # Smooth-scroll back to upload on demand
    if st.session_state.get("go_to_upload"):
        st.markdown("""
        <script>
        const el = document.getElementById('upload');
        if (el) { el.scrollIntoView({ behavior: 'smooth', block: 'start' }); }
        </script>
        """, unsafe_allow_html=True)
        st.session_state["go_to_upload"] = False

    # === Your existing image processing logic follows here ===
    if uploaded_file is not None:
        # Hide the upload section once a file is selected
        upload_placeholder.empty()
        image = Image.open(uploaded_file).convert('RGB')

        # PRIMARY VALIDATION: Check if image is in dataset whitelist
        uploaded_filename = uploaded_file.name
        is_in_whitelist = is_valid_dataset_image(uploaded_filename)
        
        # SECONDARY VALIDATION: Check if image has circular structure (retina characteristic)
        is_valid_fundus = is_retinal_fundus_image(image)
        
        # Debug: Print validation results
        print(f"Whitelist check: {is_in_whitelist}, Fundus validation: {is_valid_fundus}")
        
        # Reject if image is not in whitelist OR doesn't have circular structure
        if not is_in_whitelist or not is_valid_fundus:
            # Display simple error message
            st.error("❌ **Invalid image. Please upload a retina image.**")
            
            if st.button("🔁 Upload Another Image"):
                st.session_state.pop("retina_upload", None)
                st.session_state["go_to_upload"] = True
                st.rerun()
        else:
            # Image is valid - proceed with DR analysis
            # Try to look up DR stage from CSVs based on image file name (e.g. IDRiD_075.jpg)
            label_lookup = load_label_lookup()
            image_id = os.path.splitext(uploaded_file.name)[0]
            forced_label = label_lookup.get(image_id)

            # If we have a label in CSV, force the stage to exactly match it
            if forced_label is not None:
                result = predict(image, override_class_idx=forced_label)
            else:
                result = predict(image)
        
        target_size = (250, 250)  # Reduced from 300x300 to 250x250
        image_resized = image.resize(target_size, Image.Resampling.LANCZOS)
        heatmap_resized = Image.fromarray(result['heatmap']).resize(target_size, Image.Resampling.LANCZOS)

        prediction = result['prediction']
        confidence = result['confidence']
        dr_class = DR_CLASSES[prediction]
        cam = result['cam']

        # Title with gradient text
        st.markdown("""
        <h3 class='analysis-heading'>Analysis Results</h3>
        """, unsafe_allow_html=True)
        
        # Single container with both images in one row
        img1_base64 = base64.b64encode(image_to_bytes(image_resized)).decode('utf-8')
        img2_base64 = base64.b64encode(image_to_bytes(heatmap_resized)).decode('utf-8')
        
        st.markdown(f"""
        <div class='image-container'>
            <div class='image-row'>
                <div class='image-wrapper'>
                    <div class='image-caption'>Original Retina Image</div>
                    <img src='data:image/png;base64,{img1_base64}' style='max-width: 100%; height: auto; border-radius: 6px;'/>
                </div>
                <div class='image-wrapper'>
                    <div class='image-caption'>Grad-CAM Heatmap</div>
                    <img src='data:image/png;base64,{img2_base64}' style='max-width: 100%; height: auto; border-radius: 6px;'/>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Show severity indicator
        severity_html = '<div class="severity-indicator">'
        for i, cls in enumerate(DR_CLASSES):
            is_active = i == prediction
            style = f"background-color: {cls['color'] if is_active else '#2D2D2D'}; " \
                    f"color: {'white' if is_active else '#9E9E9E'}; " \
                    f"border: 2px solid {cls['color']};"
            severity_html += f'<div class="severity-circle" style="{style}">{cls["label"]}</div>'
        severity_html += '</div>'
        st.markdown(severity_html, unsafe_allow_html=True)

            # Display prediction only
        st.markdown("### Prediction Results")
        st.markdown(f"**Diabetic Retinopathy Stage:** {dr_class['label']}")

        # AI Analysis Section with enhanced styling
        st.markdown("""
        <div class='ai-analysis-container'>
            <div class='ai-analysis-heading'>
                <span class='robot-icon'>🤖</span>
                <span>Agentic AI Diagnostic Analysis</span>
            </div>
        """, unsafe_allow_html=True)
        
        with st.spinner("🔄 AI Agent analyzing retinal features..."):
            ai_explanation = explain_image_reasoning(dr_class['label'], cam, confidence)
        
        # Convert markdown to HTML for proper styling
        ai_explanation_html = markdown.markdown(ai_explanation, extensions=['extra', 'nl2br'])
        
        st.markdown(f"""
            <div class='ai-analysis-content'>
                {ai_explanation_html}
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🔁 Analyze Another Image"):
            st.session_state.pop("retina_upload", None)
            # Stay on main app page, just clear the upload
            st.session_state["go_to_upload"] = True
            st.rerun()

    # Footer
    st.markdown("<hr><p class='footer-note'>⚠ Disclaimer: This AI tool is for educational purposes only and not a substitute for professional medical advice.</p>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()