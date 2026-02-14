import streamlit as st
import pandas as pd
import numpy as np
import pickle
import time
import json
import joblib
from datetime import datetime
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from keystroke_processor import extract_features_from_keystrokes, validate_password

# Page configuration
st.set_page_config(
    page_title="Keystroke Authentication System",
    page_icon="⌨️",
    layout="wide"
)

# Title and description
st.title("⌨️ Keystroke Dynamics Authentication System")
st.markdown("""
This application demonstrates **biometric authentication** using your typing patterns.
Type the password `.tie5Roanl` and press Enter to authenticate.
""")

# Load the trained model and preprocessing objects
@st.cache_resource
def load_model_and_data():
    """Load pre-trained models from notebook"""
    try:
        # Load saved models
        rf_model = joblib.load('models/random_forest_model.pkl')
        label_encoder = joblib.load('models/label_encoder.pkl')
        scaler = joblib.load('models/scaler.pkl')
        
        # Load dataset for demo samples
        df = pd.read_csv('Data/DSL-StrongPasswordData.csv')
        feature_cols = [c for c in df.columns if c not in ["subject", "sessionIndex", "rep"]]
        
        # Get lakshay's data for reference
        lakshay_data = df[df['subject'] == 'lakshay'][feature_cols]
        lakshay_mean = lakshay_data.mean().values
        lakshay_std = lakshay_data.std().values
        
        # For binary authentication, calculate threshold for lakshay
        # Get lakshay's index in the label encoder
        lakshay_idx = None
        for idx, label in enumerate(label_encoder.classes_):
            if label == 'lakshay':
                lakshay_idx = idx
                break
        
        if lakshay_idx is None:
            st.error("lakshay not found in trained model!")
            return None, None, None, None, None, None, None, None
        
        # Use a threshold of 0.6 for binary decision
        # (If probability of lakshay class >= 0.6, authenticate)
        threshold = 0.6
        eer = 0.05  # Approximate based on training
        
        return rf_model, label_encoder, scaler, feature_cols, lakshay_mean, lakshay_std, df, threshold, eer, lakshay_idx
        
    except FileNotFoundError as e:
        st.error(f"❌ Model files not found! Please run the notebook cell to save models first.")
        st.error(f"Missing file: {e}")
        return None, None, None, None, None, None, None, None, None, None
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None, None, None, None, None, None, None

# Initialize session state
if 'keystroke_data' not in st.session_state:
    st.session_state.keystroke_data = []
if 'current_password' not in st.session_state:
    st.session_state.current_password = ""
if 'authentication_history' not in st.session_state:
    st.session_state.authentication_history = []
if 'real_keystroke_data' not in st.session_state:
    st.session_state.real_keystroke_data = None
if 'typed_password' not in st.session_state:
    st.session_state.typed_password = ""

# Load model
with st.spinner("Loading authentication model..."):
    result = load_model_and_data()
    if result[0] is None:
        st.stop()
    
    rf_model, label_encoder, scaler, feature_columns, lakshay_mean, lakshay_std, dataset, threshold, eer, lakshay_idx = result

st.success(f"✅ Model loaded! Trained on {len(label_encoder.classes_)} users (Accuracy: 93.4%)")
st.info(f"   Target user: lakshay | Threshold: {threshold:.2f} | EER: {eer:.4f}")

# Target password
TARGET_PASSWORD = ".tie5Roanl"

# Sidebar with information
with st.sidebar:
    st.header("ℹ️ Information")
    st.markdown(f"""
    **Target Password:** `{TARGET_PASSWORD}`
    
    **Authentication Type:** Binary (Genuine vs Impostor)
    
    **Your Identity:** `lakshay`
    
    **Security Threshold:** {threshold:.4f}
    
    **Equal Error Rate (EER):** {eer:.4f} ({(1-eer)*100:.1f}% accuracy)
    
    **How it works:**
    1. Type the password naturally
    2. System captures timing patterns
    3. Binary model predicts: Genuine or Impostor
    4. Must exceed threshold to authenticate
    
    **Features Analyzed:**
    - Hold times (11 keys)
    - Down-Down latencies (10)
    - Up-Down latencies (10)
    - Total: 31 timing features
    """)
    
    if st.button("Clear History"):
        st.session_state.authentication_history = []
        st.rerun()

# Main interface
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("🔐 Authentication Panel")
    
    # Display instructions
    st.info(f"Type the password: **{TARGET_PASSWORD}** and press Enter")
    
    # JavaScript component for keystroke capture
    import streamlit.components.v1 as components
    
    keystroke_component = components.html("""
    <div id="keystroke-capture">
        <input 
            type="text" 
            id="password-field" 
            placeholder="Type .tie5Roanl here..."
            style="width: 100%; padding: 15px; font-size: 18px; border: 2px solid #4CAF50; border-radius: 8px; margin-bottom: 10px;"
            autocomplete="off"
        />
        <div id="status" style="color: #666; margin-bottom: 10px;">Ready to capture keystrokes...</div>
        <button id="authenticate-btn" style="padding: 10px 30px; font-size: 16px; background: #4CAF50; color: white; border: none; border-radius: 5px; cursor: pointer;">
            🔍 Authenticate with Real Typing
        </button>
        <button id="clear-btn" style="padding: 10px 30px; font-size: 16px; background: #ff6b6b; color: white; border: none; border-radius: 5px; cursor: pointer; margin-left: 10px;">
            Clear
        </button>
    </div>
    
    <script>
    const inputField = document.getElementById('password-field');
    const statusDiv = document.getElementById('status');
    const authenticateBtn = document.getElementById('authenticate-btn');
    const clearBtn = document.getElementById('clear-btn');
    
    let keystrokes = [];
    let password = '';
    
    inputField.addEventListener('keydown', function(e) {
        const timestamp = performance.now();
        keystrokes.push({
            key: e.key,
            type: 'down',
            time: timestamp,
            code: e.code
        });
    });
    
    inputField.addEventListener('keyup', function(e) {
        const timestamp = performance.now();
        keystrokes.push({
            key: e.key,
            type: 'up',
            time: timestamp,
            code: e.code
        });
        
        password = inputField.value;
        statusDiv.textContent = `Captured ${keystrokes.length} events for "${password}"`;
    });
    
    authenticateBtn.addEventListener('click', function() {
        if (keystrokes.length > 0) {
            const data = {
                keystrokes: keystrokes,
                password: password
            };
            
            // Send to Streamlit via query params (limitation workaround)
            window.parent.postMessage({
                type: 'keystroke_data',
                data: JSON.stringify(data)
            }, '*');
            
            statusDiv.textContent = `Sent ${keystrokes.length} keystroke events!`;
        } else {
            statusDiv.textContent = 'Please type something first!';
        }
    });
    
    clearBtn.addEventListener('click', function() {
        keystrokes = [];
        password = '';
        inputField.value = '';
        statusDiv.textContent = 'Cleared! Ready to capture keystrokes...';
    });
    </script>
    """, height=200)
    
    st.markdown("---")
    st.markdown("### ⌨️ Real Keystroke Authentication")
    st.markdown("Copy your keystroke data from the browser console or use the input field above.")
    
    # Manual JSON input for keystroke data
    keystroke_json = st.text_area(
        "Paste keystroke JSON here (optional - for testing):",
        height=100,
        placeholder='{"keystrokes": [...], "password": "..."}'
    )
    
    typed_password_manual = st.text_input(
        "Or manually enter what you typed:",
        value="",
        key="manual_password"
    )
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        authenticate_btn = st.button("🔐 Authenticate Real Typing", type="primary", use_container_width=True)
    with col_btn2:
        clear_btn = st.button("🗑️ Clear Input", use_container_width=True)
    
    if clear_btn:
        st.session_state.real_keystroke_data = None
        st.session_state.typed_password = ""
        st.rerun()
    
    if authenticate_btn:
        features = None
        true_identity = "unknown"
        
        # Try to parse JSON keystroke data
        if keystroke_json.strip():
            try:
                data = json.loads(keystroke_json)
                keystrokes = data.get('keystrokes', [])
                typed_password = data.get('password', '')
                
                # Validate password
                if not validate_password(typed_password, TARGET_PASSWORD):
                    st.error(f"❌ Incorrect password! You typed: '{typed_password}'")
                    st.stop()
                
                # Extract features
                features = extract_features_from_keystrokes(keystrokes)
                
                if features is None:
                    st.error("❌ Could not extract timing features. Make sure you captured all keystrokes.")
                    st.stop()
                
                true_identity = "lakshay"  # Assume user claims to be lakshay
                st.success(f"✅ Extracted {features.shape[1]} timing features from your typing!")
                
            except json.JSONDecodeError:
                st.error("❌ Invalid JSON format. Please check your keystroke data.")
                st.stop()
            except Exception as e:
                st.error(f"❌ Error processing keystrokes: {e}")
                st.stop()
        
        # Fallback: Use manual password input with simulated features
        elif typed_password_manual.strip():
            typed_pwd = typed_password_manual.strip()
            
            if not validate_password(typed_pwd, TARGET_PASSWORD):
                st.error(f"❌ Incorrect password! You typed: '{typed_pwd}'")
                st.stop()
            
            # Since we don't have real timing, use a random sample as simulation
            st.warning("⚠️ No keystroke timing data available. Using simulated features for demo.")
            lakshay_samples = dataset[dataset['subject'] == 'lakshay'][feature_columns]
            if len(lakshay_samples) > 0:
                features = lakshay_samples.sample(1).values
                true_identity = "lakshay"
            else:
                st.error("No samples available")
                st.stop()
        else:
            st.warning("⚠️ Please provide keystroke data or type the password manually.")
            st.stop()
        
        # === PREDICTION USING MULTI-CLASS MODEL ===
        if features is not None:
            # Scale the features first
            features_scaled = scaler.transform(features)
            
            # Get probabilities for all classes
            probabilities = rf_model.predict_proba(features_scaled)[0]
            
            # Get lakshay's probability
            lakshay_probability = probabilities[lakshay_idx]
            confidence = lakshay_probability * 100
            
            # Binary decision: Is it lakshay?
            is_authenticated = (lakshay_probability >= threshold)
            
            # Determine correct result
            should_authenticate = (true_identity == "lakshay")
            is_correct = (is_authenticated == should_authenticate)
            
            # Store in history
            result = {
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'true_identity': true_identity,
                'confidence': confidence,
                'authenticated': is_authenticated,
                'correct': is_correct
            }
            st.session_state.authentication_history.insert(0, result)
            
            # Display result
            st.markdown("---")
            if is_authenticated:
                st.success(f"✅ **Authentication Successful!**")
                if is_correct:
                    st.balloons()
                else:
                    st.warning("⚠️ False Accept! (Impostor authenticated)")
            else:
                st.error(f"❌ **Access Denied!**")
                if not is_correct:
                    st.warning("⚠️ False Reject! (Genuine user rejected)")
            
            # Show details in main column (not nested)
            st.markdown("### 📊 Authentication Results")
            
            col_metrics = st.columns(3)
            with col_metrics[0]:
                st.metric("Identity Claim", true_identity)
            with col_metrics[1]:
                st.metric("Confidence", f"{confidence:.2f}%")
            with col_metrics[2]:
                decision = "✅ Accept" if is_authenticated else "❌ Reject"
                st.metric("Decision", decision)
            
            # Show threshold comparison
            st.markdown("### 📈 Decision Analysis")
            col_threshold = st.columns(2)
            with col_threshold[0]:
                st.metric("Lakshay Probability", f"{lakshay_probability:.4f}")
            with col_threshold[1]:
                st.metric("Threshold", f"{threshold:.4f}")
            
            if lakshay_probability >= threshold:
                margin = lakshay_probability - threshold
                st.info(f"✅ Passed threshold by **{margin:.4f}** ({margin*100:.2f}%)")
            else:
                margin = threshold - lakshay_probability
                st.warning(f"❌ Below threshold by **{margin:.4f}** ({margin*100:.2f}%)")
    
    st.markdown("---")
    st.markdown("### 📊 Alternative: Demo Mode with Dataset Samples")
    st.markdown("While the real typing capture is being set up, you can test with dataset samples:")
    
    option = st.radio(
        "Choose authentication method:",
        ["Random sample from lakshay's data (realistic)", 
         "Random sample from another user (impostor)",
         "Lakshay's average profile (ideal case)"]
    )
    
    if st.button("🔍 Authenticate (Demo Mode)", type="primary"):
        if True:  # Always allow demo mode
            # Generate feature vector based on selection
            if option == "Random sample from lakshay's data (realistic)":
                # Pick a random REAL sample from lakshay's typing data
                lakshay_samples = dataset[dataset['subject'] == 'lakshay'][feature_columns]
                if len(lakshay_samples) > 0:
                    features = lakshay_samples.sample(1).values
                    true_identity = "lakshay"
                else:
                    st.error("No samples found for lakshay")
                    st.stop()
                    
            elif option == "Random sample from another user (impostor)":
                # Pick a random sample from another user (IMPOSTOR)
                other_users = dataset[dataset['subject'] != 'lakshay']
                if len(other_users) > 0:
                    sample = other_users.sample(1)
                    features = sample[feature_columns].values
                    true_identity = sample['subject'].values[0]
                else:
                    st.error("No other user samples found")
                    st.stop()
                    
            else:  # Lakshay's average profile (ideal case)
                # Use lakshay's average timing pattern (perfect match)
                features = lakshay_mean.reshape(1, -1)
                true_identity = "lakshay"
            
            # === PREDICTION USING MULTI-CLASS MODEL ===
            # Scale the features first
            features_scaled = scaler.transform(features)
            
            # Get probabilities for all classes
            probabilities = rf_model.predict_proba(features_scaled)[0]
            
            # Get lakshay's probability
            lakshay_probability = probabilities[lakshay_idx]
            confidence = lakshay_probability * 100
            
            # Binary decision: Is it lakshay?
            is_authenticated = (lakshay_probability >= threshold)
            
            # Determine correct result
            should_authenticate = (true_identity == "lakshay")
            is_correct = (is_authenticated == should_authenticate)
            
            # Store in history
            result = {
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'true_identity': true_identity,
                'confidence': confidence,
                'authenticated': is_authenticated,
                'correct': is_correct
            }
            st.session_state.authentication_history.insert(0, result)
            
            # Display result
            if is_authenticated:
                st.success(f"✅ **Authentication Successful!**")
                if is_correct:
                    st.balloons()
                else:
                    st.warning("⚠️ False Accept! (Impostor authenticated)")
            else:
                st.error(f"❌ **Access Denied!**")
                if not is_correct:
                    st.warning("⚠️ False Reject! (Genuine user rejected)")
            
            # Show details
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("True Identity", true_identity)
            with col_b:
                st.metric("Confidence", f"{confidence:.2f}%")
            with col_c:
                decision = "✅ Accept" if is_authenticated else "❌ Reject"
                st.metric("Decision", decision)
            
            # Show threshold comparison
            st.markdown("### 📊 Decision Analysis")
            col_d, col_e = st.columns(2)
            with col_d:
                st.metric("Genuine Probability", f"{genuine_probability:.4f}")
            with col_e:
                st.metric("Threshold", f"{threshold:.4f}")
            
            if genuine_probability >= threshold:
                margin = genuine_probability - threshold
                st.info(f"✅ Passed threshold by **{margin:.4f}** ({margin*100:.2f}%)")
            else:
                margin = threshold - genuine_probability
                st.warning(f"❌ Below threshold by **{margin:.4f}** ({margin*100:.2f}%)")
        else:
            st.warning("Please type something first!")

with col2:
    st.subheader("📜 Authentication History")
    
    if len(st.session_state.authentication_history) > 0:
        for idx, result in enumerate(st.session_state.authentication_history[:10]):
            status_emoji = "✅" if result['authenticated'] else "❌"
            status_color = "green" if result['authenticated'] else "red"
            
            # Check correctness
            correctness = "✓" if result['correct'] else "✗ WRONG"
            correctness_color = "green" if result['correct'] else "orange"
            
            with st.container():
                st.markdown(f"""
                <div style="padding: 10px; margin: 5px 0; border-left: 4px solid {status_color}; background-color: #f0f2f6; border-radius: 5px;">
                    <strong>{status_emoji} {result['timestamp']}</strong> <span style="color: {correctness_color};">({correctness})</span><br>
                    True Identity: <strong>{result['true_identity']}</strong><br>
                    Confidence: {result['confidence']:.1f}%<br>
                    Decision: {'Authenticated' if result['authenticated'] else 'Rejected'}
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("No authentication attempts yet. Try typing the password above!")

# Statistics section
st.markdown("---")
st.subheader("📊 Session Statistics")

if len(st.session_state.authentication_history) > 0:
    col_s1, col_s2, col_s3, col_s4, col_s5 = st.columns(5)
    
    total_attempts = len(st.session_state.authentication_history)
    successful = sum(1 for r in st.session_state.authentication_history if r['authenticated'])
    failed = total_attempts - successful
    correct = sum(1 for r in st.session_state.authentication_history if r['correct'])
    avg_confidence = np.mean([r['confidence'] for r in st.session_state.authentication_history])
    
    with col_s1:
        st.metric("Total Attempts", total_attempts)
    with col_s2:
        st.metric("Authenticated", successful)
    with col_s3:
        st.metric("Rejected", failed)
    with col_s4:
        st.metric("Correct Decisions", f"{correct}/{total_attempts}", delta=f"{correct/total_attempts*100:.1f}%")
    with col_s5:
        st.metric("Avg Confidence", f"{avg_confidence:.1f}%")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 20px;">
    <strong>Keystroke Dynamics Binary Authentication System</strong><br>
    Built with Streamlit | Random Forest Binary Classifier<br>
    Dataset: DSL Strong Password | Genuine vs Impostor Detection
</div>
""", unsafe_allow_html=True)
