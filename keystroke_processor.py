"""
Keystroke timing feature extraction module
Converts raw keystroke events into 31 timing features matching the dataset format
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional

# Password key sequence: .tie5Roanl
PASSWORD_KEYS = ['.', 't', 'i', 'e', '5', 'R', 'o', 'a', 'n', 'l', 'Return']

def extract_features_from_keystrokes(keystrokes: List[Dict]) -> Optional[np.ndarray]:
    """
    Extract 31 timing features from raw keystroke events.
    
    Features (all converted to SECONDS to match training data):
    - 11 hold times (H.period ... H.Return)
    - 10 down-down latencies (DD.period.t ... DD.l.Return)
    - 10 up-down latencies (UD.period.t ... UD.l.Return)
    
    Args:
        keystrokes: List of dictionaries with keys: 'key', 'type', 'time', 'code'
                    Time values expected in MILLISECONDS (will be converted to seconds)
        
    Returns:
        numpy array of 31 features in SECONDS, or None if extraction failed
    """
    
    # Normalize keystroke data
    events = []
    for ks in keystrokes:
        key = ks['key']
        # Normalize key names
        if key == 'Enter':
            key = 'Return'
        elif key == 'Shift':
            continue  # Skip shift keys
        
        events.append({
            'key': key,
            'type': ks['type'],
            'time': ks['time'] / 1000.0  # Convert milliseconds to seconds
        })
    
    if len(events) < 22:  # At least 11 keys * 2 events (down+up)
        return None
    
    # Group events by key
    key_events = {}
    for event in events:
        key = event['key']
        if key not in key_events:
            key_events[key] = {'down': [], 'up': []}
        key_events[key][event['type']].append(event['time'])
    
    # Extract features
    features = []
    
    # === 1. HOLD TIMES (11 features) ===
    # H.key = time between key press and release
    hold_times = []
    for key in PASSWORD_KEYS:
        if key in key_events and key_events[key]['down'] and key_events[key]['up']:
            # Use first occurrence
            down_time = key_events[key]['down'][0]
            # Find corresponding up event (should be shortly after down)
            up_times = [t for t in key_events[key]['up'] if t > down_time]
            if up_times:
                hold_time = up_times[0] - down_time
                hold_times.append(hold_time)
            else:
                hold_times.append(np.nan)
        else:
            hold_times.append(np.nan)
    
    features.extend(hold_times)
    
    # === 2. DOWN-DOWN LATENCIES (10 features) ===
    # DD.key1.key2 = time between pressing key1 and pressing key2
    dd_latencies = []
    for i in range(len(PASSWORD_KEYS) - 1):
        key1 = PASSWORD_KEYS[i]
        key2 = PASSWORD_KEYS[i + 1]
        
        if (key1 in key_events and key_events[key1]['down'] and
            key2 in key_events and key_events[key2]['down']):
            down1 = key_events[key1]['down'][0]
            down2 = key_events[key2]['down'][0]
            dd_latency = down2 - down1
            dd_latencies.append(dd_latency)
        else:
            dd_latencies.append(np.nan)
    
    features.extend(dd_latencies)
    
    # === 3. UP-DOWN LATENCIES (10 features) ===
    # UD.key1.key2 = time between releasing key1 and pressing key2
    ud_latencies = []
    for i in range(len(PASSWORD_KEYS) - 1):
        key1 = PASSWORD_KEYS[i]
        key2 = PASSWORD_KEYS[i + 1]
        
        if (key1 in key_events and key_events[key1]['up'] and
            key2 in key_events and key_events[key2]['down']):
            up1_times = [t for t in key_events[key1]['up'] if t > key_events[key1]['down'][0]]
            if up1_times and key_events[key2]['down']:
                up1 = up1_times[0]
                down2 = key_events[key2]['down'][0]
                ud_latency = down2 - up1
                ud_latencies.append(ud_latency)
            else:
                ud_latencies.append(np.nan)
        else:
            ud_latencies.append(np.nan)
    
    features.extend(ud_latencies)
    
    # Check if we have enough valid features
    features_array = np.array(features)
    if np.isnan(features_array).sum() > 10:  # Too many missing values
        return None
    
    # Replace remaining NaNs with median of non-NaN values
    if np.isnan(features_array).any():
        median_val = np.nanmedian(features_array)
        features_array = np.where(np.isnan(features_array), median_val, features_array)
    
    return features_array.reshape(1, -1)


def validate_password(typed_password: str, target_password: str) -> bool:
    """
    Check if the typed password matches the target password.
    
    Args:
        typed_password: What the user typed
        target_password: Expected password
        
    Returns:
        True if passwords match, False otherwise
    """
    return typed_password.strip() == target_password


def get_feature_names():
    """Return the 31 feature column names in order"""
    features = []
    
    # Hold times
    for key in PASSWORD_KEYS:
        features.append(f'H.{key}')
    
    # Down-Down latencies
    for i in range(len(PASSWORD_KEYS) - 1):
        key1 = PASSWORD_KEYS[i]
        key2 = PASSWORD_KEYS[i + 1]
        features.append(f'DD.{key1}.{key2}')
    
    # Up-Down latencies
    for i in range(len(PASSWORD_KEYS) - 1):
        key1 = PASSWORD_KEYS[i]
        key2 = PASSWORD_KEYS[i + 1]
        features.append(f'UD.{key1}.{key2}')
    
    return features
