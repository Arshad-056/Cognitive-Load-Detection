import streamlit as st
import cv2
import time
import uuid
import pandas as pd
from processor import AdvancedCognitiveMonitor
from database import DatabaseHandler

st.set_page_config(page_title="CLARE: Cognitive Detection", layout="wide")

db = DatabaseHandler()
if 'session_id' not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8] 
if 'show_report' not in st.session_state:
    st.session_state.show_report = False

@st.dialog("🌬️ Adaptive Intervention: Zen Mode")
def zen_mode_intervention():
    st.warning("Your cognitive load has reached critical levels.")
    st.write("Please take your hands off the keyboard and follow the breathing exercise for 10 seconds.")
    
    progress = st.progress(0)
    for i in range(100):
        time.sleep(0.1)
        progress.progress(i + 1)
    
    st.success("Neurological reset complete. You may resume your task.")
    if st.button("Resume Session"):
        st.rerun()

# --- UI LOGIC ---
if not st.session_state.show_report:
    st.title(f"🧠 Live Multimodal Session (ID: {st.session_state.session_id})")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        frame_placeholder = st.empty()
    with col2:
        ui_status = st.empty()
        progress_bar = st.progress(0)
        metric_placeholder = st.empty()
        insight_placeholder = st.empty()
        alert_placeholder = st.empty()
        
        if 'monitor' not in st.session_state:
            st.session_state.monitor = AdvancedCognitiveMonitor()
        
        if st.button("End Session & Generate Report", type="primary"):
            st.session_state.monitor.stop() 
            st.session_state.show_report = True
            st.rerun()

    cap = cv2.VideoCapture(0)
    CALIBRATION_TIME = 15 
    session_start_time = time.time()
    last_log_time = time.time()

    while cap.isOpened() and not st.session_state.show_report:
        ret, frame = cap.read()
        if not ret: break
        
        current_time = time.time()
        elapsed_time = current_time - session_start_time
        
        # --- Handle Calibration UI ---
        if elapsed_time < CALIBRATION_TIME:
            progress = min(1.0, elapsed_time / CALIBRATION_TIME)
            progress_bar.progress(progress)
            ui_status.info("⏳ **CALIBRATING VISION & INTERACTION**\nPlease look at the screen and use your mouse/keyboard normally...")
            st.session_state.monitor.process_frame(frame) 
            cv2.putText(frame, f"CALIBRATING: {int(CALIBRATION_TIME - elapsed_time)}s", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            frame_placeholder.image(frame, channels="BGR")
            continue 

        elif st.session_state.monitor.is_calibrating:
            st.session_state.monitor.finish_calibration()
            progress_bar.empty()
            ui_status.success("✅ Neural Baseline Locked. Live Tracking Active.")
            time.sleep(1) 
            ui_status.empty()

        # --- Normal Live Inference (Phase 5 unpacked 3 variables) ---
        current_load, needs_break, ai_insight = st.session_state.monitor.process_frame(frame)
        
        status = "LOW" if current_load < 30 else "MEDIUM" if current_load < 70 else "HIGH"
        color = "green" if status == "LOW" else "orange" if status == "MEDIUM" else "red"
        
        if current_time - last_log_time >= 1.0:
            db.log_data(st.session_state.session_id, current_load, status, needs_break)
            last_log_time = current_time

        frame_placeholder.image(frame, channels="BGR")
        metric_placeholder.markdown(f"### Current AI Load: :{color}[{status}] ({current_load}%)")
        insight_placeholder.markdown(f"{ai_insight}") # Displays the XAI reason
        
        if needs_break:
            cap.release() # Pause the camera
            zen_mode_intervention() # Trigger the adaptive pop-up
            break

    if cap.isOpened():
        cap.release()

# --- POST-SESSION REPORT UI ---
else:
    st.title("📊 Post-Session Multimodal Report")
    st.subheader(f"Session ID: {st.session_state.session_id}")
    
    df = db.get_session_data(st.session_state.session_id)
    
    if df.empty:
        st.warning("No data was logged for this session.")
    else:
        if df['cognitive_load'].dtype == object:
            df['cognitive_load'] = df['cognitive_load'].astype(str).str.replace('\x00', '', regex=False)
        df['cognitive_load'] = pd.to_numeric(df['cognitive_load'], errors='coerce')
        
        avg_load = df['cognitive_load'].mean()
        peak_load = df['cognitive_load'].max()
        
        if pd.isna(avg_load): avg_load = 0
        if pd.isna(peak_load): peak_load = 0
            
        total_time = len(df)
        time_in_high = len(df[df['status'] == 'HIGH'])
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Average Cognitive Load", f"{int(avg_load)}%")
        c2.metric("Peak Cognitive Load", f"{int(peak_load)}%")
        c3.metric("Total Session Time", f"{total_time} sec")
        c4.metric("Time in 'HIGH' State", f"{time_in_high} sec")
        
        st.divider()
        st.markdown("### 📈 Deep Learning Load Timeline")
        st.line_chart(df['cognitive_load'])
        
        st.markdown("### 🚦 Load State Distribution")
        status_counts = df['status'].value_counts()
        st.bar_chart(status_counts)
        
        if st.button("Start New Session"):
            if 'monitor' in st.session_state:
                del st.session_state.monitor 
            st.session_state.session_id = str(uuid.uuid4())[:8]
            st.session_state.show_report = False
            st.rerun()