import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import io
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Student Dropout Prediction System",
    page_icon="🎓",
    layout="wide"
)

# Initialize session state
if 'trained_model' not in st.session_state:
    st.session_state['trained_model'] = None
if 'scaler' not in st.session_state:
    st.session_state['scaler'] = None
if 'feature_columns' not in st.session_state:
    st.session_state['feature_columns'] = None

# Title
st.title("🎓 Student Dropout Prediction System")
st.markdown("Predict student dropout risk based on attendance, marks, backlogs, and internal performance")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page", ["📊 Train Model", "🔮 Predict Dropout", "📈 Batch Predictions"])

# ============= PAGE 1: TRAIN MODEL =============
if page == "📊 Train Model":
    st.header("📊 Train Dropout Prediction Model")
    
    tab1, tab2 = st.tabs(["Upload Training Data", "Use Sample Data"])
    
    with tab1:
        st.subheader("Upload Your Dataset")
        st.info("Your CSV should include: attendance, marks, backlogs, internal_performance, and dropout (0=No, 1=Yes)")
        
        uploaded_file = st.file_uploader("Upload CSV file for training", type=['csv'], key="train")
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            df = df.dropna(how="all")
            st.write("**Data Preview:**")
            st.dataframe(df.head(10))
            
            st.write(f"**Dataset Shape:** {df.shape[0]} rows, {df.shape[1]} columns")
            
    with tab2:
        st.subheader("Generate Sample Dataset")
        
        if st.button("Generate Sample Data"):
            np.random.seed(42)
            n_samples = 500
            
            # Generate realistic student data
            attendance = np.random.normal(75, 15, n_samples).clip(0, 100)
            marks = np.random.normal(65, 20, n_samples).clip(0, 100)
            backlogs = np.random.poisson(1.5, n_samples).clip(0, 10)
            internal_performance = np.random.normal(70, 18, n_samples).clip(0, 100)
            
            # Create dropout based on weighted factors
            dropout_score = (
                (100 - attendance) * 0.3 +
                (100 - marks) * 0.25 +
                backlogs * 5 +
                (100 - internal_performance) * 0.25
            )
            dropout = (dropout_score > 50).astype(int)
            
            df = pd.DataFrame({
                'student_id': range(1, n_samples + 1),
                'attendance': attendance,
                'marks': marks,
                'backlogs': backlogs,
                'internal_performance': internal_performance,
                'dropout': dropout
            })
            
            st.success("✅ Sample data generated!")
            st.write("**Data Preview:**")
            st.dataframe(df.head(10))
            
            # Download sample data
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            st.download_button(
                "⬇️ Download Sample Data",
                csv_buffer.getvalue(),
                "sample_student_data.csv",
                "text/csv"
            )
    
    # Model Training Section
    if 'df' in locals():
        st.subheader("🤖 Model Training Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            model_choice = st.selectbox(
                "Select Algorithm",
                ["Random Forest", "Gradient Boosting", "Logistic Regression"]
            )
        
        with col2:
            test_size = st.slider("Test Set Size (%)", 10, 40, 20)
        
        if st.button("🚀 Train Model", type="primary"):
            with st.spinner("Training model..."):
                
                # Prepare data
                feature_cols = ['attendance', 'marks', 'backlogs', 'internal_performance']
                X = df[feature_cols]
                y = df['dropout']
                
                # Train-test split
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size/100, random_state=42
                )
                
                # Scaling
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # Model selection
                if model_choice == "Random Forest":
                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                elif model_choice == "Gradient Boosting":
                    model = GradientBoostingClassifier(n_estimators=100, random_state=42)
                else:
                    model = LogisticRegression(random_state=42, max_iter=1000)
                
                # Train
                model.fit(X_train_scaled, y_train)
                
                # Predictions
                y_pred = model.predict(X_test_scaled)
                accuracy = accuracy_score(y_test, y_pred)
                
                # Save to session state
                st.session_state['trained_model'] = model
                st.session_state['scaler'] = scaler
                st.session_state['feature_columns'] = feature_cols
                
                st.success(f"✅ Model trained successfully! Accuracy: {accuracy*100:.2f}%")
                
                # Display metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Accuracy", f"{accuracy*100:.2f}%")
                with col2:
                    dropout_rate = (y == 1).sum() / len(y) * 100
                    st.metric("Dropout Rate", f"{dropout_rate:.1f}%")
                with col3:
                    st.metric("Training Samples", len(X_train))
                
                # Confusion Matrix
                st.subheader("📊 Model Performance")
                cm = confusion_matrix(y_test, y_pred)
                
                fig = px.imshow(cm, 
                               labels=dict(x="Predicted", y="Actual", color="Count"),
                               x=['No Dropout', 'Dropout'],
                               y=['No Dropout', 'Dropout'],
                               text_auto=True,
                               color_continuous_scale='Blues')
                fig.update_layout(title="Confusion Matrix")
                st.plotly_chart(fig)
                
                # Classification Report
                report = classification_report(y_test, y_pred, output_dict=True)
                st.write("**Classification Report:**")
                st.json(report)
                
                # Feature Importance (for tree-based models)
                if model_choice in ["Random Forest", "Gradient Boosting"]:
                    st.subheader("🎯 Feature Importance")
                    importance_df = pd.DataFrame({
                        'Feature': feature_cols,
                        'Importance': model.feature_importances_
                    }).sort_values('Importance', ascending=False)
                    
                    fig = px.bar(importance_df, x='Importance', y='Feature', 
                                orientation='h', title="Feature Importance")
                    st.plotly_chart(fig)
                
                # Save model option
                model_data = {
                    'model': model,
                    'scaler': scaler,
                    'feature_columns': feature_cols
                }
                model_bytes = pickle.dumps(model_data)
                
                st.download_button(
                    "💾 Download Trained Model",
                    model_bytes,
                    "dropout_model.pkl",
                    "application/octet-stream"
                )

# ============= PAGE 2: PREDICT DROPOUT =============
elif page == "🔮 Predict Dropout":
    st.header("🔮 Predict Student Dropout Risk")
    
    # Check if model is trained
    if st.session_state['trained_model'] is None:
        st.warning("⚠️ No model trained yet. Please train a model first or upload a pre-trained model.")
        
        uploaded_model = st.file_uploader("Upload Pre-trained Model (.pkl)", type=['pkl'])
        if uploaded_model is not None:
            model_data = pickle.load(uploaded_model)
            st.session_state['trained_model'] = model_data['model']
            st.session_state['scaler'] = model_data['scaler']
            st.session_state['feature_columns'] = model_data['feature_columns']
            st.success("✅ Model loaded successfully!")
    
    if st.session_state['trained_model'] is not None:
        st.success("✅ Model is ready for predictions!")
        
        st.subheader("Enter Student Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            attendance = st.slider("Attendance (%)", 0, 100, 75)
            marks = st.slider("Marks (%)", 0, 100, 70)
        
        with col2:
            backlogs = st.number_input("Number of Backlogs", 0, 20, 0)
            internal_performance = st.slider("Internal Performance (%)", 0, 100, 75)
        
        if st.button("🔮 Predict Dropout Risk", type="primary"):
            # Prepare input
            input_data = pd.DataFrame({
                'attendance': [attendance],
                'marks': [marks],
                'backlogs': [backlogs],
                'internal_performance': [internal_performance]
            })
            
            # Scale and predict
            input_scaled = st.session_state['scaler'].transform(input_data)
            prediction = st.session_state['trained_model'].predict(input_scaled)[0]
            prediction_proba = st.session_state['trained_model'].predict_proba(input_scaled)[0]
            
            # Display results
            st.subheader("📊 Prediction Results")
            
            if prediction == 1:
                st.error("⚠️ HIGH RISK: Student is likely to drop out")
                risk_level = "HIGH RISK"
                color = "red"
            else:
                st.success("✅ LOW RISK: Student is likely to continue")
                risk_level = "LOW RISK"
                color = "green"
            
            # Probability gauge
            dropout_prob = prediction_proba[1] * 100
            
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = dropout_prob,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Dropout Probability"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': color},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgreen"},
                        {'range': [30, 70], 'color': "yellow"},
                        {'range': [70, 100], 'color': "lightcoral"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            
            st.plotly_chart(fig)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Risk Level", risk_level)
                st.metric("Dropout Probability", f"{dropout_prob:.1f}%")
            with col2:
                st.metric("Continue Probability", f"{prediction_proba[0]*100:.1f}%")
            
            # Risk factors analysis
            st.subheader("🎯 Risk Factors Analysis")
            
            factors = []
            if attendance < 75:
                factors.append(f"⚠️ Low attendance: {attendance}% (target: ≥75%)")
            if marks < 60:
                factors.append(f"⚠️ Low marks: {marks}% (target: ≥60%)")
            if backlogs > 2:
                factors.append(f"⚠️ High backlogs: {backlogs} (target: ≤2)")
            if internal_performance < 70:
                factors.append(f"⚠️ Low internal performance: {internal_performance}% (target: ≥70%)")
            
            if factors:
                st.warning("**Areas of Concern:**")
                for factor in factors:
                    st.write(factor)
            else:
                st.success("✅ All parameters are within acceptable range!")
            
            # Recommendations
            st.subheader("💡 Recommendations")
            if prediction == 1:
                st.write("""
                - Schedule immediate counseling session
                - Provide academic support and tutoring
                - Monitor attendance closely
                - Assign a mentor for guidance
                - Offer remedial classes for backlogs
                """)
            else:
                st.write("""
                - Continue regular monitoring
                - Encourage participation in extra-curricular activities
                - Maintain current support systems
                """)

# ============= PAGE 3: BATCH PREDICTIONS =============
else:
    st.header("📈 Batch Predictions")
    
    if st.session_state['trained_model'] is None:
        st.warning("⚠️ No model trained yet. Please train a model first.")
    else:
        st.info("Upload a CSV file with student data to predict dropout risk for multiple students")
        
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'], key="batch")
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.write("**Data Preview:**")
            st.dataframe(df.head(10))
            
            if st.button("🔮 Generate Predictions", type="primary"):
                with st.spinner("Generating predictions..."):
                    # Prepare data
                    X = df[st.session_state['feature_columns']]
                    X_scaled = st.session_state['scaler'].transform(X)
                    
                    # Predict
                    predictions = st.session_state['trained_model'].predict(X_scaled)
                    probabilities = st.session_state['trained_model'].predict_proba(X_scaled)[:, 1]
                    
                    # Add predictions to dataframe
                    df['dropout_prediction'] = predictions
                    df['dropout_probability'] = probabilities
                    df['risk_level'] = df['dropout_probability'].apply(
                        lambda x: 'HIGH' if x > 0.7 else ('MEDIUM' if x > 0.3 else 'LOW')
                    )
                    
                    st.success("✅ Predictions generated!")
                    
                    # Summary statistics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        high_risk = (df['risk_level'] == 'HIGH').sum()
                        st.metric("High Risk Students", high_risk)
                    with col2:
                        medium_risk = (df['risk_level'] == 'MEDIUM').sum()
                        st.metric("Medium Risk Students", medium_risk)
                    with col3:
                        low_risk = (df['risk_level'] == 'LOW').sum()
                        st.metric("Low Risk Students", low_risk)
                    
                    # Results table
                    st.subheader("📊 Prediction Results")
                    st.dataframe(df)
                    
                    # Visualization
                    fig = px.pie(df, names='risk_level', title='Risk Level Distribution',
                                color='risk_level',
                                color_discrete_map={'HIGH': 'red', 'MEDIUM': 'orange', 'LOW': 'green'})
                    st.plotly_chart(fig)
                    
                    # Download results
                    csv_buffer = io.StringIO()
                    df.to_csv(csv_buffer, index=False)
                    st.download_button(
                        "⬇️ Download Predictions",
                        csv_buffer.getvalue(),
                        "dropout_predictions.csv",
                        "text/csv"
                    )

# Sidebar info
st.sidebar.markdown("---")
st.sidebar.info("""
**About:**
This system predicts student dropout risk based on:
- Attendance percentage
- Academic marks
- Number of backlogs
- Internal performance

**Model Status:**
""")

if st.session_state['trained_model'] is not None:
    st.sidebar.success("✅ Model Loaded")
else:
    st.sidebar.warning("⚠️ No Model Loaded")
