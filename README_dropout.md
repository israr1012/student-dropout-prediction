# 🎓 Student Dropout Prediction System

A comprehensive machine learning application that predicts student dropout risk based on attendance, marks, backlogs, and internal performance.

## Features

### 📊 Train Model
- **Upload Custom Data**: Train on your own student dataset
- **Generate Sample Data**: Create synthetic data for testing (500 students)
- **Multiple Algorithms**: Choose from Random Forest, Gradient Boosting, or Logistic Regression
- **Model Evaluation**: View accuracy, confusion matrix, and classification report
- **Feature Importance**: Understand which factors matter most
- **Save/Load Models**: Download trained models for later use

### 🔮 Predict Dropout
- **Single Student Prediction**: Enter individual student details
- **Risk Assessment**: Visual gauge showing dropout probability
- **Risk Factors Analysis**: Identifies specific areas of concern
- **Recommendations**: Get actionable suggestions based on risk level
- **Real-time Prediction**: Instant results with probability scores

### 📈 Batch Predictions
- **Bulk Processing**: Upload CSV with multiple students
- **Risk Classification**: Automatically categorizes as HIGH/MEDIUM/LOW risk
- **Summary Statistics**: Overview of risk distribution
- **Visual Analytics**: Pie charts and data tables
- **Export Results**: Download predictions as CSV

## Installation

1. Install Python 3.8 or higher

2. Install dependencies:
```bash
pip install -r requirements_dropout.txt
```

## Usage

1. Run the application:
```bash
streamlit run dropout_prediction_system.py
```

2. The app will open in your browser at `http://localhost:8501`

3. **Train a Model:**
   - Go to "Train Model" page
   - Either upload your CSV or generate sample data
   - Select algorithm and click "Train Model"
   - Download the trained model if needed

4. **Make Predictions:**
   - Go to "Predict Dropout" page
   - Enter student details (attendance, marks, backlogs, internal performance)
   - Click "Predict Dropout Risk"
   - View risk level, probability, and recommendations

5. **Batch Predictions:**
   - Go to "Batch Predictions" page
   - Upload CSV with multiple students
   - Generate predictions for all students
   - Download results

## Dataset Format

### Training Data (CSV)
Required columns:
```csv
student_id,attendance,marks,backlogs,internal_performance,dropout
1,85,75,0,80,0
2,45,40,3,50,1
3,90,85,0,88,0
```

- `attendance`: Percentage (0-100)
- `marks`: Percentage (0-100)
- `backlogs`: Number of pending subjects (integer)
- `internal_performance`: Percentage (0-100)
- `dropout`: 0 = No dropout, 1 = Dropout

### Prediction Data (CSV)
For batch predictions, same format without the `dropout` column:
```csv
student_id,attendance,marks,backlogs,internal_performance
101,70,65,1,72
102,50,45,4,55
```

## Risk Levels

- **LOW RISK** (0-30%): Student is performing well
- **MEDIUM RISK** (30-70%): Monitor student closely
- **HIGH RISK** (70-100%): Immediate intervention needed

## Key Metrics

**Attendance**: < 75% is concerning
**Marks**: < 60% requires attention
**Backlogs**: > 2 indicates struggle
**Internal Performance**: < 70% needs support

## Technologies

- **Streamlit**: Web interface
- **Scikit-learn**: ML algorithms
- **Pandas**: Data processing
- **Plotly**: Interactive visualizations
- **NumPy**: Numerical computations

## Model Algorithms

1. **Random Forest**: Ensemble of decision trees, good for feature importance
2. **Gradient Boosting**: Sequential tree building, high accuracy
3. **Logistic Regression**: Fast and interpretable baseline

## Example Workflow

1. Generate sample data with 500 students
2. Train a Random Forest model (achieves ~85-90% accuracy)
3. Predict risk for a new student:
   - Attendance: 60%
   - Marks: 55%
   - Backlogs: 3
   - Internal: 62%
   - Result: HIGH RISK (75% dropout probability)
4. Upload batch file with 50 students
5. Download predictions and take action

## License

MIT License
