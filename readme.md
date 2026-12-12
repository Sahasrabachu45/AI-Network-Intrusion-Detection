
# AI-Based Network Intrusion Detection System

## Project Overview
An AI-based Network Intrusion Detection System that analyzes network traffic records and identifies normal and malicious activities using Machine Learning.

The application uses a trained Random Forest classifier and a Flask web dashboard to detect different types of network attacks from uploaded CSV files.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- Matplotlib
- Seaborn
- Chart.js
- HTML
- CSS

## Dataset
CIC-IDS2017 Dataset.

The dataset contains normal network traffic and different attack categories.

## Machine Learning Algorithms
- Decision Tree Classifier
- Random Forest Classifier

## Features
- Upload network traffic CSV files.
- Detect normal and malicious traffic.
- Identify different attack categories.
- Display traffic statistics.
- Visualize predictions using pie and bar charts.
- View prediction results.
- Download prediction results as CSV.

## Installation

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
python app.py
```

5. Open in your browser:

http://127.0.0.1:5000

## Note
The application analyzes uploaded network traffic CSV files. It does not currently perform live network monitoring.

The uploaded CSV must contain the required network traffic features used during model training.
