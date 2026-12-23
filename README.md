# Housing Price Prediction

## Project Overview
This project predicts house prices using Machine Learning and Python. It uses the California Housing dataset and a Linear Regression model to estimate median house values based on different housing features.

## Technologies Used
- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Dataset
The project uses the California Housing dataset from Scikit-learn.

- Total Records: 20,640
- Total Columns: 9
- Target Variable: `MedHouseVal`

**Note:** The target variable is measured in units of $100,000.

## Machine Learning Model
A Linear Regression model is used with a StandardScaler preprocessing pipeline.

The dataset is divided into:
- 80% Training Data
- 20% Testing Data

## Model Performance

| Metric | Result |
|---|---:|
| MAE | 0.5332 |
| MSE | 0.5559 |
| RMSE | 0.7456 |
| R² Score | 0.5758 |

## Project Features
- Dataset preparation and cleaning
- Exploratory data analysis
- Correlation heatmap
- Linear Regression model training
- Model evaluation
- Actual vs. Predicted visualization
- Residual distribution visualization
- Interactive Streamlit web application
- House price prediction using user inputs

## Project Structure

```text
Housing-Price-Prediction/
│
├── app.py
├── prepare_data.py
├── train_model.py
├── housing.csv
├── house_price_model.pkl
├── actual_vs_predicted.png
├── correlation_heatmap.png
├── residual_distribution.png
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/MuhammadSabeel394/Housing-Price-Prediction.git
```

Open the project folder:

```bash
cd Housing-Price-Prediction
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib
```

## Run the Project

To prepare the dataset:

```bash
python prepare_data.py
```

To train the model:

```bash
python train_model.py
```

To launch the web application:

```bash
streamlit run app.py
```

## Author

**GitHub:** [MuhammadSabeel394](https://github.com/MuhammadSabeel394)

## deploy link -->  https://housing-price-predictiongit-2lyyuvhor5pcqdcaj9lfgq.streamlit.app/?utm_source=chatgpt.com

## License

This project is created for educational purposes.
