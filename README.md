## Authors

Developed collaboratively by:

- [Saleh Shajrawi](https://github.com/saleh-shajrawi)
- [Mohammad Al Sharu](https://github.com/mohamad-alsharu)



# StayWise | Hotel Booking Cancellation Prediction

StayWise estimates whether a guest will cancel a hotel reservation. Enter booking details in a local web app, get a cancellation risk estimate, and compare five classifiers with a soft voting ensemble.

**[Run the app](#quick-start) · [Compare models](#results) · [Reproduce the experiment](#reproduce-the-experiment)**

## Quick start

The repository includes the trained model and the original booking data. You can run the app without retraining. Use Python 3.12 and the package versions below to match the environment that saved the model.

```bash
git clone https://github.com/saleh-shajrawi/ML_hotel_project.git
cd ML_hotel_project
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 scikit-learn==1.10.0 joblib==1.6.0
.\.venv\Scripts\python.exe StayWise/app.py
```

**Linux, macOS or WSL**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 scikit-learn==1.10.0 joblib==1.6.0
python StayWise/app.py
```

Open [StayWise](http://127.0.0.1:8501) and keep the terminal running. Press **Ctrl+C** to stop the server. Opening the HTML file directly shows a preview with an illustrative result.

> Only load a trusted copy of the Joblib model. Keep the original CSV alongside it because the app reconstructs preprocessing statistics when it starts.

## Try a prediction

1. Open **Predict** and keep the default booking details.
2. Select **Predict cancellation**. The included model returned **70.8%** for this example.
3. Change **Previous cancellations** from 2 to 0 and predict again. With all other fields unchanged, the estimate dropped to **57.6%**.

This example shows how the model responds to a change in one input. It does not establish a causal effect.

**More booking details** reveals seven additional fields, including country, agent ID and booking history. The app labels estimates below 30% as low risk, 30% to under 70% as medium risk, and 70% or above as high risk. These display thresholds are illustrative. Probability calibration has not been evaluated.

## Results

The positive class is a canceled booking (`is_canceled = 1`). The training notebook selected the multilayer perceptron (MLP) by cross-validation F1. The web app uses a separate soft voting ensemble that averages the five classifiers' predicted probabilities with equal weights.

### Held-out test set

| Model | Accuracy | Precision | Recall | F1 |
|:--|--:|--:|--:|--:|
| MLP | 82.76% | 69.71% | **66.06%** | **67.84%** |
| Soft Voting | **83.31%** | **75.47%** | 58.31% | 65.79% |

Of the **17,446** test bookings, **4,802** were canceled. Soft Voting correctly flagged **2,800** cancellations, missed **2,002**, and raised **910** false alarms. Its higher precision means a larger share of its alerts were correct. The MLP caught a larger share of actual cancellations.

### Training set

Three-fold stratified cross-validation on **69,783** training bookings produced the following out-of-fold scores.

| Classifier | Accuracy | Precision | Recall | F1 |
|:--|--:|--:|--:|--:|
| Logistic Regression | 79.02% | 66.82% | 47.21% | 55.33% |
| K-Nearest Neighbors | 79.61% | 64.36% | 58.05% | 61.04% |
| Decision Tree | 81.97% | 70.05% | 60.25% | 64.78% |
| Random Forest | 80.17% | **79.23%** | 37.90% | 51.27% |
| MLP | **82.48%** | 70.56% | **62.39%** | **66.22%** |

## Data and preprocessing

The [original CSV](StayWise/hotel_bookings.csv) contains 119,390 reservations. Cleaning removes duplicate rows, negative daily rates and bookings with no guests. The remaining **87,229** records are split into 80% training and 20% testing with stratification and a random seed of 42.

- **Missing values.** Missing children and agent IDs are set to zero. Missing countries use the most frequent country in the training data.
- **Outliers.** For lead time, nightly rate and stay lengths, values more than three standard deviations from the training mean are replaced with the median of the inliers.
- **Feature selection.** After categorical encoding and MinMax scaling, mutual information ranks the candidate features. The top 15 are retained. Reservation status and status date are excluded to avoid revealing the outcome.
- **Model inputs.** One-hot encoding six categorical fields expands the 15 booking fields to **520 columns**. The app aligns every prediction with the saved training column order.

## Reproduce the experiment

Use the same Python environment as the app. Install the notebook dependencies with `python -m pip install matplotlib==3.11.2 ipykernel==7.4.0` using that environment's interpreter. In VS Code, select the environment as the notebook kernel and run both notebooks with `src/` as the working directory.

1. Open [prep_corrected.ipynb](src/prep_corrected.ipynb). In the data-loading cell, replace the machine-specific path with `path = Path("../StayWise/hotel_bookings.csv")`. Run all cells to generate [hotel_selected_features.csv](src/hotel_selected_features.csv).
2. Open [ML_train_test_MLP.ipynb](src/ML_train_test_MLP.ipynb). Run the cells in order to compare classifiers, evaluate the selected model, train the ensemble and export `src/staywise.joblib`. To reproduce only the modeling stage, start here with the included selected-feature CSV.
3. To deploy a retrained ensemble locally, back up the existing model, copy the new export to `StayWise/staywise.joblib` and restart the app. Keep the matching raw CSV and preprocessing logic together. The **Model comparison** page shows saved notebook scores and requires a manual update after retraining.

## Evaluation limits

Preprocessing and feature selection are fitted on the training split before cross-validation. This can make the internal comparison optimistic. A stricter experiment would repeat those steps inside each fold. The held-out results use a random split, so performance on future bookings or at new hotels remains untested.
