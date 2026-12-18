StayWise | Local hotel booking predictor

Open StayWise.html for a preview. The 75% example is illustrative.
For live predictions use the Python environment that trained your model.

1. Extract the StayWise folder inside ML_hotel_project.
2. In the training notebook, after softVotingEn.fit has finished, run

import joblib
joblib.dump((softVotingEn, X_train.columns.tolist()), "staywise.joblib", compress=3)

3. Put staywise.joblib and the original hotel_bookings.csv in the project
   folder or inside StayWise. Only load your own trusted joblib file.
4. From the project terminal with your virtual environment active run

python StayWise/app.py

The local page opens at http://127.0.0.1:8501. Ctrl+C stops the server.
The script recreates the training split and preprocessing from the original
CSV at startup. It does not retrain the classifiers. Use the original row
order and same package versions. If preprocessing changes update app.py.
Comparison tables are snapshots of ML_train_test_MLP(3).ipynb.
Risk bands are display choices, not calibrated decision thresholds.
