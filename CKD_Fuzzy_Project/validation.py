import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

def run_batch_validation(df_clean, ckd_simulation, map_score_to_stage):
    """Tests the FLS against the entire cleaned dataset and returns the validated DataFrame."""
    predictions = []

    print("\nStarting FLS batch validation...")
    for index, row in df_clean.iterrows():
        ckd_simulation.input['eGFR'] = row['eGFR']
        ckd_simulation.input['Blood_Pressure'] = row['Blood_Pressure']
        ckd_simulation.input['Albuminuria'] = row['Albuminuria']

        try:
            ckd_simulation.compute()
            risk_score = ckd_simulation.output['CKD_Risk_Score']
            predicted_stage = map_score_to_stage(risk_score)
            predictions.append(predicted_stage)
        except:
            predictions.append(np.nan)

    df_clean.loc[:, 'predicted_stage_fuzzy'] = predictions
    validation_df = df_clean.dropna(subset=['predicted_stage_fuzzy']).copy()
    
    # Calculate FLS Accuracy
    correct_predictions = (validation_df['predicted_stage_fuzzy'] == validation_df['kdigo_stage_target']).sum()
    total_tested = validation_df['predicted_stage_fuzzy'].count()
    accuracy = correct_predictions / total_tested
    
    print(f"\n--- FLS Validation Results ---")
    print(f"Total Patients Tested: {total_tested}")
    print(f"Fuzzy System Accuracy: {accuracy * 100:.2f}%")
    
    return validation_df, accuracy

def analyze_performance(validation_df):
    """Generates Confusion Matrix and Classification Report for FLS."""
    y_true = validation_df['kdigo_stage_target'].astype(int)
    y_pred = validation_df['predicted_stage_fuzzy'].astype(int)
    labels = sorted(y_true.unique())

    # --- Classification Report ---
    print("\n--- Detailed Classification Report (FLS) ---")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    # --- Confusion Matrix Visualization ---
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=[f'Pred Stage {l}' for l in labels], 
                yticklabels=[f'True Stage {l}' for l in labels])
    plt.xlabel('Predicted Stage')
    plt.ylabel('True Stage')
    plt.title('Fuzzy System CKD Stage Confusion Matrix')
    plt.show()

def compare_crisp_model(validation_df):
    """Trains a Decision Tree on the same data for performance comparison."""
    
    crisp_features = validation_df[['eGFR', 'Blood_Pressure', 'Albuminuria']]
    crisp_target = validation_df['kdigo_stage_target']

    X_train, X_test, y_train, y_test = train_test_split(crisp_features, crisp_target, 
                                                        test_size=0.3, random_state=42)

    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)

    y_pred_crisp = dt_model.predict(X_test)
    crisp_accuracy = accuracy_score(y_test, y_pred_crisp)
    
    return crisp_accuracy