from data_prep import load_and_clean_data
from fuzzy_system import define_fuzzy_system, map_score_to_stage
from validation import run_batch_validation, analyze_performance, compare_crisp_model

def run_interactive_assessment(ckd_simulation):
    """Allows a user to input data for a single patient assessment."""
    print("\n" + "="*40)
    print("  INTERACTIVE CKD RISK ASSESSMENT (FLS)  ")
    print("="*40)
    try:
        user_eGFR = float(input("Enter Estimated GFR (e.g., 65): "))
        user_BP = float(input("Enter Blood Pressure (Systolic, e.g., 135): "))
        user_Alb = float(input("Enter Albuminuria Score (0 to 5, e.g., 2): "))

        # Input into Fuzzy System
        ckd_simulation.input['eGFR'] = user_eGFR
        ckd_simulation.input['Blood_Pressure'] = user_BP
        ckd_simulation.input['Albuminuria'] = user_Alb

        # Compute and Defuzzify
        ckd_simulation.compute()
        predicted_risk_score = ckd_simulation.output['CKD_Risk_Score']
        predicted_stage = map_score_to_stage(predicted_risk_score)

        # Output Results
        print("\n--- Assessment Results ---")
        print(f"Predicted CKD Risk Score (0-100): {predicted_risk_score:.2f}")
        print(f"Predicted CKD Stage: Stage {predicted_stage}")

    except ValueError:
        print("\nInvalid input. Please ensure all values are numerical.")
    except:
        print("\nAssessment failed. Inputs led to no active fuzzy rules or are out of universe.")
    print("="*40)


def main():
    # 1. Data Preparation
    df_clean = load_and_clean_data()
    if df_clean is None:
        return

    # 2. Fuzzy System Definition
    ckd_simulation = define_fuzzy_system(df_clean)
    print("Fuzzy Logic System defined successfully.")

    # 3. Batch Validation and Analysis
    validation_df, fls_accuracy = run_batch_validation(df_clean, ckd_simulation, map_score_to_stage)
    analyze_performance(validation_df)

    # 4. Crisp Model Comparison
    crisp_accuracy = compare_crisp_model(validation_df)
    
    print("\n--- Final Comparison ---")
    print(f"Fuzzy System Accuracy (on full dataset): {fls_accuracy:.4f}")
    print(f"Crisp Decision Tree Accuracy (on 30% test set): {crisp_accuracy:.4f}")
    print("\nInterpretation: Crisp model is high because the data is highly separable. FLS needs optimization.")

    # 5. Interactive Test
    run_interactive_assessment(ckd_simulation)


if __name__ == '__main__':
    main()