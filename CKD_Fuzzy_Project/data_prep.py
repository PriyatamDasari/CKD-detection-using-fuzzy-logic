import pandas as pd
import numpy as np

def load_and_clean_data(file_path='kidney_disease.csv'):
    """Loads, cleans, calculates eGFR, and creates the KDIGO staging target."""
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: '{file_path}' not found. Ensure it is in the project folder.")
        return None

    # 1. Rename and Initial Clean-up
    df = df.rename(columns={'bp': 'Blood_Pressure', 'al': 'Albuminuria', 
                            'sc': 'Serum_Creatinine', 'age': 'Age', 'classification': 'Target'})
    df = df.replace('?', np.nan)
    
    cols_to_convert = ['Age', 'Blood_Pressure', 'Albuminuria', 'Serum_Creatinine']
    for col in cols_to_convert:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows with missing core data
    df_clean = df.dropna(subset=cols_to_convert + ['Target']).copy()
    
    # 2. Calculate eGFR (Simplified CKD-EPI)
    # Formula: eGFR ≈ 186 * (Serum Creatinine)^-1.154 * (Age)^-0.203
    df_clean.loc[:, 'eGFR'] = 186 * (df_clean['Serum_Creatinine'] ** -1.154) * (df_clean['Age'] ** -0.203)

    # 3. Define Target Validation Stage (KDIGO)
    def calculate_kdigo_stage(row):
        gfr = row['eGFR']
        # Simplified KDIGO staging logic based on GFR thresholds
        if gfr >= 90: return 1
        elif gfr >= 60: return 2
        elif gfr >= 45: return 3
        elif gfr >= 30: return 4
        else: return 5

    df_clean.loc[:, 'kdigo_stage_target'] = df_clean.apply(calculate_kdigo_stage, axis=1)

    print("Data preparation complete. Total clean records:", len(df_clean))
    return df_clean

if __name__ == '__main__':
    # Test function when run standalone
    clean_df = load_and_clean_data()
    if clean_df is not None:
        print("\nCleaned Data Head:")
        print(clean_df[['eGFR', 'Albuminuria', 'kdigo_stage_target']].head())