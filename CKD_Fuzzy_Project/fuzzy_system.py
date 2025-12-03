import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

def map_score_to_stage(score):
    """Maps the continuous CKD Risk Score (0-100) to a discrete Predicted Stage (1-5)."""
    if score <= 20: return 1
    elif score <= 40: return 2
    elif score <= 60: return 3
    elif score <= 85: return 4
    else: return 5

def define_fuzzy_system(df_clean):
    """Defines the Antecedents, Consequents, MFs, and Fuzzy Rules for the CKD FLS."""
    
    # Use data statistics to define universe ranges
    gfr_max = df_clean['eGFR'].max() if not df_clean.empty else 150
    bp_max = df_clean['Blood_Pressure'].max() if not df_clean.empty else 200

    # --- Define Universes of Discourse ---
    gfr_range = np.arange(0, gfr_max + 10, 1) 
    bp_range = np.arange(0, bp_max + 10, 1)
    albuminuria_range = np.arange(0, 5.1, 0.1) 
    risk_range = np.arange(0, 101, 1)

    # --- Antecedents (Inputs) ---
    gfr = ctrl.Antecedent(gfr_range, 'eGFR')
    bp = ctrl.Antecedent(bp_range, 'Blood_Pressure')
    albuminuria = ctrl.Antecedent(albuminuria_range, 'Albuminuria')

    # --- Consequent (Output) ---
    risk_score = ctrl.Consequent(risk_range, 'CKD_Risk_Score')

    # --- Membership Functions (MFs) ---
    # GFR (CKD Stages) - Anchored around KDIGO cutoffs (90, 60, 30, 15)
    gfr['Normal'] = fuzz.trimf(gfr_range, [80, 100, 120])
    gfr['Stage2'] = fuzz.trimf(gfr_range, [50, 75, 95]) 
    gfr['Stage3'] = fuzz.trimf(gfr_range, [20, 45, 65]) 
    gfr['Stage4_5'] = fuzz.trimf(gfr_range, [0, 15, 30])

    # Blood Pressure
    bp['Optimal'] = fuzz.trimf(bp_range, [90, 120, 130])
    bp['High'] = fuzz.trimf(bp_range, [120, 150, 180])

    # Albuminuria (0-5 Nominal Scale)
    albuminuria['Trace'] = fuzz.trimf(albuminuria_range, [0, 0, 1.5])
    albuminuria['Moderate'] = fuzz.trimf(albuminuria_range, [1, 2.5, 4])
    albuminuria['Severe'] = fuzz.trimf(albuminuria_range, [3, 5, 5])

    # CKD Risk Score (Mapping to Stage Risk)
    risk_score['Low'] = fuzz.trimf(risk_range, [0, 15, 30])
    risk_score['Medium'] = fuzz.trimf(risk_range, [20, 45, 60])
    risk_score['High'] = fuzz.trimf(risk_range, [50, 75, 90])
    risk_score['Critical'] = fuzz.trimf(risk_range, [80, 95, 100])


    # --- Fuzzy Rule Base (Expert Rules) ---
    rules = []
    rules.append(ctrl.Rule(gfr['Normal'], risk_score['Low']))
    rules.append(ctrl.Rule(gfr['Stage2'] & albuminuria['Trace'] & bp['Optimal'], risk_score['Low']))
    rules.append(ctrl.Rule(gfr['Stage2'] & albuminuria['Trace'] & bp['High'], risk_score['Medium']))
    rules.append(ctrl.Rule(gfr['Normal'] & albuminuria['Severe'], risk_score['Medium']))
    rules.append(ctrl.Rule(gfr['Stage2'] & albuminuria['Moderate'], risk_score['Medium']))
    rules.append(ctrl.Rule(gfr['Stage3'] & albuminuria['Trace'] & bp['Optimal'], risk_score['Medium']))
    rules.append(ctrl.Rule(gfr['Stage3'] & albuminuria['Moderate'] & bp['Optimal'], risk_score['High']))
    rules.append(ctrl.Rule(gfr['Stage3'] & albuminuria['Moderate'] & bp['High'], risk_score['High']))
    rules.append(ctrl.Rule(gfr['Stage3'] & albuminuria['Severe'], risk_score['Critical']))
    rules.append(ctrl.Rule(gfr['Stage2'] & albuminuria['Severe'] & bp['High'], risk_score['High']))
    rules.append(ctrl.Rule(gfr['Stage4_5'], risk_score['Critical']))
    rules.append(ctrl.Rule(gfr['Stage3'] & bp['Optimal'] & albuminuria['Trace'], risk_score['Medium']))

    # Create the control system
    ckd_ctrl = ctrl.ControlSystem(rules)
    ckd_simulation = ctrl.ControlSystemSimulation(ckd_ctrl)
    
    return ckd_simulation