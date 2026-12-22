# AI-Based Machine Breakdown Prediction — Prototype

A beginner-friendly Streamlit demonstration for the TECH TITANS college project.

## Included files
- `app.py` — interactive dashboard and Random Forest demo
- `sample_machine_data.csv` — synthetic example records
- `requirements.txt` — Python packages

## Run on Windows (VS Code)

1. Extract the ZIP file.
2. Open the extracted `machine_breakdown_prototype` folder in VS Code.
3. Open Terminal → New Terminal.
4. Create a virtual environment (recommended):

   ```bash
   python -m venv .venv
   ```

5. Activate it:

   ```bash
   .venv\Scripts\activate
   ```

6. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

7. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

8. The dashboard should open in your browser. If it does not, copy the local URL printed in the terminal into Chrome.

## Important project notes
- The CSV is synthetic demonstration data, not data from a real mine or factory.
- The target column `breakdown_within_7_days` is a simulated label generated for this prototype.
- Risk percentages and evaluation metrics are only for demonstrating the end-to-end workflow.
- Do not use this prototype to operate, inspect, repair, or make safety decisions about real equipment.
- For a genuine project evaluation, obtain authorised real maintenance/sensor records, define the prediction window with an industrial supervisor, document data quality, prevent data leakage, and test on later time periods or unseen machines.

## Input columns
`machine_type`, `operating_hours`, `days_since_last_service`, `past_breakdowns`,
`avg_temperature_c`, `avg_vibration_mm_s`, `avg_pressure_psi`,
`repair_duration_hours`

## Target
`breakdown_within_7_days` (0 = no recorded simulated breakdown in the next 7 days; 1 = simulated breakdown).
