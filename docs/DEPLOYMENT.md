# Local and cloud dashboard deployment

## Local

The complete project ZIP includes the prepared CSVs, selected model bundles and reports. From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

## GitHub / Streamlit Community Cloud

The source repository's `.gitignore` excludes the original Hillstrom dataset, processed customer rows, fitted model binaries and generated outputs. A fresh GitHub checkout therefore cannot run the dashboard immediately. First rebuild the artifacts from a locally held `raw_data/hillstrom.csv` with `python run_project.py`.

For Streamlit Community Cloud, choose `dashboard/app.py` as the main file. A separate deployment bundle or secure artifact store is required for the processed data and model artifacts; do not upload raw customer rows or large generated files to a public repository merely to make the dashboard start.

## Important

This project is a historical experiment analysis. Do not use the simulator to automatically send campaigns. Any customer targeting policy should first be tested prospectively using a new randomized experiment and a real contact-cost / margin model.
