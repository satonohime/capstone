import subprocess
import sys
import streamlit as st
import os

def run_external_script(script_path: str):
  # Absolute paths avoid directory navigation bugs
  abs_script_path = os.path.abspath(script_path)
  script_dir = os.path.dirname(abs_script_path)

  try:
    # Use sys.executable to run using the current active Python virtual environment
    result = subprocess.run(
        [sys.executable, abs_script_path],
        cwd=script_dir,  # Sets working directory for target script
        capture_output=True,  # Captures stdout and stderr
        text=True,  # Decodes output as string
        check=True,  # Raises CalledProcessError if script fails
    )

    st.success(f"Successfully executed `{os.path.basename(script_path)}`!")

    # Optionally display standard output from the script
    if result.stdout:
      with st.expander("View Script Output (stdout)"):
        st.code(result.stdout)

  except subprocess.CalledProcessError as e:
    st.error(f"Script failed with exit code {e.returncode}")
    st.code(e.stderr, language="text")

@st.fragment
def render(db):
    st.header("Operations")
    if st.button("Train Model"):
        run_external_script(f'{os.getenv("ML_TRAINING_DIR")}/baseline_training.py')
    if st.button("Update Warehouse"):
        run_external_script('./modules/training/update_warehouse.py')
