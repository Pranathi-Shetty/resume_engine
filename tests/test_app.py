"""
Resume Engine — Phase 10 Streamlit App Smoke Test
================================================
Uses Streamlit's built-in `AppTest` harness to verify `app/streamlit_app.py`
boots, renders cleanly without exceptions, and executes a sample prediction.
"""

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def test_streamlit_app_boots_and_runs_prediction():
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run(timeout=30)
    assert not at.exception

    # Fill resume and JD text areas and click primary button
    assert len(at.text_area) >= 2
    at.text_area[0].set_value(
        "Summary\nSenior ML Engineer with 5 years experience.\n"
        "Experience\nJan 2020 - Dec 2024: Python, scikit-learn, PyTorch, FastAPI on AWS."
    )
    at.text_area[1].set_value(
        "ML Engineer\nMandatory: Python, scikit-learn, TensorFlow, FastAPI, 3+ years experience."
    )
    # Click "Analyze candidate suitability"
    analyze_btns = [b for b in at.button if "Analyze" in b.label]
    assert len(analyze_btns) == 1
    analyze_btns[0].click().run()

    assert not at.exception
    assert len(at.metric) >= 4
    assert len(at.dataframe) >= 1
    df = at.dataframe[0].value
    assert "related_skill_found" in df.columns
    tf_rows = df[df["requirement"] == "TensorFlow"]
    assert len(tf_rows) == 1
    assert tf_rows.iloc[0]["related_skill_found"] == "PyTorch"
