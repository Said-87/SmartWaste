from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_pages():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=120)
    app.run()
    assert not app.exception and not app.error
    assert not app.camera_input
    app.session_state["prediction_mode"] = "Capture image"
    app.run()
    assert not app.exception and len(app.camera_input) == 1
    app.session_state["prediction_mode"] = "Live webcam"
    app.run()
    assert not app.exception and not app.error
    assert not app.camera_input
    assert any("Start camera" in message.value for message in app.info)
    for page in ("Dataset", "Performance"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception and not app.error
        assert app.title[0].value == page

