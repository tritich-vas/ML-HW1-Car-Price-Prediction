from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import predict_prices


class AppTests(unittest.TestCase):
    def start_app(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_form_prediction_and_power_change(self):
        app = self.start_app()
        next(button for button in app.button if button.label == "Рассчитать цену").click().run()
        self.assertEqual(len(app.exception), 0)
        initial_price = app.session_state["single_result"][0]
        car = pd.DataFrame([{
            "year": 2014, "km_driven": 70000, "fuel": "Diesel", "seller_type": "Individual",
            "transmission": "Manual", "owner": "First Owner", "mileage": 19.37,
            "engine": 1248, "max_power": 81.86, "seats": 5
        }])
        self.assertAlmostEqual(initial_price, predict_prices(car)[0], places=6)
        next(widget for widget in app.number_input if widget.label == "Мощность, л. с.").set_value(120.0)
        next(button for button in app.button if button.label == "Рассчитать цену").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertGreater(app.session_state["single_result"][0], initial_price)

    def test_sample_csv_predictions(self):
        app = self.start_app()
        app.button(key="sample_csv").click().run()
        self.assertEqual(len(app.exception), 0)
        result = app.session_state["csv_result"]
        self.assertEqual(len(result), 3)
        expected = predict_prices(pd.read_csv(ROOT / "example_cars.csv"))
        np.testing.assert_allclose(result["predicted_price"], expected)
        self.assertFalse(app.session_state["csv_unknown"])

    def test_all_model_coefficients_can_be_shown(self):
        app = self.start_app()
        app.slider[0].set_value(23).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.slider[0].value, 23)


if __name__ == "__main__":
    unittest.main()
