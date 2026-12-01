import os
import unittest

import pandas as pd

from src import config as C
from src.data_gen import generate
from src.kpis import attrition_rate, by_department, retention_rate, risk_for_probability
from src.preprocess import split_xy


class DataAndKpiTests(unittest.TestCase):
    def setUp(self):
        self.df = generate(400, seed=1)

    def test_schema_and_features(self):
        X, y = split_xy(self.df)
        self.assertEqual(list(X.columns), C.FEATURES)
        self.assertEqual(len(X), len(y))
        self.assertTrue(set(y.unique()) <= {0, 1})

    def test_rates_sum_to_one(self):
        self.assertAlmostEqual(attrition_rate(self.df) + retention_rate(self.df), 1.0)

    def test_department_table(self):
        t = by_department(self.df)
        self.assertEqual(t["headcount"].sum(), len(self.df))

    def test_risk_buckets(self):
        self.assertEqual(risk_for_probability(0.1), "Low")
        self.assertEqual(risk_for_probability(0.45), "Medium")
        self.assertEqual(risk_for_probability(0.9), "High")


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not C.MODEL_PATH.exists():
            from src.train import run_training
            run_training(verbose=False)
        os.environ.pop("API_KEY", None)
        from api.app import app
        cls.client = app.test_client()
        X, _ = split_xy(generate(50, seed=3))
        cls.record = X.iloc[0].to_dict()
        cls.record = {k: (v.item() if hasattr(v, "item") else v) for k, v in cls.record.items()}

    def test_health(self):
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_predict_ok(self):
        r = self.client.post("/predict", json=self.record)
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertTrue(0 <= body["attrition_probability"] <= 1)
        self.assertIn(body["risk_category"], C.RISK_LABELS)

    def test_predict_missing_field_is_400(self):
        bad = dict(self.record); bad.pop("Age")
        self.assertEqual(self.client.post("/predict", json=bad).status_code, 400)

    def test_batch_and_wml_format(self):
        r = self.client.post("/predict/batch", json={"employees": [self.record, self.record]})
        self.assertEqual(r.get_json()["count"], 2)
        fields = list(self.record)
        r = self.client.post("/score", json={"input_data": [{"fields": fields,
                                                             "values": [[self.record[f] for f in fields]]}]})
        self.assertEqual(r.status_code, 200)

    def test_api_key_enforced(self):
        os.environ["API_KEY"] = "secret"
        try:
            self.assertEqual(self.client.post("/predict", json=self.record).status_code, 401)
            ok = self.client.post("/predict", json=self.record, headers={"X-API-Key": "secret"})
            self.assertEqual(ok.status_code, 200)
        finally:
            os.environ.pop("API_KEY", None)


if __name__ == "__main__":
    unittest.main()
