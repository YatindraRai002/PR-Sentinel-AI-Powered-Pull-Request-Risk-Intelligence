from fastapi.testclient import TestClient

from backend.app import main


class FakePredictor:
    device = "cpu"
    training_metrics = {"f1": 0.75}

    def predict(self, snippets):
        return [0.8 for _ in snippets]


def test_analyze_returns_model_scope_and_persists_history(monkeypatch):
    monkeypatch.setattr(main, "initialize_storage", lambda: None)
    monkeypatch.setattr(main, "save_analysis", lambda digest, response: 41)

    diff = """diff --git a/src/auth.c b/src/auth.c
--- a/src/auth.c
+++ b/src/auth.c
@@ -1,1 +1,2 @@
-return 0;
+if (!token) return -1;
+return query(token);
"""
    with TestClient(main.app) as client:
        main.app.state.predictor = FakePredictor()
        response = client.post("/analyze", json={"diff": diff})

    assert response.status_code == 200
    result = response.json()
    assert result["history_id"] == 41
    assert result["summary"] == {"files_changed": 1, "additions": 2, "deletions": 1}
    assert result["training_metrics"] == {"f1": 0.75}
    assert result["changed_files"][0]["defect_likelihood"] == 0.8
    assert "not PR regression probabilities" in result["warning"]
    assert result["changed_files"][0]["localized_lines"]


def test_prediction_without_trained_model_returns_service_unavailable(monkeypatch):
    monkeypatch.setattr(main, "initialize_storage", lambda: None)
    with TestClient(main.app) as client:
        main.app.state.predictor = None
        response = client.post("/predict", json={"code": "int f() { return 0; }"})

    assert response.status_code == 503
    assert "Run backend/train.py" in response.json()["detail"]
