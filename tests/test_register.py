import pytest

mlflow = pytest.importorskip("mlflow")

from src.models.register import passes_threshold, register_with_alias


class _Dummy(mlflow.pyfunc.PythonModel):
    def predict(self, context, model_input, params=None):
        return [0] * len(model_input)


def test_passes_threshold():
    assert passes_threshold(0.90, 0.90)
    assert not passes_threshold(0.899, 0.90)


def test_register_sets_alias(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("uji")
    with mlflow.start_run():
        info = mlflow.pyfunc.log_model(artifact_path="model", python_model=_Dummy())
    version = register_with_alias(info.model_uri, "rps-test", "champion", tags={"a": "b"})
    client = mlflow.MlflowClient()
    assert client.get_model_version_by_alias("rps-test", "champion").version == int(version)
    # model baru + alias dipindah -> versi champion berubah tanpa mengubah kode pemanggil
    with mlflow.start_run():
        info2 = mlflow.pyfunc.log_model(artifact_path="model", python_model=_Dummy())
    version2 = register_with_alias(info2.model_uri, "rps-test", "champion")
    assert version2 != version
    assert client.get_model_version_by_alias("rps-test", "champion").version == int(version2)
