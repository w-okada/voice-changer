import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DESKTOP_ROOT = os.path.join(REPO_ROOT, "desktop")
if DESKTOP_ROOT not in sys.path:
    sys.path.append(DESKTOP_ROOT)

from backend.managers import model_downloader


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"ok")


def test_requirements_entrypoints():
    req_txt = os.path.join(REPO_ROOT, "desktop", "requirements", "requirements.txt")
    with open(req_txt, "r", encoding="utf-8") as f:
        content = f.read()
    assert "-r requirements-core.txt" in content


def test_validate_selected_model_v3(monkeypatch, tmp_path):
    monkeypatch.setattr(model_downloader, "get_models_dir", lambda: str(tmp_path))
    base = tmp_path / "tha3" / "seperable" / "fp16"
    for name in model_downloader._THA_RUNTIME_NO_EYEBROW_COMPONENTS:
        _touch(str(base / name))

    ok, _, missing = model_downloader.validate_selected_model("seperable_half")
    assert ok
    assert missing == []


def test_validate_selected_model_v4_eyebrow_and_fp32_marker(monkeypatch, tmp_path):
    monkeypatch.setattr(model_downloader, "get_models_dir", lambda: str(tmp_path))
    base = tmp_path / "tha4" / "fp32"
    for name in model_downloader._THA_RUNTIME_EYEBROW_COMPONENTS:
        _touch(str(base / name))

    ok, _, missing = model_downloader.validate_selected_model("tha4_full", use_eyebrow=True)
    assert ok
    assert missing == []
    assert model_downloader.check_models_present() is True


def test_check_models_present_detects_custom_student_and_ignores_zero_byte(monkeypatch, tmp_path):
    monkeypatch.setattr(model_downloader, "get_models_dir", lambda: str(tmp_path))
    stub = tmp_path / "tha4_student" / "face_morpher.onnx"
    stub.parent.mkdir(parents=True, exist_ok=True)
    stub.write_bytes(b"")
    assert model_downloader.check_models_present() is False

    custom = tmp_path / "custom_tha4_models" / "raiden" / "face_morpher.onnx"
    _touch(str(custom))
    assert model_downloader.check_models_present() is True


def test_ort_utils_maps_openvino_and_rejects_empty_model(monkeypatch, tmp_path):
    import importlib.util
    import types

    if "onnxruntime" not in sys.modules:
        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.InferenceSession = object
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    ort_utils_path = os.path.join(DESKTOP_ROOT, "ezvtuber-rt", "ezvtb_rt", "ort_utils.py")
    spec = importlib.util.spec_from_file_location("_test_ort_utils", ort_utils_path)
    ort_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ort_utils)

    class _FakeSess:
        def __init__(self, providers):
            self._p = providers

        def get_providers(self):
            return self._p

    assert ort_utils.get_ort_device(_FakeSess(["OpenVINOExecutionProvider"])) == "cpu"
    assert ort_utils.get_ort_device(_FakeSess(["DmlExecutionProvider"])) == "dml"
    assert ort_utils.get_ort_device(_FakeSess(["CUDAExecutionProvider"])) == "cuda"

    empty_onnx = tmp_path / "empty.onnx"
    empty_onnx.write_bytes(b"")
    try:
        ort_utils.createORTSession(str(empty_onnx))
        assert False, "Expected FileNotFoundError for 0-byte ONNX file"
    except FileNotFoundError as exc:
        assert "missing or empty" in str(exc)


def test_validate_selected_model_student_tensorrt(monkeypatch, tmp_path):
    monkeypatch.setattr(model_downloader, "get_models_dir", lambda: str(tmp_path))
    model_dir = tmp_path / "custom_tha4_models" / "demo_model"
    _touch(str(model_dir / "face_morpher.trt"))
    _touch(str(model_dir / "body_morpher.trt"))
    _touch(str(model_dir / "character.png"))

    ok, _, missing = model_downloader.validate_selected_model(
        model_select="tha4_student_demo_model",
        model_name="demo_model",
        use_tensorrt=True,
    )
    assert ok
    assert missing == []


def test_validate_selected_model_student_onnx(monkeypatch, tmp_path):
    monkeypatch.setattr(model_downloader, "get_models_dir", lambda: str(tmp_path))
    model_dir = tmp_path / "tha4_student"
    _touch(str(model_dir / "face_morpher.onnx"))
    _touch(str(model_dir / "body_morpher.onnx"))

    ok, _, missing = model_downloader.validate_selected_model(
        model_select="tha4_student",
        use_tensorrt=False,
    )
    assert ok
    assert missing == []
