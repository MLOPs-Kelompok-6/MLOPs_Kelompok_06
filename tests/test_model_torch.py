import pytest

torch = pytest.importorskip("torch")

from src.models.architectures import build_model, set_train_mode


@pytest.mark.parametrize("arch", ["simple_cnn", "mobilenet_v2", "efficientnet_b0"])
def test_output_shape(arch):
    model = build_model(arch, num_classes=3, pretrained=False).eval()
    out = model(torch.zeros(2, 3, 96, 96))
    assert out.shape == (2, 3)


def test_freeze_backbone():
    model = build_model("mobilenet_v2", 3, pretrained=False, freeze_backbone=True)
    assert not any(p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    set_train_mode(model, "mobilenet_v2", True)
    assert model.training and not model.features.training


def test_unknown_arch():
    with pytest.raises(ValueError):
        build_model("resnet999")


def test_probabilities_in_range():
    model = build_model("simple_cnn", 3).eval()
    probs = torch.softmax(model(torch.randn(4, 3, 64, 64)), dim=1)
    assert torch.all(probs >= 0) and torch.allclose(probs.sum(1), torch.ones(4), atol=1e-5)
