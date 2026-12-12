"""End-to-end checks on synthetic data: training, reproducibility, CLI, predict, report."""

import json
from dataclasses import replace

import pytest
from PIL import Image

from tlvision.cli import main
from tlvision.experiment import RunConfig, run_experiment


@pytest.fixture
def config(tmp_path):
    return RunConfig(
        backbone="resnet18",
        strategy="partial",
        dataset="synthetic",
        output_dir=str(tmp_path / "runs"),
        epochs=2,
        batch_size=8,
        image_size=64,
        num_workers=0,
        pretrained=False,
        device="cpu",
        deterministic=True,
        val_fraction=0.25,
    )


def test_run_writes_metrics_and_checkpoint(config):
    metrics = run_experiment(config)
    saved = json.loads((config.run_dir / "metrics.json").read_text())
    assert (config.run_dir / "model.pt").exists()
    assert len(saved["history"]) == 2
    assert saved["trainable_params"] == metrics["trainable_params"] < saved["total_params"]
    assert 0.0 < saved["compute_time_s"] <= saved["train_time_s"]
    assert all(h["compute_time_s"] > 0 for h in saved["history"])
    assert all(h["peak_gpu_memory_mb"] == 0.0 for h in saved["history"])  # CPU run
    assert 0.0 <= saved["test"]["top1"] <= saved["test"]["top5"] <= 1.0


def test_same_seed_gives_identical_history(config, tmp_path):
    first = run_experiment(config)
    second = run_experiment(replace(config, output_dir=str(tmp_path / "again")))
    losses = [[h["train_loss"] for h in run["history"]] for run in (first, second)]
    assert losses[0] == losses[1]


def test_cli_train_predict_and_report(config, tmp_path, capsys):
    runs = config.output_dir
    common = ["--dataset", "synthetic", "--output-dir", runs, "--epochs", "1", "--batch-size", "8",
              "--image-size", "64", "--num-workers", "0", "--no-pretrained", "--device", "cpu"]
    assert main(["train", "--strategy", "linear_probe", *common]) == 0
    image = tmp_path / "cat.png"
    Image.new("RGB", (80, 70), (200, 30, 30)).save(image)
    capsys.readouterr()
    checkpoint = f"{runs}/resnet18-linear_probe/model.pt"
    assert main(["predict", checkpoint, str(image), "--top-k", "2", "--device", "cpu"]) == 0
    result = json.loads(capsys.readouterr().out)
    probabilities = [p["probability"] for p in result[0]["predictions"]]
    assert len(probabilities) == 2
    assert probabilities == sorted(probabilities, reverse=True)

    assert main(["evaluate", checkpoint, *common]) == 0
    assert "top1" in json.loads(capsys.readouterr().out)

    out = tmp_path / "report"
    assert main(["report", "--runs-dir", runs, "--out-dir", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {"results.md", "figures"}
    expected = {"val_accuracy.png", "train_loss.png", "accuracy_vs_time.png"}
    assert {p.name for p in (out / "figures").iterdir()} == expected
    assert "linear probe" in (out / "results.md").read_text()


def test_steady_state_skips_the_warm_up_epoch():
    from tlvision.reporting import steady_state

    run = {"history": [{"t": 50.0}, {"t": 2.0}, {"t": 3.0}, {"t": 2.5}]}
    assert steady_state(run, "t") == 2.5
    assert steady_state({"history": [{"t": 4.0}]}, "t") == 4.0
