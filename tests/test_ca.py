import json
from pathlib import Path

from IPython.core.interactiveshell import InteractiveShell
import matplotlib
import nbformat
import numpy as np
import pytest
import torch

from convoca import (
    ConvCA,
    SymmetricConvolution,
    Wraparound2D,
    augment_data,
    categorize_images,
    evaluate_model,
    generate_dataset,
    get_network_entropies,
    image_entropy,
    initialize_model,
    logit_to_pred,
    make_ca,
    make_ca_rule,
    make_circular_filters,
    make_game_of_life,
    make_glider,
    make_lifelike_ca,
    make_square_filters,
    make_table_walk,
    periodic_padding,
    train_model,
)
from convoca.benchmark import format_results, main as benchmark_main, run_benchmarks
from convoca.utils import (
    all_combinations,
    bin2int,
    cmap1D,
    find_dead,
    layer_entropy,
    normalize_hist,
    relu,
    shannon_entropy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reference_gol_step(board):
    neighbors = sum(
        np.roll(np.roll(board, dy, axis=-2), dx, axis=-1)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if not (dy == 0 and dx == 0)
    )
    return ((board == 1) & ((neighbors == 2) | (neighbors == 3)) | ((board == 0) & (neighbors == 3))).astype(
        np.float32
    )


def test_periodic_padding_shapes():
    x2 = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    p2 = periodic_padding(x2, padding=1)
    assert p2.shape == (5, 6)
    assert torch.equal(p2[0, 1:-1], x2[-1])
    assert torch.equal(p2[-1, 1:-1], x2[0])
    assert torch.equal(p2[1:-1, 0], x2[:, -1])
    assert torch.equal(p2[1:-1, -1], x2[:, 0])

    x3 = torch.randn(2, 5, 6)
    assert periodic_padding(x3, padding=(1, 2)).shape == (2, 7, 10)
    assert torch.equal(periodic_padding(x3, padding=0), x3)

    x4 = torch.randn(2, 3, 5, 6)
    wrap = Wraparound2D(padding=2)
    assert wrap(x4).shape == (2, 3, 9, 10)
    assert "padding=2" in repr(wrap)


def test_game_of_life_matches_reference():
    rng = np.random.default_rng(42)
    boards = rng.integers(0, 2, size=(8, 12, 12)).astype(np.float32)
    gol = make_game_of_life()

    expected = _reference_gol_step(boards)
    actual = gol(boards).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5)

    # Single-batch preservation
    single = gol(boards[:1])
    assert single.shape == (1, 12, 12)

    # Glider shifts by (+1, +1) after 4 steps via rollout on periodic grid
    g0 = torch.as_tensor(make_glider(10))
    traj = gol.rollout(g0, steps=4)
    assert traj.shape == (5, 10, 10)
    expected_shifted = torch.roll(g0, shifts=(1, 1), dims=(0, 1))
    assert torch.allclose(traj[-1], expected_shifted, atol=1e-5)


def test_make_ca_rule_table_matches_game_of_life():
    words = all_combinations(2, d=9)
    center = words[:, 1, 1]
    neighbors = words.sum(axis=(1, 2)) - center
    symbols = ((center == 1) & ((neighbors == 2) | (neighbors == 3)) | ((center == 0) & (neighbors == 3))).astype(
        np.float32
    )

    ca_table = make_ca(words, symbols)
    gol = make_game_of_life()

    rng = np.random.default_rng(7)
    boards = rng.integers(0, 2, size=(4, 10, 10)).astype(np.float32)
    np.testing.assert_allclose(ca_table(boards).numpy(), gol(boards).numpy(), atol=1e-5)


def test_lifelike_rules():
    gol = make_game_of_life()
    life = make_lifelike_ca(birth=(3,), survive=(2, 3))
    assert "B3/S23" in repr(life)
    rng = np.random.default_rng(0)
    boards = rng.integers(0, 2, size=(4, 10, 10)).astype(np.float32)
    np.testing.assert_allclose(life(boards).numpy(), gol(boards).numpy(), atol=1e-5)

    seeds = make_ca_rule("seeds")
    # In Seeds (B2/S), every live cell dies
    assert float(seeds(np.ones((6, 6), dtype=np.float32)).sum()) == 0.0

    with pytest.raises(ValueError):
        make_glider(2)


def test_categorize_images_and_entropy():
    zeros = np.zeros((2, 8, 8), dtype=np.float32)
    cats = categorize_images(zeros)
    assert cats.shape == (2, 8, 8)
    assert int(cats.max()) == 0

    ents = image_entropy(zeros)
    assert ents.shape == (2,)
    np.testing.assert_allclose(ents, [0.0, 0.0])

    glider_ent = image_entropy(make_glider(10))
    assert glider_ent.shape == (1,)
    assert glider_ent[0] > 0.0


def test_symmetric_filters_and_layer():
    sq = make_square_filters(2)
    assert sq.shape == (3, 1, 5, 5)
    assert float(sq[0].sum()) == 1.0
    assert float(sq[1].sum()) == 8.0
    assert float(sq[2].sum()) == 16.0

    circ = make_circular_filters(2)
    assert circ.shape == (3, 1, 5, 5)
    assert not torch.isnan(circ).any()
    assert float(circ[0, 0, 2, 2]) == 1.0

    for nhood_type in ("moore", "neumann", "Neumann"):
        for bc in ("periodic", "constant"):
            layer = SymmetricConvolution(1, nhood_type=nhood_type, bc=bc)
            x = torch.ones((2, 1, 8, 8))
            x_in = Wraparound2D(padding=1)(x) if bc == "periodic" else x
            out = layer(x_in)
            assert out.shape == (2, 2, 8, 8)

    with pytest.raises(ValueError):
        initialize_model((10, 10), [10, 10], bc="invalid")


def test_augment_data_preserves_ca_equivariance():
    gol = make_game_of_life()
    x, y = generate_dataset(gol, 12, (10, 10), seed=1, device="cpu")
    gen = torch.Generator(device="cpu").manual_seed(123)
    x_aug, y_aug = augment_data(x, y, n=20, generator=gen)
    assert x_aug.shape == (20, 1, 10, 10)
    assert y_aug.shape == (20, 10, 10)
    y_check = gol(x_aug)[:, 0].round().long()
    assert torch.equal(y_aug, y_check)


@pytest.mark.parametrize("totalistic", [False, True])
def test_initialize_train_save_load_and_rollout(totalistic, tmp_path):
    torch.manual_seed(0)
    gol = make_game_of_life(device="cpu")
    x_train, y_train = generate_dataset(gol, 120, (12, 12), seed=0, device="cpu")
    x_val, y_val = generate_dataset(gol, 30, (12, 12), seed=1, device="cpu")

    layer_dims = [16, 16, 16]
    model = initialize_model(
        (12, 12),
        layer_dims=layer_dims,
        nhood=1,
        num_classes=2,
        totalistic=totalistic,
        bc="periodic",
        device="cpu",
    )
    if not totalistic:
        small = initialize_model((10, 10), [10, 10, 10], num_classes=2)
        assert small.count_parameters() == 342
        assert "Total params: 342" in small.summary()

    history = train_model(
        model,
        x_train,
        y_train,
        epochs=120,
        batch_size=32,
        lr=1e-2,
        x_val=x_val,
        y_val=y_val,
        seed=0,
        device="cpu",
    )
    assert len(history["loss"]) == 120
    metrics = evaluate_model(model, x_val, y_val, device="cpu")
    assert metrics["accuracy"] == 1.0
    assert metrics["exact_match"] == 1.0

    # Arbitrary spatial size generalization (trained on 12x12, tested on 16x16 glider)
    g0 = torch.as_tensor(make_glider(16))
    traj = model.rollout(g0, steps=4)
    assert traj.shape == (5, 16, 16)
    expected = torch.roll(g0, shifts=(1, 1), dims=(0, 1))
    assert torch.equal(traj[-1].long(), expected.long())

    # Activations, binary features -> network entropies, and logit_to_pred
    acts = model.get_activations(x_val[:2])
    assert len(acts) == len(layer_dims)
    feats = model.get_features(x_val[:4])
    whole_ent, layer_ents, neuron_ents = get_network_entropies(feats)
    assert whole_ent >= 0.0
    assert len(layer_ents) == len(layer_dims)
    assert len(neuron_ents) == len(layer_dims)

    preds = logit_to_pred(model(x_val[:2]))
    assert preds.shape == (2, 12, 12)

    # Save / load roundtrip
    ckpt = tmp_path / "model.pt"
    model.save(ckpt)
    loaded = ConvCA.load(ckpt, map_location="cpu")
    assert torch.allclose(model(x_val[:2]), loaded(x_val[:2]))


def test_utils_and_entropy_helpers():
    assert bin2int(np.array([1, 0, 1])) == 5
    arr2d = np.array([[1, 0], [0, 1], [1, 1]])
    np.testing.assert_array_equal(bin2int(arr2d, axis=0), [5, 6])

    assert shannon_entropy([0.5, 0.5]) == pytest.approx(1.0)
    assert shannon_entropy([1.0, 0.0]) == pytest.approx(0.0)
    np.testing.assert_allclose(relu(np.array([-2.0, 0.0, 3.0])), [0.0, 0.0, 3.0])

    norm = normalize_hist({"a": 2, "b": 6})
    assert norm["a"] == pytest.approx(0.25)
    assert norm["b"] == pytest.approx(0.75)

    assert len(cmap1D([(0, 0, 0), (255, 255, 255)], 10)) == 10

    feats = np.array([[0, 1, 1], [1, 1, 0], [0, 1, 1], [1, 1, 0]])
    assert find_dead(feats, axis=-1) == [1]
    ent = layer_entropy(feats)
    assert ent[1] == pytest.approx(0.0)
    assert ent[0] == pytest.approx(1.0)

    whole_ent, layer_ents, neuron_ents = get_network_entropies([feats, feats])
    assert whole_ent >= 0.0
    assert len(layer_ents) == 2
    assert len(neuron_ents) == 2

    known = np.array([1, 0, 1, 0])
    walk = make_table_walk(4, known_rule=known, rng=0)
    assert walk.shape == (4, 4)
    assert any(np.array_equal(row, known) for row in walk)


def test_benchmark_smoke(capsys):
    res = run_benchmarks(
        device="cpu",
        rule="life",
        arch="totalistic",
        grid_size=8,
        sim_sizes=(16,),
        sim_batch_size=2,
        sim_steps=5,
        train_size=20,
        val_size=5,
        epochs=5,
        batch_size=10,
        infer_grid_size=16,
        seed=0,
    )
    assert "hardware" in res and "simulation" in res and "training" in res
    text = format_results(res)
    assert "Simulation throughput:" in text
    assert "totalistic" in text

    benchmark_main(
        [
            "--device",
            "cpu",
            "--arch",
            "totalistic",
            "--sim-sizes",
            "16",
            "--sim-steps",
            "3",
            "--train-size",
            "16",
            "--val-size",
            "4",
            "--epochs",
            "3",
            "--infer-grid-size",
            "16",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["training"][0]["arch"] == "totalistic"


def test_demo_notebook_executes():
    nb_path = REPO_ROOT / "demos" / "demos.ipynb"
    nb = nbformat.read(nb_path, as_version=4)

    # Verify saved outputs on disk contain no errors and include rendered figures
    saved_images = 0
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert cell.execution_count is not None
            for out in cell.outputs:
                assert out.get("output_type") != "error", f"Saved error output: {out}"
                if "image/png" in out.get("data", {}):
                    saved_images += 1
    assert saved_images >= 4

    # Re-execute all code cells cleanly via IPython
    matplotlib.use("Agg")
    shell = InteractiveShell()
    try:
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            src = "\n".join(
                line for line in cell.source.splitlines() if not line.lstrip().startswith("%matplotlib")
            )
            res = shell.run_cell(src, store_history=False)
            assert res.error_before_exec is None, f"Cell {idx} syntax error: {res.error_before_exec}"
            assert res.error_in_exec is None, f"Cell {idx} runtime error: {res.error_in_exec}"
        assert torch.equal(
            shell.user_ns["Y_pred"].long().cpu(),
            shell.user_ns["Y_test"].round().long().cpu(),
        )
    finally:
        import matplotlib.pyplot as plt

        plt.close("all")
        shell.reset(new_session=False)
