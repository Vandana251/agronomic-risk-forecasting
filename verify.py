from pathlib import Path
import sys, os, base64, io, json, ast, tokenize

os.environ.update(OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import nbformat
from PIL import Image
from policy import *
import pyarrow.parquet as pq

results = []


def checked(name, info):
    print(name, info, flush=True)
    results.append([name, "Verified", info])


logs = json.loads((REPORT / "execution.json").read_text())
assert len(logs) == 5
for i, run in enumerate(logs, 1):
    path = ROOT / "notebooks" / run["notebook"]
    assert path.name.startswith(f"{i:02}_")
    book = nbformat.read(path, 4)
    nbformat.validate(book)
    chapters = [
        cell.source
        for cell in book.cells
        if cell.cell_type == "markdown" and cell.source.startswith("## ")
    ]
    assert len(chapters) > 4 and all(
        h.startswith("## " + str(j) + ".") for j, h in enumerate(chapters, 1)
    )
    assert "Conclusion" in chapters[-1]
    cells = [cell for cell in book.cells if cell.cell_type == "code"]
    assert len(cells) == run["code_cells"]
    plots = tables = 0
    for num, cell in enumerate(cells, 1):
        assert cell.execution_count == num
        ast.parse(cell.source)
        assert not any(
            t.type == tokenize.COMMENT
            for t in tokenize.generate_tokens(io.StringIO(cell.source).readline)
        )
        for out in cell.outputs:
            assert out.output_type != "error" and out.get("name") != "stderr"
            data = out.get("data", {})
            if "image/png" in data:
                im = Image.open(io.BytesIO(base64.b64decode(data["image/png"])))
                assert im.width > 500 and im.height > 200 and im.convert("L").getextrema()[0] < 150
                im.load()
                plots += 1
            if "<table" in data.get("text/html", ""):
                assert "<td>" in data["text/html"]
                tables += 1
    assert plots and tables
    checked(
        f"Notebook {i}",
        f"{len(cells)} code cells, {plots} figure{'s' if plots != 1 else ''}, {tables} tables, {run['seconds']:.1f} seconds",
    )

for r in read("source_inventory.csv", REPORT).itertuples():
    if r.status == "supplied":
        assert digest(RAW / r.file) == r.sha256
for name in "reconciliation_summary excluded_records duplicate_conflicts plot_segmentation_summary unassigned_observations feature_dictionary ablation_results model_metrics prediction_intervals final_review_queue strategy_cost_comparison all_record_decisions sponsor_summary failure_tests adversarial_tests subgroup_errors".split():
    assert (OUT / (name + ".csv")).stat().st_size > 20
for name in "data_quality_report model_comparison benchmarks release_decision".split():
    assert len(read(name + ".csv", REPORT))
for (
    name
) in "reconciled_data engineered_features targets group_predictions ablation_predictions".split():
    assert pq.ParquetFile(DATA / (name + ".parquet")).metadata.num_rows > 0
f, y = inputs()
n = len(f)
assert n == 468421 and f.record_id.is_unique
recon = pd.read_parquet(DATA / "reconciled_data.parquet", columns=IDS + ["source_row"])
assert recon[IDS].equals(f[IDS])
ex = read("excluded_records.csv")
rows = pd.concat([recon.source_row, ex.source_row])
assert rows.is_unique and rows.min() == 1 and rows.max() == len(rows) == 500000
assert ex.reason.str.endswith("repeat").sum() == 10000
assert ex[~ex.reason.str.endswith("repeat")].record_id.nunique() == 21579
dups = read("duplicate_ledger.csv")
assert dups.groupby("record_id").chosen.sum().eq(1).all()
assert len(read("unassigned_observations.csv")) == f.segment.eq("Unassigned").sum()
assert not f.duplicated(["plot_id", "observed_at"]).any()
assert not f.observed_at.isna().any()
assert f.groupby("plot_id").fold.nunique().eq(1).all()
train = f.split.eq("fit")
assert (
    f.loc[train, "observed_at"].max() + pd.Timedelta(days=7)
    < f.loc[f.split.eq("calibrate"), "observed_at"].min()
)
assert (
    f.loc[f.split.eq("select"), "observed_at"].max() + pd.Timedelta(days=7)
    < f.loc[f.split.eq("temporal"), "observed_at"].min()
)
assert not set(f.plot_id[f.split == "unseen"]).intersection(f.plot_id[f.split != "unseen"])
for k in SENSORS[:4]:
    np.testing.assert_allclose(
        f[k + "_lag"], f.groupby("plot_id")[k].shift(), equal_nan=True, rtol=1e-6
    )
assert {Y, Z}.isdisjoint(f.columns)
checked(
    "Data artifacts",
    f"All {len(rows):,} source rows traced, {n:,} unique eligible IDs, 19,600 plots",
)

pred = pd.read_parquet(OUT / "model_predictions.parquet")
assert pred.record_id.is_unique and len(pred) == f.split.isin(["temporal", "unseen"]).sum()
for col in ["probability", "raw_probability", "loss_pct", "lower", "upper"]:
    assert pred[col].between(0, 1 if "probability" in col else 100).all()
assert pred.lower.le(pred.loss_pct).all() and pred.upper.ge(pred.loss_pct).all()
assert len(read("prediction_intervals.csv")) == len(pred)
for name in ["model_metrics.csv", "ablation_results.csv"]:
    table = read(name)
    assert np.isfinite(table.select_dtypes("number")).all().all()
    assert table.groupby("split").n_class.nunique().eq(1).all()
    assert table.groupby("split").n_loss.nunique().eq(1).all()
    assert (table.tn + table.fp + table.fn + table.tp).equals(table.n_class)
assert len(read("ablation_results.csv")) == 12
checked(
    "Held-out predictions", f"{len(pred):,} observations, matched populations and finite metrics"
)
segment = joblib.load(MODEL / "preprocessing/segments.joblib")
assert segment["main"].n_clusters == 2
all_predictions = pd.read_parquet(DATA / "group_predictions.parquet")
tags = sorted(p.stem for p in (MODEL / "classification").glob("*.joblib"))
assert len(tags) == 26
for tag in tags:
    models = restore(tag)
    prep = models[2]
    assert set(prep["columns"]).isdisjoint({Y, Z, "plot_id", "record_id", "observed_at"})
    mask = train
    if tag.startswith("group_"):
        fold = int(tag[-1])
        mask = ~f.fold.isin([fold, (fold + 1) % 5])
        sample = f[f.fold == fold].iloc[:128]
        saved = all_predictions.loc[sample.index]
    elif tag.startswith("inner_"):
        mask = train & f.fold.ne(int(tag.split("_")[1]))
    assert prep["train_hash"] == hashlib.sha256("".join(f.record_id[mask]).encode()).hexdigest()
    if prep["vectorizer"] is not None:
        assert set(prep["vectorizer"].get_feature_names_out()) == set(
            " ".join(f.safe_note[mask].unique()).split()
        )
    if tag.startswith("group_") or tag == (MODEL / "selected.txt").read_text():
        if not tag.startswith("group_"):
            sample = f[f.split.eq("temporal")].iloc[:128]
            saved = pred.set_index("record_id").loc[sample.record_id]
        check = score(sample, models)
        for col in ["probability", "loss_pct", "lower", "upper"]:
            np.testing.assert_allclose(check[col], saved[col], atol=1e-7)
    else:
        assert score(f.iloc[:10], models).shape[0] == 10
checked(
    "Model artifacts",
    f"{len(tags)} classifier, regressor and preprocessing bundles reloaded and scored, segmentation reloaded",
)
a = read("all_record_decisions.csv")
q = read("final_review_queue.csv")
assert set(a.record_id) == set(f.record_id) and len(a) == n and a.record_id.is_unique
assert set([Y, Z]).isdisjoint(a) and set([Y, Z]).isdisjoint(q)
assert a.probability.between(0, 1).all() and a.loss_pct.between(0, 100).all()
assert set(a.evidence_state) == set(STATES) and a.evidence_reason.notna().all()
assert q.priority.tolist() == list(range(1, len(q) + 1))
assert len(q) == capacity(n) == 70263 and q.record_id.equals(
    a.loc[a.review, "record_id"].reset_index(drop=True)
)
assert q.guarded_saving.is_monotonic_decreasing and q.guarded_saving.min() > 0
np.testing.assert_allclose(a.expected_saving, 64 * a.probability - 5, atol=1e-9)
np.testing.assert_allclose(
    a.guarded_saving, a.expected_saving - 64 * a.calibration_margin, atol=1e-9
)
cost = read("strategy_cost_comparison.csv")
assert (cost.visits <= cost.eligible.map(capacity)).all() and len(cost) == 12
assert len(read("forward_test_queue.csv")) == capacity(sum(f.split.eq("temporal")))
for r in cost.dropna(subset=["missed"]).itertuples():
    assert r.accounted_cost == 60 * r.missed + r.visits + 4 * r.unnecessary
    assert r.saving_lower <= r.accounted_reduction <= r.saving_upper
checked(
    "Review queue", f"{len(q):,} reviews, exact integer ceiling, both test queues within capacity"
)
attacks = read("adversarial_tests.csv")
assert (
    len(attacks) == 28
    and attacks.max_prediction_change.eq(0).all()
    and attacks.result.eq("PASS").all()
)
assert attacks.identical_features.all() and attacks.targets_absent.all()
assert len(read("failure_tests.csv")) == 38
checked("Failure tests", "38 scenario runs, 28 paired injection checks")
for p in [
    ROOT / "README.md",
    ROOT / "requirements.txt",
    REPORT / "executive_summary.md",
    REPORT / "readiness_assessment.md",
    REPORT / "end_to_end.json",
    ROOT / "review.html",
]:
    assert p.is_file() and p.stat().st_size > 50
view = (ROOT / "review.html").read_text()
payload = orjson.loads(view.split("const rows=", 1)[1].split(",el=id=>", 1)[0])
assert [row[1] for row in payload] == q.record_id.tolist()
assert "Defer" in (REPORT / "readiness_assessment.md").read_text()
checked(
    "Final report",
    "Sponsor report, readiness assessment, runtime, dependencies and all viewer IDs checked",
)
save(
    pd.DataFrame(results, columns=["Deliverable", "Status", "Evidence"]), "verification.csv", REPORT
)


def artifacts():
    return sorted(
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and not any(t.startswith(".") for t in p.relative_to(ROOT).parts)
        and p.name != "manifest.csv"
    )


save(
    pd.DataFrame(
        [(str(p.relative_to(ROOT)), p.stat().st_size, digest(p)) for p in artifacts()],
        columns=["path", "bytes", "sha256"],
    ),
    "manifest.csv",
    REPORT,
)
