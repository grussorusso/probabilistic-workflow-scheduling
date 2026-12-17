import copy
import json
from pathlib import Path

import pytest

from eposs_runner import plan as P

EXAMPLE = json.loads((Path(__file__).parents[2] / "examples" / "hello5.json").read_text())


def parse(raw=EXAMPLE, prefix=""):
    return P.parse(copy.deepcopy(raw), image_prefix=prefix)


def test_example_parses():
    p = parse(prefix="reg/eposs-poc/")
    assert set(p.tasks) == {"t1", "t2", "t3", "t4", "t5"}
    assert p.tasks["t1"].image == "reg/eposs-poc/testtask:latest"
    assert p.tasks["t4"].vm == "c6a.xlarge-0"
    assert sorted(p.tasks["t1"].succs) == ["t2", "t3"]


def test_uploads_only_for_remote_successors():
    p = parse()
    assert {t for t, x in p.tasks.items() if x.needs_upload} == {"t1", "t3", "t4"}


def test_execution_order_respects_deps_and_vm_order():
    p = parse()
    order = P.execution_order(p)
    assert len(order) == 5
    for t in p.tasks.values():
        for d in t.deps:
            assert order.index(d) < order.index(t.id)
    for v in p.vms.values():
        idx = [order.index(t) for t in v.tasks]
        assert idx == sorted(idx)


def test_full_image_refs_are_kept():
    raw = copy.deepcopy(EXAMPLE)
    raw["tasks"]["t1"]["image"] = "public.ecr.aws/x/y:1.0"
    assert parse(raw, "reg/").tasks["t1"].image == "public.ecr.aws/x/y:1.0"


def test_deadlocking_vm_order_is_rejected():
    raw = copy.deepcopy(EXAMPLE)
    raw["vms"][0]["tasks"] = ["t4", "t1", "t2"]  # t4 first, but it needs t2
    with pytest.raises(P.PlanError, match="deadlock"):
        parse(raw)


def test_cycle_is_rejected():
    raw = copy.deepcopy(EXAMPLE)
    raw["tasks"]["t1"]["deps"] = ["t5"]
    with pytest.raises(P.PlanError, match="deadlock"):
        parse(raw)


@pytest.mark.parametrize("mutate, msg", [
    (lambda r: r["vms"][1]["tasks"].append("t1"), "assigned to both"),
    (lambda r: r["vms"][0]["tasks"].remove("t2"), "not assigned"),
    (lambda r: r["vms"][1]["tasks"].clear(), "no tasks"),
    (lambda r: r["tasks"]["t2"]["deps"].append("nope"), "unknown dep"),
    (lambda r: r["vms"][0].update(type="x1.32xlarge"), "not in vm_types"),
    (lambda r: r.update(format="v0"), "format"),
])
def test_invalid_plans(mutate, msg):
    raw = copy.deepcopy(EXAMPLE)
    mutate(raw)
    with pytest.raises(P.PlanError, match=msg):
        parse(raw)


def _sampled_plan():
    raw = copy.deepcopy(EXAMPLE)
    raw["tasks"]["t2"]["args"] = ["--work", "{work}", "--out-mb", "{mb}"]
    raw["tasks"]["t2"]["sample"] = {"work": {"dist": "gamma", "mean": 20, "scv": 1.0},
                                    "mb": {"dist": "fixed", "value": 3}}
    return raw


def test_sampled_args_are_rendered_and_reproducible():
    p = parse(_sampled_plan())
    a, b = P.sample_params(p, 7), P.sample_params(p, 7)
    assert a == b and set(a) == {"t2"}
    assert a["t2"]["mb"] == 3.0 and a["t2"]["work"] > 0
    assert P.sample_params(p, 8)["t2"]["work"] != a["t2"]["work"]
    args = P.render_args(p.tasks["t2"].args, a["t2"])
    assert args[0] == "--work" and float(args[1]) == a["t2"]["work"] and args[3] == "3"


def test_gamma_draws_have_the_requested_mean_and_scv():
    import random
    rng = random.Random(1)
    xs = [P.draw({"dist": "gamma", "mean": 10, "scv": 0.5}, rng) for _ in range(20000)]
    m = sum(xs) / len(xs)
    v = sum((x - m) ** 2 for x in xs) / len(xs)
    assert abs(m - 10) < 0.2 and abs(v / m ** 2 - 0.5) < 0.03


def test_negbinomial_and_randint_draws():
    import random
    rng = random.Random(2)
    spec = {"dist": "negbinomial", "mean": 8, "scv": 0.3, "offset": 1}
    xs = [P.draw(spec, rng) for _ in range(20000)]
    m = sum(xs) / len(xs)
    v = sum((x - m) ** 2 for x in xs) / len(xs)
    assert all(x >= 1 and x == int(x) for x in xs)
    assert abs(m - 8) < 0.1 and abs(v / m ** 2 - 0.3) < 0.02
    ys = [P.draw({"dist": "randint", "low": 0, "high": 3}, rng) for _ in range(2000)]
    assert set(ys) == {0.0, 1.0, 2.0, 3.0}
    with pytest.raises(ValueError):
        P.draw({"dist": "negbinomial", "mean": 8, "scv": 0.01, "offset": 1}, rng)
    assert P.render_args(["--n", "{n}", "{x}"], {"n": 12.0, "x": 0.5}) == ["--n", "12", "0.5"]


def test_storage_placeholder():
    raw = _sampled_plan()
    raw["tasks"]["t1"]["args"] = ["--dataset", "{storage}/datasets/d.parquet"]
    parse(raw)  # reserved: needs no sample spec
    assert P.render_args(raw["tasks"]["t1"]["args"], {"storage": "s3://b"}) == \
        ["--dataset", "s3://b/datasets/d.parquet"]


def test_unsampled_placeholder_and_bad_spec_are_rejected():
    raw = _sampled_plan()
    raw["tasks"]["t1"]["args"] = ["{nope}"]
    with pytest.raises(P.PlanError, match="not sampled"):
        parse(raw)
    raw = _sampled_plan()
    raw["tasks"]["t2"]["sample"]["work"] = {"dist": "gamma", "mean": -1, "scv": 1}
    with pytest.raises(P.PlanError, match="bad sample"):
        parse(raw)


def test_billing():
    assert P.billed_seconds(12.2, 0, 0) == 12.2
    assert P.billed_seconds(12.2, 1, 0) == 13
    assert P.billed_seconds(12.2, 1, 60) == 60
    assert P.billed_seconds(75.5, 1, 60) == 76
    p = parse(dict(_sampled_plan(), billing={"period_s": 1, "min_s": 60}))
    assert (p.billing_period_s, p.billing_min_s) == (1.0, 60.0)
