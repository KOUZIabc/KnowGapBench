import pytest

from knowgapbench.scoring import aggregate, gate, macro, raw_score, score_prompt


def claim(key, kind, *dependencies):
    return {"claim_id": key, "category": kind, "dependencies": list(dependencies)}


def rating(n):
    return {"status": "not_judgeable" if n is None else "scored", "score": n}


def test_independent_composition_uses_participant_presence():
    claims = [
        claim("rel", "relation", "p", "object"),
        claim("k", "knowledge", "p"),
        claim("attr", "attribute_binding", "p"),
        claim("p", "parent"),
        claim("object", "object_presence"),
        claim("style", "style"),
    ]
    row = dict(prompt_id="a", task="SC", target_concept_ids=["t"], primary_concept_id="t",
               evaluation_family="biological_kinds", atomic_claims=claims)
    values = {"p": 3, "k": 0, "attr": 4, "rel": 4, "object": 0, "style": 2}
    scores = score_prompt(row, {k: rating(v) for k, v in values.items()})
    assert scores["Knowledge"] == 0
    assert scores["gated"]["attr"] == scores["Parent"] == 0.75
    assert scores["gated"]["rel"] == 0
    assert scores["Atomic"] == 0.25
    assert scores["Style"] == 0.5
    values.update(p=1, k=4, object=4)
    scores = score_prompt(row, {k: rating(v) for k, v in values.items()})
    assert scores["Knowledge"] == scores["Relation"] == 0.25
    assert scores["Atomic"] == 0.5


def test_transitive_gating_missing_and_zeros():
    claims = [claim("c", "relation", "b"), claim("b", "knowledge", "a"), claim("a", "parent")]
    assert gate(claims, {"a": 0, "b": 1, "c": 1}) == dict(a=0, b=0, c=0)
    assert gate(claims, {"a": None, "b": 1, "c": 0}) == dict(a=None, b=None, c=None)
    assert gate(claims, {"a": 0.5, "b": 1, "c": 1})["c"] == 0.5


@pytest.mark.parametrize("claims", [
    [claim("a", "parent", "b")],
    [claim("a", "parent", "a")],
    [claim("a", "parent"), claim("a", "parent")],
])
def test_bad_graph(claims):
    with pytest.raises(ValueError):
        gate(claims, {"a": 1})


def pair(task, first=4, second=3, p=2, q=4):
    row = dict(prompt_id="p", task=task, target_concept_ids=["x", "y"],
               primary_concept_id=None if task == "JC" else "x",
               evaluation_family="joint" if task == "JC" else "common",
               atomic_claims=[claim("p", "parent"), claim("q", "parent"),
                              claim("x", "knowledge", "p"), claim("y", "knowledge", "q")])
    return score_prompt(row, {k: rating(v) for k, v in dict(p=p, q=q, x=first, y=second).items()})


def test_joint_parent_minimum_and_mean_of_both_gated_identities():
    s = pair("JC")
    assert s["unit"] == ("x", "y")
    assert s["Parent"] == 0.5
    assert s["Knowledge"] == 0.625
    assert s["Atomic"] is None
    assert pair("JC", p=None)["Knowledge"] is None
    assert pair("JC", p=None)["Parent"] == 1


@pytest.mark.parametrize("task", ["CI", "SC"])
def test_common_minimum_of_available_targets(task):
    s = pair(task)
    assert s["unit"] == ("x",)
    assert s["Knowledge"] == 0.5
    assert pair(task, second=0)["Knowledge"] == 0
    assert pair(task, p=None)["Knowledge"] == 0.75
    assert pair(task, first=None, second=None)["Knowledge"] is None


def test_overall_pools_concepts_and_pairs_before_rounding():
    def sample(n, task, unit, value):
        return {**pair("JC"), "prompt_id": str(n), "task": task,
                "unit": unit, "Knowledge": value, "HPSv3": 11.25}

    rows = [sample(1, "CR", ("a",), 1), sample(2, "CI", ("a",), 0),
            sample(3, "SC", ("a",), 0), sample(4, "SC", ("b",), 1),
            sample(5, "JC", ("c", "d"), 0.5), sample(6, "CI", ("e",), None)]
    report = aggregate(rows)
    assert report["knowledge_units"] == 3
    assert report["Overall"] == pytest.approx((1 / 3 + 1 + 0.5) * 100 / 3)
    assert report["tasks"]["SC"]["Knowledge"] == 50
    assert report["tasks"]["CI"]["Knowledge"] == 0
    assert report["tasks"]["CI"]["units"]["Knowledge"] == 1
    assert report["HPSv3"] == 11.25
    assert macro(rows, "Style") == (None, 0)


def test_common_repeated_primary_has_equal_weight():
    rows = [dict(pair("CI"), prompt_id=str(i), Knowledge=1.0) for i in range(5)]
    rows.append(dict(pair("SC"), prompt_id="other", unit=("z",), Knowledge=0))
    assert aggregate(rows)["Overall"] == 50


@pytest.mark.parametrize("score,kind", [(-1, "parent"), (5, "knowledge"), (2, "relation"),
                                          (False, "object_presence"), (float("nan"), "hpsv3")])
def test_invalid_scales(score, kind):
    with pytest.raises(ValueError):
        raw_score(rating(score), kind)
