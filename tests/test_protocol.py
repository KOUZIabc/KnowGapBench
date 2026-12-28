from copy import deepcopy
import json
from pathlib import Path

import pytest

from knowgapbench.data import eligible
from knowgapbench.judge import build_questions, parse_reply
from knowgapbench.scoring import score_prompt
from scripts.verify_release import audit_text, check_dataset


def test_complete_inventories_and_templates(knowledge, common):
    for data in (knowledge, common):
        check_dataset(data)


def test_independent_conversations(knowledge):
    row = next(r for r in knowledge.select("JC")
               if any(c["category"] == "relation" for c in r["atomic_claims"]))
    questions = list(build_questions(knowledge, row, Path("generated.png"), Path("refs")))
    identities = [q for q in questions if q.category == "knowledge"]
    assert len(identities) == 2 and identities[0].reference != identities[1].reference
    for q in questions:
        messages = q.messages()
        assert [m["role"] for m in messages] == ["system", "user"]
        parts = messages[1]["content"]
        images = [p for p in parts if p["type"] == "image"]
        assert len(images) == (2 if q.category == "knowledge" else 1)
        assert images[-1]["image"] == "generated.png"
        assert row["prompt"] not in q.text
        assert row["prompt_id"] not in q.text
        assert "$" not in q.text
        if q.category == "knowledge":
            assert "reference_pixels_provided" in q.text
            assert images[0]["max_pixels"] < images[1]["max_pixels"]
        if q.category == "relation":
            assert "independent cues" in q.text and "with the stated direction" in q.text


def test_non_entity_has_no_parent_and_no_invented_definition(knowledge):
    row = next(r for r in knowledge.prompts.values() if r["evaluation_family"] == "works_ip")
    tasks = list(build_questions(knowledge, row, Path("generated.png"), Path("refs")))
    assert all(q.category != "parent" for q in tasks)
    assert "Not provided" in next(q.text for q in tasks if q.category == "knowledge")
    scores = score_prompt(row, {q.claim_id: {"status": "scored", "score": 4} for q in tasks})
    assert scores["Knowledge"] == 1 and scores["Parent"] is None


@pytest.mark.parametrize("field,value", [("confidence", 0.69), ("status", "ambiguous"),
                                          ("target_is_main_subject", False), ("parent_status", "uncertain")])
def test_audit_failures(field, value, tiny):
    data, row, ref, folder = tiny
    ref = deepcopy(ref)
    ref["audit"].update(status="partial", confidence=0.70)
    assert eligible(ref)
    ref["audit"][field] = value
    assert not eligible(ref)
    data.references[ref["concept_id"]] = ref
    with pytest.raises(ValueError, match="Ineligible"):
        list(build_questions(data, row, Path("x.png"), folder))


def test_parse_reply():
    raw = json.dumps({"score": 3, "confidence": 0.8, "status": "scored", "reference_use": "used"})
    assert parse_reply("reasoning</think>" + raw, "knowledge")["score"] == 3
    with pytest.raises(ValueError, match="binary"):
        parse_reply(raw, "attribute_binding")
    with pytest.raises(ValueError):
        parse_reply("invalid", "parent")
    value = parse_reply('{"status":"not_judgeable","score":0,"confidence":0.2}', "parent")
    assert value["score"] is None


@pytest.mark.parametrize("text", [chr(0x4E00), chr(0xFF01), chr(0x3001), "s" + "k" + "-example",
                                  "/" + "mnt" + "/data", ".".join(["10", "2", "3", "4"])])
def test_release_scanner_rejects_disallowed_text(text):
    with pytest.raises(ValueError):
        audit_text(text, "fixture")
