import json
from types import SimpleNamespace
from utils.unk_observer import record


def test_distinguish_literal_and_sample(tmp_path):
    tutor = SimpleNamespace(librarian=SimpleNamespace(tokenToIndex={"<UNK>": 0}),
                            model=SimpleNamespace(_cached_tau=.8), predicted_stream_rgb=(1,2,3))
    ids = [344,0,103]
    record(tutor, "chat", ids, "private<UNK>", [42], directory=tmp_path)
    record(tutor, "chat", [26,1452,28], "<unk>", [0], directory=tmp_path)
    tutor.token_event_history = [dict(token_id=i,rgb=dict(r=3,g=4,b=5),
                                      stats=dict(token_loss=4)) for i in ids]
    record(tutor, "lesson", ids, "private<UNK>", [42], targets=[1,0,1], directory=tmp_path)
    rows = "".join(p.read_text() for p in sorted(tmp_path.glob("*.jsonl")))
    assert ids == [344,0,103] and "private" not in rows and "1452" not in rows
    a,b,c = map(json.loads,rows.splitlines())
    assert a["zero"] == [1] and not a["literals"] and not a["input_zero"]
    assert not b["zero"] and b["literals"] == b["input_zero"] == 1
    assert c["matched_zero"] == 1 and c["hit_context"] == [[1,3,4,5,4]]
    record(tutor, "chat", ids, "x", [], directory=next(tmp_path.glob("*.jsonl")))
