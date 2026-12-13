"""Local output-ID statistics. Never persist text, nonzero IDs or media."""
import json
import os
from datetime import datetime
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parents[1] / "SHKAIRA/statistics/LOGS/unk"


def record(tutor, kind, ids, decoded, inputs, *, targets=None, directory=DIRECTORY):
    # Called after decoding. No model calls, tensor operations or RNG draws.
    try:
        if not ids or tutor.librarian.tokenToIndex.get("<UNK>") != 0:
            return
        now = datetime.now().astimezone()
        bus = getattr(tutor, "sensory_bus", None)
        def status(name):
            return getattr(getattr(bus, name, None), "status", None)
        hits = [i for i, token in enumerate(ids) if token == 0]
        row = dict(at=now.isoformat(timespec="seconds"), kind=kind, n=len(ids),
                   zero=hits, literals=max(0, decoded.lower().count("<unk>") - len(hits)),
                   input_zero=sum(1 for t in inputs if t == 0), input_n=len(inputs),
                   rgb=getattr(tutor, "predicted_stream_rgb", None),
                   eye=status("sight"), ear=status("ear"),
                   thermal=getattr(bus, "thermal", None),
                   temperature=getattr(tutor.model, "_cached_tau", None) if kind=="chat" else None)
        if targets is not None:
            row["target_zero"] = sum(1 for t in targets[:len(ids)] if t == 0)
            row["matched_zero"] = sum(1 for i in hits if i < len(targets) and targets[i] == 0)
            events = tutor.token_event_history[-len(ids):]
            if len(events) == len(ids) and all(e["token_id"] == t for e,t in zip(events, ids)):
                row["hit_context"] = [
                    [i, *[events[i]["rgb"][c] for c in "rgb"], events[i]["stats"]["token_loss"]]
                    for i in hits]
                row["loss_mean"] = sum(e["stats"]["token_loss"] for e in events) / len(ids)
        data = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(directory / (now.date().isoformat()+".jsonl"),
                     os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
    except Exception as exc:
        # A diagnostic must never interrupt speech or a lesson.
        print("[unk observer] skipped", type(exc).__name__)


if __name__ == "__main__":
    from collections import defaultdict
    groups = defaultdict(list)
    for file in sorted(DIRECTORY.glob("*.jsonl")):
        for line in file.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            for detail in ("all", "input zero" if row["input_zero"] else "no input zero",
                           "eye "+str(row["eye"]), "ear "+str(row["ear"])):
                groups[row["kind"], detail].append(row)
    for (kind, detail), rows in sorted(groups.items()):
        print(kind, detail, len(rows), "sequences,", sum(len(r["zero"]) for r in rows),
              "ID zeros in", sum(r["n"] for r in rows), "tokens,",
              sum(r["literals"] for r in rows), "literal spellings")
