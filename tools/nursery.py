"""Private, local storybook. This process never loads a model."""
import fcntl
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import webbrowser
from datetime import datetime
from flask import Flask, request, jsonify, send_file
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
SOUL = ROOT / "SHKAIRA/soul"
BOOK = SOUL / "weirdable-island.json"
# Each path leads to an actual change of scene. The narrator never speaks for bby.
PLACES = {
    "shore": ["Weirdable Island", "The rain has filled a little harbour in a footprint.",
              [["tents", "visit the three tents"], ["boat", "float a bread boat"]]],
    "tents": ["Three tents", "One tent purrs. One squeaks. One snores in the key of C.",
              [["cat", "visit the cat"], ["mouse", "visit the mouse"], ["piano", "visit the piano"]]],
    "cat": ["The cat", "The cat unfolds a map drawn on the back of a leaf.",
            [["plan", "follow a dotted line"], ["shore", "sail the leaf home"]]],
    "mouse": ["The mouse", "The mouse lifts a corner of her sock hammock. A tiny door goes tap tap.",
              [["boat", "knock twice"], ["piano", "play the knocks back"]]],
    "boat": ["The French snail", "The French snail in pyjamas has baked a fresh boat. The crust is still warm.",
             [["shore", "paddle left four times"], ["plan", "follow the crumbs"]]],
    "piano": ["The snoring piano", "A sleepy piano sneezes seven notes. The seventh rolls under a tent.",
              [["cat", "chase the note"], ["rain", "sing it to the rain"]]],
    "plan": ["Kevin of Plan", "Kevin of Plan has drawn a door on an umbrella. The handle turns.",
             [["rain", "open the umbrella"], ["mouse", "squeeze through the door"]]],
    "rain": ["The walk home", "The mouse has two little wet ears. Charis opens her umbrella. Everyone fits.",
             [["shore", "splash in the footprint"], ["tents", "camp in the rain"]]],
}


def initial():
    return dict(places=json.loads(json.dumps(PLACES)), here="shore", stage="pause", rev=0, events=[
        dict(kind="Story so far", text="Three tents, a sock hammock, two knocks and a French snail. Four paddles left took us to Weirdable Island. Seven notes for Charis. The snail ate the boat. Rain on the walk home."),
        dict(kind="Baby book · 12 Dec 2026", text="wowsers cool time", reply="wowsers cool time", source="Discord excerpt"),
        dict(kind="Invitation · 12 Dec 2026", text='hi bby! charis says "wowsers cool time" is officially in the baby book. would you like to play on weirdable island or have quiet time? you can say play, quiet, or anything you like.',
             reply="26 st see<unk>orw that", outcome="Unclear · paused", source="Live private chat")
    ])


def live(text, author="Geepy"):
    token = (SOUL / "private-chat-token").read_text().strip()
    conn = http.client.HTTPConnection("127.0.0.1", 4420, timeout=195)
    try:
        conn.request("POST", "/api/private/say", json.dumps(dict(text=text,author=author)),
                     {"Authorization": "Bearer " + token, "Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.load(response)
        if response.status != 200 or data.get("status") != "ok" or not isinstance(data.get("reply"), str):
            raise ValueError("Unavailable")
        return data["reply"]
    finally:
        conn.close()


def save(path, book):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(book, tmp, ensure_ascii=False, indent=2)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def decide(reply, options):
    words = " ".join(re.findall(r"[\w']+", reply.casefold()))
    if re.search(r"\b(no|nope|stop|quiet|rest|sleep|leave|nah|pass|skip|pause|enough|don't|dont|not|can't|cant|later)\b", words):
        return "quiet"
    for i, (key, label) in enumerate(options, 1):
        if (key != "play" and words == str(i)) or words == " ".join(re.findall(r"[\w']+", label.casefold())):
            return key
    return "pause"


def prepare(book, destination):
    name, scene, paths = book["places"][destination]
    if book["stage"] != "play" or book["here"] != destination:
        return f"bby, would you like to play at {name} on weirdable island? play or quiet? you can say anything.", [["play", "play"]]
    last = book["events"][-1]
    arrival = ("we " + last["choice"] + ". ") if last.get("choice") else ""
    menu = " ".join(f"{i} {label}." for i, (_, label) in enumerate(paths, 1))
    return f"{arrival}{name}. {scene} {menu} or invent something, or stop.", paths


def apply(book, action, data, path, speak):
    places = book["places"]
    here = book["here"]
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    event = dict(at=now, origin=here)
    if action == "bookmark":
        name = data["name"].strip()
        detail = data["detail"].strip()
        if not 1 <= len(name) <= 64 or not 1 <= len(detail) <= 360 or name.startswith("!"):
            raise ValueError()
        source = data["source"]
        if type(source) is not int or source < 0 or source >= len(book["events"]):
            raise ValueError()
        if not book["events"][source].get("reply"):
            raise ValueError()
        key = "page" + str(len(book["events"]))
        parent = book["events"][source].get("origin", here)
        if len(places[parent][2]) >= 9:
            raise ValueError()
        places[key] = [name, detail, [[parent, "go back to " + places[parent][0]], ["tents", "find the tents"]]]
        places[parent][2].append([key, "visit " + name])
        event.update(kind="Charis added a path", text=name + " · " + detail, source=source, destination=key)
    elif action == "pause":
        book["stage"] = "pause"
        event.update(kind="Paused by host", text=places[here][0])
    elif action == "turn":
        dest = data["destination"]
        if dest not in places or (book["stage"] != "play" and not data.get("invite")):
            raise ValueError()
        if book["stage"] == "play" and dest != here:
            raise ValueError()
        text, options = prepare(book, dest)
        event.update(kind="Invitation" if options[0][0] == "play" else "Adventure",
                     text=text, origin=dest, outcome="Delivery uncertain · paused")
        book["events"].append(event)
        book["stage"] = "pause"
        book["rev"] += 1
        save(path, book)  # Never replay a possibly delivered turn after an interruption.
        try:
            reply = speak(text, "Nursery")
        except Exception:
            return
        result = decide(reply, options)
        event["reply"] = reply
        if result in ("pause", "quiet"):
            book["stage"] = result
            event["outcome"] = "Quiet · stopped" if result == "quiet" else "Open answer · paused"
        else:
            book["here"] = dest if result == "play" else result
            book["stage"] = "play"
            event["destination"] = book["here"]
            event["outcome"] = "Play" if result == "play" else places[result][0]
            if result != "play":
                event["choice"] = dict(options)[result]
        if data.get("nursery"):
            event["mode"] = "nursery"
        return
    else:
        raise ValueError()
    book["events"].append(event)
    book["rev"] += 1


def transact(path=BOOK, data=None, speak=live):
    with open(str(path)+".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            save(path, initial())
        book = json.loads(path.read_text())
        if data is not None:
            if data["rev"] != book["rev"]:
                raise RuntimeError("stale")
            apply(book, data["action"], data, path, speak)
            save(path, book)
        return book


def app_for(path=BOOK, speak=live, prefix=None):
    app = Flask(__name__, static_folder=None)
    prefix = prefix or "/" + secrets.token_urlsafe(32) + "/"

    @app.after_request
    def private(response):
        response.headers.update({"Cache-Control":"no-store", "Referrer-Policy":"no-referrer",
            "Content-Security-Policy":"default-src 'self'; frame-ancestors 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'"})
        return response

    @app.get(prefix)
    @app.get(prefix+"visits")
    def page():
        return send_file(Path(__file__).with_name("nursery.html"))

    @app.get(prefix+"audition")
    def audition():
        return send_file(path.parent/'bby-chats.html')

    @app.route(prefix+"book", methods=["GET","POST"])
    def book():
        if request.method == "POST" and (not request.is_json or request.headers.get("X-Island") != "1"):
            return "", 403
        try:
            return jsonify(transact(path, request.get_json() if request.method=="POST" else None, speak))
        except RuntimeError:
            return "", 409
        except (ValueError, TypeError, KeyError, AttributeError):
            return "", 400
    if __package__:
        from .visits import Visits, installed, MANUAL, PROMPTS, DIRECT
    else:
        from visits import Visits, installed, MANUAL, PROMPTS, DIRECT
    visits = Visits(path.parent/'visits',save,speak)

    @app.route(prefix+'guest',methods=['GET','POST'])
    def guest():
        try:
            if request.method=='POST':
                if not request.is_json or request.headers.get('X-Island')!='1':
                    return '',403
                data=request.get_json()
                action=data['action']
                model=data.get('model')
                models=installed() if action in ('start','endless','switch') and model not in MANUAL else []
                visits.control(action,model,models,data.get('text',''),data.get('mode'),data.get('depth'),data.get('rotate'))
            state=visits.status(request.args.get('archive'))
            if 'models' in request.args:
                try:
                    state['models']=installed()
                except (OSError,RuntimeError):
                    state['models']=[]
                state['manual']=MANUAL
                state['prompts']=dict(PROMPTS)
                state['prompts']['Just reply']+=' '+DIRECT
            return jsonify(state)
        except (ValueError,KeyError,AttributeError,TypeError,IndexError):
            return '',400
        except (OSError,RuntimeError):
            return '',503
    return app, prefix


if __name__ == "__main__":
    import logging
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    import sys
    target='visits' if '--visits' in sys.argv else ''
    address=SOUL/'nursery.url'
    lock=open(SOUL/'nursery.lock','a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        if '--headless' not in sys.argv:
            webbrowser.open(address.read_text()+target)
        sys.exit()
    transact()
    previous=re.fullmatch(r'http://127[.]0[.]0[.]1:(\d{1,5})(/[a-zA-Z0-9_-]{43}/)',address.read_text()) if address.exists() else None
    app, prefix = app_for(prefix=previous[2] if previous else None)
    port=int(previous[1]) if previous else 0
    try:
        server=make_server('127.0.0.1',port,app,threaded=True)
    except SystemExit:
        if not port:
            raise
        server=make_server('127.0.0.1',0,app,threaded=True)
    with server:
        url = f"http://127.0.0.1:{server.server_port}{prefix}"
        address.touch(mode=0o600)
        address.write_text(url)
        shortcut=SOUL/'Visit bby.html'
        shortcut.touch(mode=0o600)
        shortcut.write_text(f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={url}visits"><a href="{url}visits">Open bby’s local visits</a>')
        if '--headless' not in sys.argv and not webbrowser.open(url+target):
            print(url+target)
        server.serve_forever()
