from tools.nursery import transact, app_for
import pytest


def test_journey(tmp_path):
    path = tmp_path / "book"
    prompts = []
    def turn(answer):
        state = transact(path)
        data = dict(action="turn", rev=state["rev"], destination=state["here"], invite=True)
        def speak(text,author):
            assert author=="Nursery"
            prompts.append(text)
            return answer
        return transact(path, data, speak)
    assert turn("26 st see<unk>orw that")["stage"] == "pause"
    assert turn("play!")["stage"] == "play"
    assert turn("1")["here"] == "tents"
    assert turn("2.")["here"] == "mouse"
    state = turn("no! 1")
    assert "sock hammock" in prompts[-1]
    assert state["here"] == "mouse" and state["stage"] == "quiet"
    with pytest.raises(ValueError):
        transact(path,dict(rev=state["rev"], action="turn",destination="mouse"),lambda *_:pytest.fail())
    assert turn("play")["stage"] == "play"
    state = turn("lieutenant teapot")
    assert state["stage"] == "pause"
    transact(path, dict(rev=state["rev"], action="bookmark",source=len(state["events"])-1,
                        name="Lt Teapot", detail="A little boat whistles."), lambda *_:pytest.fail())
    assert turn("play")["stage"] == "play"
    assert turn("3")["here"].startswith("page")
    turn("quiet")
    assert "A little boat whistles." in prompts[-1]
    assert transact(path)["events"][-1]["reply"] == "quiet"


def test_no_replay(tmp_path):
    app, base = app_for(tmp_path/"book", lambda *_: (_ for _ in ()).throw(TimeoutError()))
    client = app.test_client()
    path = base+"book"
    assert client.get(path).json["stage"] == "pause"
    data = dict(rev=0,action="turn",destination="shore",invite=True)
    assert client.post(path,json=data).status_code == 403
    headers = {"X-Island":"1"}
    assert client.post(path,json=data,headers=headers).json["stage"] == "pause"
    assert client.post(path,json=data,headers=headers).status_code == 409


def test_headless_duplicate_never_opens_browser(monkeypatch,tmp_path):
    import fcntl
    import runpy
    import sys
    import webbrowser
    from pathlib import Path
    from tools import nursery

    def locked(*args):
        raise BlockingIOError

    def unexpected(*args):
        pytest.fail('headless launch attempted to open a tab')

    monkeypatch.setattr(fcntl,'flock',locked)
    monkeypatch.setattr(webbrowser,'open',unexpected)
    monkeypatch.setattr(sys,'argv',['nursery.py','--headless'])
    monkeypatch.setattr(Path,'read_text',unexpected)
    monkeypatch.setattr('builtins.open',lambda *args,**kwargs: (tmp_path/'lock').open('a'))
    with pytest.raises(SystemExit):
        runpy.run_path(nursery.__file__,run_name='__main__')
