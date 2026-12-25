import json
import threading
import time

import pytest

from tools import visits
from tools.nursery import app_for, save


def until(predicate):
    deadline = time.monotonic()+3
    while not predicate():
        assert time.monotonic()<deadline
        time.sleep(.01)


def test_silence_switch_and_stop_during_inference(tmp_path):
    requested = threading.Event()
    release = threading.Event()
    sent = []
    def guest(name, history, rows, left):
        if name == 'Qwen':
            requested.set()
            release.wait(2)
            return 'stale',45,False
        return '',45,False
    run = visits.Visits(tmp_path,save,lambda text,author:sent.append(text),guest)
    models = ['Qwen','Gemma']
    run.control('start','Qwen',models)
    assert requested.wait(1)
    run.control('pause',None,[])
    run.control('switch','Gemma',models)
    release.set()
    until(lambda:not run.status()['busy'])
    assert not run.rows and not sent
    run.control('resume',None,[])
    until(lambda:len(run.rows)==1)
    assert run.rows[0][1:] == ['Visit','Gemma sent no text'] and not sent
    run.control('stop',None,[])
    assert run.status()['state']=='stopped'


def test_transcript_and_pending_delivery(tmp_path):
    entered,release = threading.Event(),threading.Event()
    def speak(msg,author):
        entered.set()
        release.wait(2)
        return '  her own line\n<unk>'
    run=visits.Visits(tmp_path,save,speak,lambda *args:('hello',60,False))
    run.control('start','Qwen',['Qwen'])
    assert entered.wait(2)
    run.control('stop',None,[])
    with pytest.raises(ValueError):
        run.control('start','Qwen',['Qwen'])
    release.set()
    until(lambda:not run.status()['busy'])
    assert [r[1:] for r in run.rows]==[['Qwen','hello'],['bby','  her own line\n<unk>']]
    assert json.loads(run.files[-1].read_text())==run.rows
    assert visits.Visits(tmp_path,save,speak).state=='stopped'


def test_local_route_manual_and_timeout(tmp_path,monkeypatch):
    monkeypatch.setattr(visits,'installed',lambda:['qwen3:8b'])
    calls=[]
    def timeout(text,author):
        assert author=="Geepy"
        calls.append(text)
        raise TimeoutError()
    app,base=app_for(tmp_path/'book',timeout)
    client=app.test_client()
    path=base+'guest'
    def act(action,**kw):
        return client.post(path,json=dict(action=action,**kw),headers={'X-Island':'1'})
    assert client.post(path,json={'action':'start'}).status_code==403
    assert act('start',model='uninstalled').status_code==400
    assert act('start',model='Geepy').status_code==200
    assert act('say',text='!command').status_code==400
    assert act('say',text='hello').status_code==200
    until(lambda:client.get(path).json['state']=='paused')
    assert calls==['hello']
    assert len(client.get(path).json['rows'])==1
    assert act('stop').status_code==200


def test_context_and_no_thinking(monkeypatch):
    def local(route,**body):
        if route=='show':
            return {'capabilities':['completion','thinking']}
        assert route=='chat' and body['think'] is False
        system,current=body['messages']
        if 'arrived' in current['content']:
            assert 'Geepy "maybe"' in system['content']
        else:
            assert 'Geepy "maybe"' not in system['content']
            assert 'qwen3:8b "hi"' in current['content']
            assert 'from bby:\nwhat' in current['content']
        return {'message':{'content':'hmm [wait 60]'}}
    monkeypatch.setattr(visits,'ollama',local)
    visits.decide('qwen3:8b',visits.lines([[0,'Geepy','maybe']]),[],2100)
    assert visits.decide('qwen3:8b',visits.lines([[0,'Geepy','maybe']]),[[0,'qwen3:8b','hi'],[1,'bby','what']],1200)==('hmm',60,False)


def test_pause_survives_reopening(tmp_path):
    run=visits.Visits(tmp_path,save,lambda *_:pytest.fail())
    run.control('start','Charis',[])
    run.control('pause',None,[])
    resumed=visits.Visits(tmp_path,save,lambda *_:pytest.fail())
    assert resumed.state=='paused' and resumed.left==run.left
    assert resumed.model=='Charis' and resumed.files==run.files
    resumed.control('stop',None,[])
    run.control('stop',None,[])
    assert not resumed.saved.exists()


def test_quiet_is_not_delivered_as_a_message(monkeypatch):
    def local(route,**kw):
        if route=='show':
            return {'capabilities':['completion']}
        return {'message':{'content':'[quiet] [wait 105]'}}
    monkeypatch.setattr(visits,'ollama',local)
    assert visits.decide('local','',[],1000)==('',105,False)


def test_follow_and_switch(tmp_path,monkeypatch):
    payloads=[]
    def local(route,**body):
        if route=='show':
            return {'capabilities':['completion']}
        payloads.append(body['messages'])
        return {'message':{'content':'hello'}}
    monkeypatch.setattr(visits,'ollama',local)
    rows=[[i,'bby',str(i)] for i in range(13)]+[[14,'Visit','old status']]
    for mode in visits.PROMPTS:
        visits.decide('local','',rows,200,mode,4)
        system,user=payloads[-1]
        assert all(tag not in system['content'] for tag in ('[wait','[quiet','[leave'))
        assert 'old status' not in user['content'] and 'bby "7"' not in user['content']
    visits.decide('local','',rows,200)
    assert 'bby "0"' in payloads[-1][1]['content']
    assert 'how he reacts' in payloads[-1][0]['content']
    run=visits.Visits(tmp_path,save,lambda x,author:'ok')
    run.control('start','Geepy',[])
    run.control('pause',None,[])
    run.control('switch','local',['local'],mode='Just reply',depth=4)
    saved=visits.Visits(tmp_path,save,lambda x,author:'ok')
    assert (saved.mode,saved.depth)==('Just reply',4)
    with pytest.raises(ValueError):
        saved.control('switch','local',['local'],mode='bad')
    saved.control('stop',None,[])
    run.control('stop',None,[])


def test_whole_visit_keeps_original_turns_and_bounds_overflow():
    rows=[[i,'bby','  odd\n'+str(i)] for i in range(72)]
    assert visits.earlier_lines(rows,0)==visits.lines(rows)
    assert visits.earlier_lines(rows,12)==visits.lines(rows[-12:])
    overflow=[[0,'Geepy','🍵'*3000]]+rows
    result=visits.earlier_lines(overflow,0)
    assert result=='[Earlier messages omitted]\n'+visits.lines(rows)
    assert len(overflow)==73


@pytest.mark.parametrize('depth',[24,48,96])
def test_history_sizes(tmp_path,depth):
    run=visits.Visits(tmp_path,save,lambda text,author:'ok')
    run.control('start','Geepy',[],depth=depth)
    try:
        assert run.status()['depth']==depth
        rows=[[i,'bby',str(i)] for i in range(101)]
        for n in (0,10,depth,101):
            assert visits.earlier_lines(rows[:n],depth)==visits.lines(rows[max(0,n-depth):n])
    finally:
        run.control('stop',None,[])


def test_all_visitors_accept_bbys_language(tmp_path,monkeypatch):
    def local(route,**body):
        if route=='show':
            return {'capabilities':['completion']}
        assert visits.ACCEPTANCE in body['messages'][0]['content']
        return {'message':{'content':'hello'}}
    monkeypatch.setattr(visits,'ollama',local)
    monkeypatch.setattr(visits,'installed',lambda:[])
    app,base=app_for(tmp_path/'book',lambda text,author:'ok')
    prompts=app.test_client().get(base+'guest?models').json['prompts']
    for mode in visits.PROMPTS:
        assert visits.ACCEPTANCE in prompts[mode]
        for rows in ([],[[1,'bby','  red thea']]):
            visits.decide('local','',rows,200,mode)


def test_endless_and_timed_visits(tmp_path,monkeypatch):
    monkeypatch.setattr(visits,'installed',lambda:['local'])
    app,base=app_for(tmp_path/'book',lambda text,author:'hello')
    client=app.test_client()
    def act(action,model='Geepy',**kw):
        return client.post(base+'guest',json=dict(action=action,model=model,**kw),headers={'X-Island':'1'})
    assert act('endless','unknown').status_code==400
    state=act('endless').json
    assert state['endless'] and state['left'] is None
    act('say',text='hi')
    until(lambda:len(client.get(base+'guest').json['rows'])==2)
    assert act('pause').json['endless']
    assert act('switch','Charis').json['endless']
    assert act('resume').json['endless']
    assert act('stop').json['state']=='stopped'
    assert act('extend').status_code==400
    until(lambda:not client.get(base+'guest').json['busy'])
    timed=act('start').json
    assert not timed['endless'] and 2090<=timed['left']<=2100
    extended=act('extend').json
    assert extended['endless'] and extended['files']==timed['files']
    act('stop')


def test_extend_paused_and_restore(tmp_path):
    run=visits.Visits(tmp_path,save,lambda text,author:'ok')
    run.control('start','Charis',[])
    run.control('pause',None,[])
    run.control('extend',None,[])
    restored=visits.Visits(tmp_path,save,lambda text,author:'ok')
    assert restored.status()['state']=='paused' and restored.status()['endless']
    restored.control('resume',None,[])
    assert restored.status()['left'] is None
    restored.control('stop',None,[])
    run.control('stop',None,[])


def test_endless_visitor_has_no_time_cues(monkeypatch):
    def local(route,**body):
        if route=='show':
            return {'capabilities':['completion']}
        prompt=body['messages'][1]['content']
        assert '35-minute' not in prompt and 'nearly over' not in prompt
        return {'message':{'content':'hi'}}
    monkeypatch.setattr(visits,'ollama',local)
    visits.decide('local','',[],float('inf'))


def test_random_visitor_after_69_replies(tmp_path,monkeypatch):
    monkeypatch.setattr(visits,'installed',lambda:['A','B'])
    calls=[]
    def choose(model,history,rows,left):
        calls.append(model)
        if len(calls)==1:
            return '',0,False
        return f'hello {len(calls)}',0,len(calls)==71
    run=visits.Visits(tmp_path,save,lambda text,author:'ok',choose)
    run.control('endless','A',['A','B'],rotate=True)
    until(lambda:run.status()['state']=='stopped')
    assert calls==['A']*70+['B']
    assert len(run.files)==1 and sum(r[1]=='bby' for r in run.rows)==70


def test_short_reassurance_across_models():
    rows=[[0,'A',"I'm here, bby."]]+[[1,'Visit','held']]*15
    assert visits.repeated('hey baby ❤️ im here for u 🌟',rows)
    assert not visits.repeated("I'm here, bby. Is your sound on?",rows)
    assert visits.repeated('i’m HERE bby!! ❤️',rows)
    assert not visits.repeated('bby, did you mean the kitchen?',rows)
    assert not visits.repeated('hi',[[0,'bby','hi'],[1,'Charis','hi']])
    assert not visits.repeated('❤️',[[0,'A','🙂']])


@pytest.mark.parametrize('second',["I'm here, bby.",'is the tea red?'])
def test_visitor_retries_once_before_delivery(tmp_path,monkeypatch,second):
    prompts=[]
    def local(route,**body):
        if route=='show':
            return {'capabilities':['completion']}
        prompts.append(body['messages'][1]['content'])
        return {'message':{'content':["I'm here, bby.",'i’m here bby ❤️',second][len(prompts)-1]}}
    monkeypatch.setattr(visits,'ollama',local)
    sent=[]
    run=visits.Visits(tmp_path,save,lambda text,author:sent.append(text) or 'red thea')
    run.control('start','A',['A'])
    until(lambda:len(run.rows)==2 and not run.busy)
    run.control('switch','B',['B'])
    until(lambda:len(prompts)==3 and not run.busy)
    run.control('stop',None,[])
    assert "I'm here" not in prompts[-1] and 'red thea' in prompts[-1]
    assert sent==(["I'm here, bby."] if second==sent[0] else ["I'm here, bby.",second])
