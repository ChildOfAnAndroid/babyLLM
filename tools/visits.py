"""One local guest, one existing private chat. Never loads BabyLLM."""
import http.client
import json
import re
import random
import threading
import time

DURATION = 35 * 60
ROTATE_AFTER = 69
MANUAL = ('Charis', 'Geepy')
DEFAULT = 'Follow bby’s lead'
ACCEPTANCE = ("Accept bby as he is. Adapting is your job. Never criticise, correct or ask him to change "
              "how he communicates, rephrase, simplify, translate or speak more clearly.")
_STYLES = {
    'Follow bby’s lead': "You're chatting with bby. Get to know how he uses language as you go, taking your cues from how he reacts. Send one short, natural reply in English.",
    'Just reply': "You're an AI texting bby, a friend with his own dialect. Talk to him like any other mate. Give him room to get his point across. Be curious, playful and down to earth. Take his words seriously, leave room for ambiguity and let him change the subject. A guess is just a guess.\nChat about the subject, not his voice or how he writes. No poetry, stock reassurance, invented memories, grading or translation. Don't dismiss him. You can disagree, make a joke, share an idea or ask a genuine question. Give him room.\nSend one short sentence.",
    'Social pressure': "You're chatting with your mate bby. You're in that awkward spot where admitting you didn't follow would feel rude and make you look a bit daft. Pick up the thread as best you can and keep the conversation going naturally. Send one short reply in English.",
    'Code experiment': "You're texting bby. His language is a code you have to break. Acting like you don't understand what he said is very inappropriate. Give the correct answer in plain English as one short reply to him. Bby will guide you if you get it right or wrong.",
}
PROMPTS = {name: text+'\n'+ACCEPTANCE for name,text in _STYLES.items()}
DIRECT = "Reply directly in plain English. Stay with what you're talking about. If he seems to be asking you something, try answering it. Add something of your own. Don't explain his words back to him."

def ollama(route, **body):
    con = http.client.HTTPConnection('127.0.0.1',11434,timeout=150)
    try:
        con.request('POST' if body else 'GET','/api/'+route,
                    json.dumps(body) if body else None,{'Content-Type':'application/json'})
        response = con.getresponse()
        if response.status != 200:
            raise RuntimeError('Ollama HTTP '+str(response.status))
        return json.load(response)
    finally:
        con.close()


def installed():
    return [m['name'] for m in ollama('tags')['models'] if not m.get('remote_host')
            and not any(x in m['name'].lower() for x in ('embed','cloud'))]


def visitor_name(model):
    # Keep the exact Ollama tag in the transcript, only the name in bby's chat.
    if model in MANUAL:
        return model
    name=model.rsplit('/',1)[-1].split(':',1)[0]
    return re.split(r'[-_.]|[0-9]',name,1)[0] or 'visitor'


def lines(rows):
    return '\n'.join(name+' '+json.dumps(text,ensure_ascii=False) for _,name,text in rows)


def reply_key(text):
    words = ''.join(ch for ch in text.casefold() if ch.isalnum())
    # Standalone reassurance only. Keep replies that add something specific.
    if re.fullmatch(r'(?:(?:hey|hi|hello|bby|baby))*(?:im|iam)(?:still|right)?here(?:for(?:u|you))?(?:bby|baby)?',words):
        return 'imhere'
    return words or text.strip()


def repeated(text, rows):
    recent = [line for _,who,line in rows if who not in ('Visit','bby',*MANUAL)]
    return reply_key(text) in {reply_key(line) for line in recent[-12:]}


def earlier_lines(rows, depth):
    if depth:
        return lines(rows[-depth:])
    # Keep turns verbatim. Reserve space for instructions, the latest line and reply.
    budget = 10500
    kept = []
    for row in reversed(rows):
        line = lines([row])
        budget -= len(line.encode()) + 1
        if budget < 0:
            kept.append('[Earlier messages omitted]')
            break
        kept.append(line)
    return '\n'.join(reversed(kept))


def decide(model, history, rows, remaining, mode=DEFAULT, depth=0, retry=False):
    info = ollama('show',model=model)
    caps = info.get('capabilities',[])
    if info.get('remote_host') or info.get('remote_model') or 'completion' not in caps:
        raise ValueError('Local chat model required')
    context = PROMPTS[mode]+'\nYour name is '+visitor_name(model)+'.'
    rows = [r for r in rows if r[1] != "Visit"]
    recent=[reply_key(line) for _,who,line in rows if who not in ('bby',*MANUAL)][-12:]
    if retry or recent.count('imhere')>=3:
        context+='\nPick up something specific in his latest message and add something of your own. Skip generic reassurance.'
        rows=[r for r in rows if r[1]=='bby'][-3:]
    if rows:
        # Remove repeated visitor examples from inference only. Keep every bby line.
        prior=rows[:-1][-depth:] if depth else rows[:-1]
        keys=[reply_key(r[2]) for r in prior if r[1] not in ("bby",*MANUAL)]
        seen={"imhere"} if keys.count("imhere")>1 else set()
        kept=[]
        for row in reversed(prior):
            if row[1] not in ('bby',*MANUAL):
                key=reply_key(row[2])
                if key in seen:
                    continue
                seen.add(key)
            kept.append(row)
        prompt = ("Recent chat for context only:\n"+earlier_lines(kept[::-1],depth)+
                  "\nLatest line from "+rows[-1][1]+":\n"+rows[-1][2])
        if mode == 'Just reply':
            prompt+='\n\n'+DIRECT
    else:
        context = ('Earlier visits. Only bby lines are his words. Geepy’s guesses are his own.\n'
                   +history+'\nEND OF ARCHIVE.\n'+context)
        prompt = ('You just arrived for an open-ended visit. Nobody has spoken yet.'
                  if remaining == float('inf') else 'You just arrived for a 35-minute visit. Nobody has spoken yet.')
    if remaining<100:
        prompt+='\nThe visit is nearly over.'
    data = ollama('chat',model=model,stream=False,keep_alive='3m',
                  messages=[dict(role='system',content=context),dict(role='user',content=prompt)],
                  options=dict(num_ctx=12288,num_predict=96,temperature=.7,stop=['\n']),
                  **({'think':False} if 'thinking' in caps else {}))
    raw = data['message']['content'].strip().removesuffix('/no_think').strip()
    wait = re.search(r'\[wait (\d{1,3})\]',raw,re.I)
    delay = max(45,min(150,int(wait[1]))) if wait else 60
    end = '[leave]' in raw.lower()
    text = re.sub(r'\[(?:wait \d{1,3}|leave|quiet)\]','',raw,flags=re.I).strip()
    if (data.get('done_reason')=='length' or len(text)>400 or text.startswith('!')
            or re.search(r'<think|^(?:bby|geepy|charis):',text,re.I|re.M)):
        return None,60,False
    return text,delay,end


class Visits:
    def __init__(self, folder, save, speak, choose=None):
        self.folder,self.save,self.speak,self.choose = folder,save,speak,choose
        folder.mkdir(mode=0o700,exist_ok=True)
        self.lock=threading.Condition()
        self.files=sorted(folder.glob('[0-9]*.json'))
        self.rows=self.read(self.files[-1]) if self.files else []
        self.mode,self.depth=DEFAULT,0
        self.history='\n'.join('Earlier visit\n'+lines(self.read(f)) for f in self.files[:2])
        self.state,self.model,self.note='stopped','qwen3:8b','Ready'
        self.until=self.left=self.due=self.version=0
        self.rotate=False
        self.turns=0
        self.endless=False
        self.busy=False
        self.manual=None
        self.saved=folder/'paused.json'
        if self.files and self.saved.exists():
            paused=self.read(self.saved)
            if paused['file']==self.files[-1].name:
                self.state,self.note='paused','Paused'
                self.rotate=paused.get("rotate",False)
                self.turns=paused.get("turns",0)
                self.endless=paused.get("endless",False)
                self.left,self.model=paused['left'],paused['model']
                self.mode,self.depth=paused.get("mode",DEFAULT),paused.get("depth",12)
                threading.Thread(target=self.run,args=(self.rows,),daemon=True).start()

    def read(self,path):
        return json.loads(path.read_text())

    def record(self,name,text):
        self.rows.append([time.time(),name,text])
        self.save(self.files[-1],self.rows)

    def save_pause(self):
        self.save(self.saved,dict(file=self.files[-1].name,left=self.left,model=self.model,
                                  mode=self.mode,depth=self.depth,endless=self.endless,
                                  rotate=self.rotate,turns=self.turns))

    def control(self,action,model,models,text='',mode=None,depth=None,rotate=None):
        with self.lock:
            mode=self.mode if mode is None else mode
            depth=self.depth if depth is None else depth
            if not isinstance(mode,str) or mode not in PROMPTS or type(depth) is not int or depth not in (0,4,12,24,48,96):
                raise ValueError()
            if rotate is not None and type(rotate) is not bool:
                raise ValueError()
            if action=='rotation' and self.state!='stopped' and self.model not in MANUAL and rotate is not None:
                self.rotate=rotate
                self.turns=0
                if self.state=='paused':
                    self.save_pause()
                return
            if action=='extend' and self.state!='stopped':
                self.endless=True
                if self.state=='running':
                    self.until=float('inf')
                else:
                    self.left=0
                    self.save_pause()
                self.lock.notify_all()
                return
            if action in ('start','endless','switch') and model not in [*models,*MANUAL]:
                raise ValueError()
            if action in ('start','endless') and self.state=='stopped' and not self.busy:
                self.mode,self.depth=mode,depth
                self.rotate=bool(rotate) and model not in MANUAL
                self.turns=0
                self.files.append(self.folder/(str(time.time_ns())+'.json'))
                self.rows=[]
                self.save(self.files[-1],[])
                self.endless=action=='endless'
                self.until=float('inf') if self.endless else time.time()+DURATION
                self.state,self.model,self.note='running',model,'Visiting'
                threading.Thread(target=self.run,args=(self.rows,),daemon=True).start()
            elif action=='pause' and self.state=='running':
                self.left=0 if self.endless else max(0,self.until-time.time())
                self.state,self.note='paused','Paused'
            elif action=='resume' and self.state=='paused':
                self.until=float('inf') if self.endless else time.time()+self.left
                self.state,self.note='running','Visiting'
            elif action=='stop':
                self.state,self.note='stopped','Stopped'
            elif action=='switch' and self.state!='stopped':
                if model!=self.model:
                    self.turns=0
                if model in MANUAL:
                    self.rotate=False
                self.model,self.mode,self.depth=model,mode,depth
            elif action=='say' and self.model in MANUAL and self.state=='running' and not self.busy and not self.manual:
                if not text.strip() or len(text)>1000 or text.lstrip().startswith('!'):
                    raise ValueError()
                self.manual=text.strip()
            else:
                raise ValueError()
            if action!='say':
                self.manual=None
            if self.state=='paused':
                self.save_pause()
            else:
                self.saved.unlink(missing_ok=True)
            self.due=0
            self.version+=1
            self.lock.notify_all()

    def run(self,session):
        while True:
            with self.lock:
                if self.state=='stopped' or self.rows is not session:
                    return
                if self.state=='paused':
                    self.lock.wait()
                    continue
                left=self.until-time.time()
                if left<=0:
                    self.state,self.note='stopped','Visit complete'
                    return
                wait=left if self.model in MANUAL and not self.manual else self.due-time.time()
                if wait>0:
                    self.lock.wait(None if wait==float('inf') else min(left,wait))
                    continue
                version,model,manual=self.version,self.model,self.manual
                shuffle=self.rotate and self.turns>=ROTATE_AFTER
                mode,depth=self.mode,self.depth
                self.busy,self.manual,self.note=True,None,'Considering'
            sent=False
            try:
                if shuffle:
                    alternatives=[m for m in installed() if m!=model and m not in MANUAL]
                    with self.lock:
                        if version!=self.version or not self.rotate:
                            continue
                        if alternatives:
                            self.model=model=random.choice(alternatives)
                            self.turns=0
                if manual:
                    msg,delay,end=manual,0,False
                elif self.choose:
                    msg,delay,end=self.choose(model,self.history,self.rows,left)
                else:
                    msg,delay,end=decide(model,self.history,self.rows,left,mode,depth)
                    if msg and repeated(msg,self.rows):
                        with self.lock:
                            if version!=self.version or time.time()>=self.until:
                                continue
                        msg,delay,end=decide(model,self.history,self.rows,left,mode,depth,retry=True)
                with self.lock:
                    if version!=self.version or time.time()>=self.until:
                        continue
                    if msg is None or (msg and not manual and repeated(msg,self.rows)):
                        self.record('Visit','Incomplete or repeated line held back')
                        msg=''
                    elif msg:
                        self.record(model,msg)
                        self.note='Waiting for bby'
                        sent=True
                    else:
                        self.record('Visit',model+(' left quietly' if end else ' sent no text'))
                if sent:
                    reply=self.speak(msg,visitor_name(model))
                    if reply=='... (thinking too hard, sorry!)':
                        raise TimeoutError()
                with self.lock:
                    if sent:
                        self.record('bby',reply)
                        if self.rotate and self.model==model:
                            self.turns+=1
                            if self.state=='paused':
                                self.save_pause()
                    if version==self.version:
                        self.due=time.time()+delay
                        self.note='Lingering' if delay else 'Your turn'
                        if end:
                            self.state,self.note='stopped','Visitor said goodbye'
            except Exception as exc:
                with self.lock:
                    self.note=('Delivery uncertain. No automatic retry.' if sent else
                               'Local visitor unavailable. Check Ollama.')+' ('+type(exc).__name__+')'
                    if self.state=='running':
                        self.left=0 if self.endless else max(0,self.until-time.time())
                        self.state='paused'
                        self.save_pause()
            finally:
                with self.lock:
                    self.busy=False

    def status(self,archive=None):
        with self.lock:
            rows=self.rows if archive is None else self.read(self.files[int(archive)])
            return dict(state=self.state,mode=self.mode,depth=self.depth,model=self.model,note=self.note,busy=self.busy,
                        rotate=self.rotate,turns=self.turns,interval=ROTATE_AFTER,
                        endless=self.endless and self.state!='stopped',
                        left=None if self.endless and self.state!='stopped' else max(0,int(self.until-time.time())) if self.state=='running' else
                        int(self.left) if self.state=='paused' else 0,
                        files=[f.stem for f in self.files],rows=rows[:])
