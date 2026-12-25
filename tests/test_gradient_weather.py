from types import SimpleNamespace
import pytest
import torch
from brain.gradient_weather import Observation, recent
from brain.optimizer import SophiaG


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_probe_is_observational(tmp_path,device):
    runs=[]
    path=tmp_path/"weather"
    for observe in (False, True):
        p=torch.nn.Parameter(torch.tensor([.1,.2,.3],device=device))
        model=SimpleNamespace(named_parameters=lambda:[("inputBlend",p)],
            optimizer=SophiaG([p],.0005,(.965,.99),.05),gradientClipMaxNorm=1.)
        for _ in range(2):
            model.optimizer.zero_grad()
            p.sum().backward()
            saved=p.grad.clone()
            a=p.square().sum()*10
            b=-.5*a
            if observe:
                obs=Observation(model,dict(Language=a,Pixel=b,Absent=torch.tensor(1.)),p)
                assert torch.equal(p.grad,saved)
            (a+b).backward()
            model.last_grad_norm_before_clip=torch.nn.utils.clip_grad_norm_([p],1.).item()
            model.last_grad_norm_after_clip=p.grad.norm().item()
            if observe:obs.capture(model)
            model.optimizer.step()
            if observe:obs.finish(model,path)
            runs.append([x.clone() for x in [p,p.grad,*model.optimizer.state[p].values()]])
    for i in range(2):
        for ref,actual in zip(runs[i],runs[i+2]):
            assert torch.equal(ref,actual)
    with path.open('a') as f:f.write('{"unfinished":')
    records=recent(path)
    assert len(records)==2
    row=records[-1]['regions']['Input blend']
    assert row['pairs']=={'Language / Pixel':-1.}
    assert row['alignment']['Language']>0>row['alignment']['Pixel']
    assert row['replay_error']<.001
    assert row['double_change']>0


def test_records_name_the_largest_gradients_even_when_not_finite(tmp_path):
    p = torch.nn.Parameter(torch.tensor([.1, .2]))
    model = SimpleNamespace(named_parameters=lambda: [("inputBlend", p)],
                            optimizer=SophiaG([p], .0005, (.965, .99), .05), gradientClipMaxNorm=1.,
                            last_grad_top=[("scratchpad.read_query.weight", float("inf")), ("embed.weight", 2.5)],
                            last_grad_norm_paths={"chronology": 955.21, "rest": float("nan")})
    loss = p.square().sum()
    obs = Observation(model, dict(Language=loss), None)
    loss.backward()
    model.last_grad_norm_before_clip = torch.nn.utils.clip_grad_norm_([p], 1.).item()
    model.last_grad_norm_after_clip = p.grad.norm().item()
    obs.capture(model)
    model.optimizer.step()
    obs.finish(model, tmp_path / "weather")
    record = recent(tmp_path / "weather")[0]
    assert record["top"] == [["scratchpad.read_query.weight", "inf"], ["embed.weight", 2.5]]
    assert record["paths"] == {"chronology": 955.21, "rest": "nan"}
