"""Answer confident new tasks from a short pilot; finish unresolved tasks with the exact vote."""

import itertools

import numpy as np

from .new_task_bank import OUT, ref
from .new_task_sampling import apply_order, hard, load_bank, plan, stage_orders
from .new_task_voting import full, stop, summarize
from .paired_vote_benchmarks import write_rows


def exact_path(bank, raw):
    trials, votes = stage_orders(bank["local"])
    ordered = apply_order(raw, trials, votes)
    labels, mask = stop(ordered)
    np.testing.assert_array_equal(labels, full(raw))
    ids = np.broadcast_to(np.arange(70).reshape(1,7,10,1,1),(19,7,10,85,1))
    original_ids = apply_order(ids, trials, votes)[...,0].reshape(19,70,85)
    original = np.zeros_like(original_ids, dtype=bool)
    np.put_along_axis(original, original_ids, mask.reshape(19,70,85), axis=1)
    return labels, original


def cost_prefix(order, hashes, sizes, exact, cap):
    c = np.zeros((cap+1,19,85),dtype=np.int16)
    s = np.zeros(c.shape,dtype=np.int32)
    fallback_c, fallback_s = c.copy(),s.copy()
    for r in range(19):
        for i in np.flatnonzero(~ref.HW):
            h, b = hashes[r,:,i], sizes[r,:,i]
            pilot = {}
            fallback = {h[j]:int(b[j]) for j in np.flatnonzero(exact[r,:,i])}
            fallback_c[0,r,i],fallback_s[0,r,i] = len(fallback),sum(fallback.values())
            for k,j in enumerate(order[r,i,:cap],1):
                pilot[h[j]] = int(b[j]); fallback[h[j]] = int(b[j])
                c[k,r,i],s[k,r,i] = len(pilot),sum(pilot.values())
                fallback_c[k,r,i],fallback_s[k,r,i] = len(fallback),sum(fallback.values())
    return c,s,fallback_c,fallback_s


def main():
    bank = load_bank()
    total = bank["local"]+bank["luna"]
    # As in the original blend, an abstaining Luna head leaves logistic as the sole vote.
    normalized = total.copy()
    for k in (slice(None,4),slice(4,None)):
        normalized[...,k] /= normalized[...,k].sum(-1,keepdims=True)
    raw = hard(total)
    raw[:,:,ref.HW,:] = 3
    labels,exact = exact_path(bank,raw.reshape(19,7,10,85,2))
    _, orders = plan(bank)
    interleaved = np.arange(70).reshape(7,10).T.ravel()
    orders["interleaved"] = np.broadcast_to(interleaved,(19,85,70))
    names,outputs,requests,bytes_ = [],[],[],[]
    rows = []
    cap = 12
    rid,tid = np.arange(19)[:,None,None], np.arange(85)[None,:,None]
    for order_name,seq in orders.items():
        idx = seq[:,:,:cap]
        v = raw.transpose(0,2,1,3)[rid,tid,idx]
        prob = normalized.transpose(0,2,1,3)[rid,tid,idx]
        steps = np.arange(1,cap+1)
        heads,agreement,margins = [],[],[]
        for axis,classes in enumerate((4,3)):
            blocks = np.stack([(v[...,axis]==c).cumsum(2) for c in range(1,classes+1)],-1)
            h = (blocks*5 + np.arange(classes)).argmax(-1)
            heads.append(h+1)
            agreement.append(blocks.max(-1)/steps)
            sl = slice(0,4) if axis==0 else slice(4,None)
            avg = prob[...,sl].cumsum(2)/steps[None,None,:,None]
            score = np.take_along_axis(avg,h[...,None],axis=-1)[...,0]
            rest = np.where(np.arange(classes)==h[...,None],-np.inf,avg).max(-1)
            margins.append(score-rest)
        h = np.stack(heads,-1)
        agree = np.minimum(*agreement)
        margin = np.minimum(*margins)
        c,s,fc,fs = cost_prefix(idx,bank["hashes"],bank["size"],exact,cap)
        for floor,frac,gap,limit in itertools.product((1,2,3,4,5),(.75,.86,1.),(0,.05,.12,.20,.30),(5,8,12)):
            eligible = (steps>=floor)&(steps<=limit)&(agree>=frac)&(margin>=gap)
            ok = eligible.any(-1) & ~ref.HW
            first = eligible.argmax(-1)
            rr,tt=np.indices(ok.shape)
            p = np.where(ok[...,None],h[rr,tt,first],labels)
            calls = np.where(ok,c[first+1,rr,tt],fc[limit])
            size = np.where(ok,s[first+1,rr,tt],fs[limit])
            name=f"pilot/{order_name}/{floor}/{frac}/{gap}/{limit}"
            names.append(name); outputs.append(p.astype(np.int8)); requests.append(calls); bytes_.append(size)
            for batch,sl in [("development",slice(0,9)),("verification",slice(9,None))]:
                rows.append(dict(method=name,batch=batch,early_exit_pct=100*ok[sl].mean(),
                                 request_bytes=size[sl].mean(),**summarize(p[sl],calls[sl],labels[sl])))
    np.savez_compressed(OUT/"cascade-policies.npz",names=names,pred=outputs,calls=requests,size=bytes_,ids=ref.IDS)
    write_rows(OUT/"cascade-scores.csv",rows)
    print(f"{len(names)} pilot and exact-fallback combinations verified",flush=True)


if __name__=="__main__":
    main()
