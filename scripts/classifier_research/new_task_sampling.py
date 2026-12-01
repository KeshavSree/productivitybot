"""Replay new-item policies that query representative prompts and reuse cheap local evidence."""

import csv
import hashlib
import itertools

import numpy as np

from .new_task_bank import OUT, ref
from .new_task_voting import full, mode, stop, summarize
from .paired_vote_benchmarks import write_rows

SAMPLE_COUNTS = (1, 2, 3, 4, 5, 7, 9, 12, 16, 24, 35)


def load_bank():
    combined = {k: [] for k in ("luna", "local", "demos", "hashes", "size")}
    for path in sorted((OUT/"archive").glob("*.npz")):
        with np.load(path) as data:
            assert data["ids"].tolist() == ref.IDS and data["input_hash"].item() == ref.INPUT_HASH
            for key in combined:
                combined[key].append(data[key])
    assert len(combined["luna"]) == 1330
    return {k: np.array(v).reshape(19, 70, *v[0].shape) for k, v in combined.items()}


def hard(probs):
    return np.stack((1+probs[..., :4].argmax(-1), 1+probs[..., 4:].argmax(-1)), axis=-1)


def signature(demos):
    vec = np.zeros((70, 85))
    vec[np.arange(70)[:, None], demos] = np.linspace(.5, 1.5, 12)
    return vec / np.linalg.norm(vec, axis=1, keepdims=True)


def coverage_order(similarity, count):
    best = np.full(70, -1.)
    taken = np.zeros(70, dtype=bool)
    order = []
    for _ in range(count):
        gain = np.maximum(best[:, None], similarity).sum(0)
        gain[taken] = -np.inf
        j = gain.argmax()
        order.append(j)
        taken[j] = True
        best = np.maximum(best, similarity[:, j])
    return order


def plan(bank):
    """Build all request orders using historical examples and local predictions only."""
    sim = np.empty((19,85,70,70), dtype=np.float32)
    orders = {k: np.zeros((19,85,max(SAMPLE_COUNTS)), dtype=int) for k in ("prefix","coverage")}
    for r in range(19):
        for i in range(85):
            vec = signature(bank["demos"][r,:,i])
            sim[r,i] = vec @ vec.T
            orders["prefix"][r,i] = np.arange(max(SAMPLE_COUNTS))
            orders["coverage"][r,i] = coverage_order(sim[r,i], max(SAMPLE_COUNTS))
    return sim, orders


def request_cost(mask, hashes, sizes):
    calls = np.zeros((19,85))
    nbytes = np.zeros_like(calls)
    for r in range(19):
        for i in np.flatnonzero(~ref.HW):
            ix = np.flatnonzero(mask[r,:,i])
            if len(ix):
                _, distinct = np.unique(hashes[r,ix,i], return_index=True)
                calls[r,i] = len(distinct)
                nbytes[r,i] = sizes[r,ix[distinct],i].sum()
    return calls, nbytes


def stage_orders(local):
    base = local.reshape(19,7,10,85,7)
    avg = base.mean((1,2))
    preferred = hard(avg)
    confidence = np.minimum(
        np.take_along_axis(base[...,:4], preferred[:,None,None,:,0:1]-1, -1)[...,0],
        np.take_along_axis(base[...,4:], preferred[:,None,None,:,1:2]-1, -1)[...,0],
    )
    return np.argsort(-confidence.mean(2),axis=1,kind="stable"), np.argsort(-confidence,axis=2,kind="stable")


def apply_order(values, trial_order, vote_order):
    v = np.take_along_axis(values, vote_order[...,None], axis=2)
    return np.take_along_axis(v, trial_order[:,:,None,:,None], axis=1)


def capture():
    bank = load_bank()
    raw = hard(bank["luna"]+bank["local"]).reshape(19,7,10,85,2)
    raw[...,ref.HW,:] = 3
    baseline = full(raw)
    records, names, predictions, costs, payloads = [], [], [], [], []

    def keep(name, pred, calls, nbytes):
        pred[...,ref.HW,:] = 3
        names.append(name); predictions.append(pred.copy()); costs.append(calls.copy()); payloads.append(nbytes.copy())
        for batch, idx in [("development", slice(0,9)),("verification",slice(9,None))]:
            records.append(dict(method=name, batch=batch, request_bytes=nbytes[idx].mean(),
                                **summarize(pred[idx], calls[idx], baseline[idx])))

    eligible = np.ones((19,70,85),dtype=bool)
    old_calls = np.zeros((19,85)); old_bytes = np.zeros_like(old_calls)
    for r,i in itertools.product(range(19),range(85)):
        _,ix = np.unique(bank["hashes"][r,:,i],return_index=True)
        old_calls[r,i] = len(ix); old_bytes[r,i] = bank["size"][r,ix,i].sum()
    keep("original_70",baseline,old_calls,old_bytes)
    keep("homework_first_70",baseline,*request_cost(eligible,bank["hashes"],bank["size"]))

    tr_order, vt_order = stage_orders(bank["local"])
    ids = np.broadcast_to(np.arange(70).reshape(1,7,10,1,1),(19,7,10,85,1))
    for order in ("archive","local-first"):
        v = raw if order=="archive" else apply_order(raw,tr_order,vt_order)
        ix = ids if order=="archive" else apply_order(ids,tr_order,vt_order)
        for inner,outer in [("exact","exact"),((3,1),"exact"),((4,1),"exact"),
                            ("exact",(3,1)),((3,1),(3,1)),((4,1),(3,1)),((2,1),(2,1))]:
            pred, mask = stop(v, inner, outer)
            in_original_order = np.zeros_like(eligible)
            np.put_along_axis(in_original_order, ix[...,0].reshape(19,70,85),
                              mask.reshape(19,70,85), axis=1)
            if inner==outer=="exact":
                np.testing.assert_array_equal(pred,baseline)
            keep(f"stop/{order}/{inner}/{outer}",pred,*request_cost(in_original_order,bank["hashes"],bank["size"]))

    sim,orders = plan(bank)
    luna = bank["luna"].transpose(0,2,1,3)
    local = bank["local"].transpose(0,2,1,3)
    rid=np.arange(19)[:,None,None]; tid=np.arange(85)[None,:,None]
    for kind, ordering in orders.items():
        for q in SAMPLE_COUNTS:
            chosen=ordering[:,:,:q]
            asked = np.zeros((19,85,70),dtype=bool)
            np.put_along_axis(asked,chosen,True,axis=2)
            c,s=request_cost(asked.transpose(0,2,1),bank["hashes"],bank["size"])
            lp = luna[rid,tid,chosen]
            similarities = np.take_along_axis(sim,chosen[:,:,None,:],axis=3)
            nearest=similarities.argmax(-1)
            weights=np.exp(10*(similarities-similarities.max(-1,keepdims=True)))
            weights/=weights.sum(-1,keepdims=True)
            for method, estimate in [
                ("mean", lp.mean(2,keepdims=True)),
                ("nearest", np.take_along_axis(lp,nearest[...,None],axis=2)),
                ("weighted", np.einsum("rtvq,rtqd->rtvd",weights,lp)),
            ]:
                if q==1 and method!="mean": continue
                scores=local+estimate
                # The genuinely queried votes retain their observed probabilities.
                np.put_along_axis(scores,chosen[...,None],local[rid,tid,chosen]+lp,axis=2)
                votes=hard(scores).transpose(0,2,1,3).reshape(19,7,10,85,2)
                keep(f"proxy/{kind}/{q}/{method}",full(votes),c,s)
            plain=mode(hard(lp+local[rid,tid,chosen]),2)
            keep(f"direct/{kind}/{q}",plain,c,s)
    # A stable, free control still needs to match the reference.
    keep("logistic_bag_only",full(hard(bank["local"]).reshape(19,7,10,85,2)),
         np.zeros((19,85)),np.zeros((19,85)))
    write_rows(OUT/"archive-policy-scores.csv", records)
    np.savez_compressed(OUT/"archive-policies.npz",names=names,pred=predictions,
                        calls=costs,size=payloads,ids=ref.IDS)
    print(f"{len(names)} archive policies scored", flush=True)


if __name__ == "__main__":
    capture()
