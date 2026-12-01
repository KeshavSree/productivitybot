"""Offline experiments with a pinned local MiniLM snapshot. No API key or task uploads."""
import argparse
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from transformers import AutoModel, AutoTokenizer
import re
import unicodedata

DATA = Path(__file__).resolve().parents[2] / 'data/labeling'


def store(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj))
    os.replace(tmp,path)


def embed(model, batch):
    hidden = model(**batch).last_hidden_state
    weights = batch['attention_mask'].unsqueeze(-1)
    pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
    return torch.nn.functional.normalize(pooled, dim=1)


def indices(tensor_inputs, inds):
    return {name: x[inds] for name, x in tensor_inputs.items()}


def classify(x_train, x_test, y_train, rubric):
    preds = [{} for _ in x_test]
    probs = [{} for _ in x_test]
    for j,(factor, labels) in enumerate(rubric.items()):
        learner = LogisticRegression(C=12, max_iter=400)
        learner.fit(x_train, y_train[:,j])
        proba = learner.predict_proba(x_test)
        for row, (prediction, prob) in enumerate(zip(preds, probs, strict=True)):
            prediction[factor] = labels[learner.classes_[proba[row].argmax()]]
            prob[factor] = {lab:0. for lab in labels}
            for c,p in zip(learner.classes_,proba[row],strict=True):
                prob[factor][labels[c]] = float(p)
    return preds, probs


def adapted(model_path, tokens, tr, te, y, rubric, mode, device, seed):
    torch.manual_seed(seed)
    encoder = AutoModel.from_pretrained(model_path, local_files_only=True).to(device)
    # Train only the last two blocks. Cosine learning uses balanced same/different pairs per factor.
    for param in encoder.parameters():
        param.requires_grad_(False)
    for layer in encoder.encoder.layer[-2:]:
        for param in layer.parameters():
            param.requires_grad_(True)
    heads = torch.nn.ModuleList([torch.nn.Linear(384, len(labels)) for labels in rubric.values()]).to(device)
    projections = torch.nn.ModuleList([torch.nn.Linear(384,96,bias=False) for _ in rubric]).to(device)
    optimizer = torch.optim.AdamW([
        {'params':[p for p in encoder.parameters() if p.requires_grad],'lr':2e-5},
        {'params':list(heads.parameters())+list(projections.parameters()),'lr':1e-3}])
    rng = np.random.default_rng(seed)
    for epoch in range(6):
        encoder.train()
        for batch in np.array_split(rng.permutation(tr), 3):
            reps = embed(encoder,indices(tokens,batch))
            target = torch.as_tensor(y[batch],device=device)
            losses = []
            for j in range(len(rubric)):
                if mode == 'direct':
                    losses.append(torch.nn.functional.cross_entropy(heads[j](reps * 8), target[:,j]))
                else:
                    f = torch.nn.functional.normalize(projections[j](reps),dim=1)
                    sim = f @ f.T
                    same = target[:,j,None] == target[:,j]
                    pos = same & ~torch.eye(len(batch),dtype=torch.bool,device=device)
                    if pos.any() and (~same).any():
                        losses.append(((sim[pos] - 1).square().mean() + sim[~same].square().mean()) / 2)
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            optimizer.step()
    encoder.eval()
    with torch.no_grad():
        rep_train = embed(encoder, indices(tokens,tr)).cpu().numpy()
        rep_test = embed(encoder, indices(tokens,te)).cpu().numpy()
    return rep_train,rep_test


def run(args):
    torch.set_num_threads(4)
    device = torch.device(args.device)
    path = Path(args.model_path)
    version = (path/'REVISION').read_text().strip()
    data = json.loads((DATA/'tara-factor-evaluation.json').read_text())
    rows, rubric = data['examples'],data['rubric']
    ids = [r['id'] for r in rows]
    y = np.array([[labels.index(r['expected'][f]) for f,labels in rubric.items()] for r in rows])
    groups = [re.sub(r'[\W_]+',' ',unicodedata.normalize('NFKC',r['input']['title']).casefold()).strip() for r in rows]
    tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True)
    encoder = AutoModel.from_pretrained(path,local_files_only=True).eval().to(device)
    title = [r['input']['title'] for r in rows]
    full = [f"{r['input']['title']} [SEP] Category: {r['input']['category'] or ''}" for r in rows]
    tokens = tokenizer(full,padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
    with torch.no_grad():
        vectors = embed(encoder,tokens).cpu().numpy()
        title_vectors = embed(encoder,tokenizer(title,padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)).cpu().numpy()
    del encoder
    np.savez_compressed(DATA/'research-minilm-vectors.npz', ids=np.array(ids), revision=version,
                        title=title_vectors, full=vectors)
    for seed in args.seeds:
        splitter = GroupKFold(n_splits=5,shuffle=True,random_state=seed)
        predictions = [None]*len(rows)
        probabilities = [None]*len(rows)
        for fold, (tr,te) in enumerate(splitter.split(rows,groups=groups),1):
            assert {groups[i] for i in tr}.isdisjoint(groups[i] for i in te)
            a,b = vectors[tr],vectors[te]
            if args.mode != 'frozen':
                a,b = adapted(path,tokens,tr,te,y,rubric,args.mode,device,seed+fold)
            pred, probs = classify(a,b,y[tr],rubric)
            for i,p,q in zip(te,pred,probs,strict=True):
                predictions[i],probabilities[i] = p,q
            print(args.mode,seed,'fold',fold,flush=True)
        correct = {f:sum(p[f]==r['expected'][f] for r,p in zip(rows,predictions,strict=True)) for f in rubric}
        correct['exact'] = sum(p==r['expected'] for r,p in zip(rows,predictions,strict=True))
        correct['hits'] = sum(p['risk']==r['expected']['risk']=='Private' for r,p in zip(rows,predictions,strict=True))
        correct['flagged'] = sum(p['risk']=='Private' for p in predictions)
        print(args.mode,seed,correct,flush=True)
        store(DATA/f'research-minilm-{args.mode}-{seed}.json',dict(ids=ids,revision=version,
              predictions=predictions, probabilities=probabilities,metrics=correct))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_path')
    parser.add_argument('--mode',choices=['frozen','direct','contrastive'],default='frozen')
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--device',choices=['cpu','mps'],default='cpu')
    run(parser.parse_args())
