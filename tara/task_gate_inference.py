"""CPU inference for the pinned DeBERTa-v3-large NLI checkpoint on small Lightsail instances.

Read only the needed embedding rows and convert one FP16 matrix at a time to FP32.
The checkpoint has shared relative attention projections, 16 heads and no convolution.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.special import ndtr, softmax
from tokenizers import Tokenizer

MODEL_DIR = Path('/opt/tara/task-gate/cf44676')
HYPOTHESES = (
    'The writer intends to do something specific.', 'The writer is saving a thought or a reference.',
    'This is a task to complete.', 'This is a note without an action.',
    'This describes an actionable to-do, deliverable, or scheduled commitment.',
    'This describes a topic, observation, bookmark, or hypothetical idea.',
)


def relative_indices(length):
    positions = np.arange(length)
    delta = positions[:, None] - positions[None, :]
    distance = np.abs(delta)
    far = distance > 128
    bucket = delta.copy()
    bucket[far] = np.sign(delta[far]) * (
        128 + np.ceil(np.log(distance[far] / 128) / np.log(511 / 128) * 127).astype(int))
    # Only project positions referenced by this sequence, using the checkpoint's offset of 256.
    positions, index = np.unique(bucket, return_inverse=True)
    index = index.reshape(delta.shape)
    return positions + 256, index, index.T


def forward(weights, ids, mask):
    def tensor(name):
        return weights.get_tensor(name).astype(np.float32)

    def linear(x, name):
        return x @ tensor(name + '.weight').T + tensor(name + '.bias')

    def norm(x, name):
        centered = x - x.mean(axis=-1, keepdims=True)
        return (centered / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-7)
                * tensor(name + '.weight') + tensor(name + '.bias'))

    def heads(x):
        return x.reshape(*x.shape[:-1], 16, 64).swapaxes(-2, -3)

    unique_ids, index = np.unique(ids, return_inverse=True)
    embeddings = weights.get_slice('deberta.embeddings.word_embeddings.weight')
    selected = np.concatenate([embeddings[int(i):int(i)+1] for i in unique_ids]).astype(np.float32)
    hidden = norm(selected[index.reshape(ids.shape)], 'deberta.embeddings.LayerNorm') * mask[:, :, None]
    rel_ids, c2p, p2c = relative_indices(ids.shape[1])
    relative = norm(tensor('deberta.encoder.rel_embeddings.weight')[rel_ids], 'deberta.encoder.LayerNorm')
    attention_mask = (mask[:, None, :, None] & mask[:, None, None, :])
    for layer in range(24):
        prefix = f'deberta.encoder.layer.{layer}'
        att = prefix + '.attention.self.'
        query = heads(linear(hidden, att + 'query_proj'))
        key = heads(linear(hidden, att + 'key_proj'))
        value = heads(linear(hidden, att + 'value_proj'))
        pos_query = heads(linear(relative, att + 'query_proj'))
        pos_key = heads(linear(relative, att + 'key_proj'))
        scores = query @ key.swapaxes(-1, -2)
        scores += np.take_along_axis(query @ pos_key.swapaxes(-1, -2), c2p[None,None], axis=-1)
        positional = np.take_along_axis(key @ pos_query.swapaxes(-1, -2), p2c[None,None], axis=-1)
        scores += positional.swapaxes(-1,-2)
        scores /= np.float32(np.sqrt(3 * 64))
        scores = np.where(attention_mask, scores, np.finfo(np.float32).min)
        context = (softmax(scores, axis=-1) @ value).swapaxes(1,2).reshape(hidden.shape)
        attended = norm(linear(context, prefix + '.attention.output.dense') + hidden,
                        prefix + '.attention.output.LayerNorm')
        mid = linear(attended, prefix + '.intermediate.dense')
        hidden = norm(linear(mid * ndtr(mid), prefix + '.output.dense') + attended,
                      prefix + '.output.LayerNorm')
    pooled = linear(hidden[:, 0], 'pooler.dense')
    return softmax(linear(pooled * ndtr(pooled), 'classifier'), axis=-1)[:, 0]


def entailment_scores(title, model_dir=MODEL_DIR):
    tokenizer = Tokenizer.from_file(str(model_dir / 'tokenizer.json'))
    tokenizer.enable_truncation(max_length=192)
    tokenizer.enable_padding(pad_id=0, pad_token='[PAD]')
    entries = tokenizer.encode_batch([(title, hypothesis) for hypothesis in HYPOTHESES])
    ids = np.asarray([e.ids for e in entries])
    mask = np.asarray([e.attention_mask for e in entries], dtype=bool)
    # Bound activation memory at the 192-token truncation limit.
    batch = 6 if ids.shape[1] <= 64 else 2
    with safe_open(str(model_dir / 'model.safetensors'), framework='numpy') as weights:
        result = np.concatenate([forward(weights, ids[i:i+batch], mask[i:i+batch])
                                 for i in range(0, len(entries), batch)])
    if not np.isfinite(result).all():
        raise ValueError('Non-finite NLI result')
    return result


if __name__ == '__main__':
    os.nice(5)
    scores = entailment_scores(json.load(sys.stdin))
    print('task' if (scores[::2] - scores[1::2]).mean() > 0 else 'note')
