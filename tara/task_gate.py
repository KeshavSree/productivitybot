"""Title-only gate before the Capability/Risk ensemble."""
import asyncio
import json
import re
import sys

from .task_noise import is_noise, packaged_model

ACTIONS = frozenset("""
    add answer apply arrange ask attend book bring build buy call change check choose clean collect compare complete
    configure confirm contact create decide delete deliver design do draft email evaluate file fill find finish fix
    follow gather get give implement improve install integrate investigate learn list look make meet message move order
    organize pay pick plan practice prepare print publish read record register remove repair replace reply request
    research return review revise run schedule search see select send set setup share ship sign solve sort start submit
    summarize test track translate try update verify visit watch write
""".split())
DELIVERABLES = frozenset("""
    appointment assignment audit call deadline exam feedback homework hw interview meeting milestone oa presentation
    project redesign report reservation review workshop
""".split())
LINK = re.compile(r'(?:https?://|www\.)\S+|\b[a-z0-9-]+\.(?:app|com|org|net|io)\b(?:/\S*)?', re.I)
HYPOTHETICAL = re.compile(r'^(what if|imagine|maybe|i wonder|idea\b)')
GATE_VERSION = 'deberta-large-cf44676-noise-v2'


def rule_decision(title):
    normalized = LINK.sub(' WEBLINK ', title).lower().strip()
    words = re.findall(r'[a-z]+|\d+', normalized)
    task = bool(words and (words[0] in ACTIONS or DELIVERABLES.intersection(words)))
    note = normalized == 'weblink' or bool(HYPOTHETICAL.match(normalized)) or ' vs ' in normalized
    return task if task != note else None


async def is_task(title):
    decision = rule_decision(title)
    if decision is not None:
        return decision
    if is_noise(title, packaged_model()):
        return False
    # Isolate large temporary arrays and release them as soon as this title is scored.
    env = {'PYTHONPATH': '/opt/tara/task-gate/runtime', 'PYTHONDONTWRITEBYTECODE': '1',
           'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'RAYON_NUM_THREADS': '1'}
    child = await asyncio.create_subprocess_exec(
        sys.executable, '-m', 'tara.task_gate_inference', env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        output, _ = await asyncio.wait_for(child.communicate(json.dumps(title).encode()), timeout=300)
        if child.returncode != 0 or output not in (b'task\n', b'note\n'):
            raise RuntimeError('AWS task gate inference failed')
        return output == b'task\n'
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
