"""S4 constructor-only reuse; single-model, single-thread worker."""
import hashlib, inspect, threading
from pathlib import Path

SOURCE_PINS = {
    'libangel_catalog.py': '3b437dc7edac39b055b1a15c438e6013f0645e4fd2e2b782d0bd8e505f012e71',
    'libangel_mint.py': '8aa11edead39f65046d753214a1060232e32b034575f8a2da7a9ae555fd728d4',
    'libangel_card.py': '364da9b2471b4c3d5156ab330569bf943ce6ed4d5cda0ecedc851dcb032e1407',
    'content_policy.py': 'd4022e7d9ce0924ec92db685514153bf1dc395cc0dbce08322994dffdff8ef21',
    'clawmarc_catalog_card.h': '1dfaee46853b9b3e4c2786ac7b730cc393967ac8444ecbf556967e73ef4d86f1',
}

OLD = '    model = SentenceTransformer(model_name)\n'

NEW = '    model = _s4_cached_constructor(SentenceTransformer, model_name)\n'

def need(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def verify_source(root):
    root = Path(root).resolve(strict=True)
    for name, expected in SOURCE_PINS.items():
        p = root / name
        need(p.is_file() and p.resolve().is_relative_to(root), 'Missing or unsafe source: ' + str(p))
        need(sha(p.read_bytes()) == expected, 'Source hash mismatch: ' + name)
    return root

class ReusableEmbedding:
    """One model instance for one profile, one thread, one process.

    Construct only after verifying imported source provenance. No vector cache.
    Discard model on a failed embedding so corrupted tokenizer state is not reused.
    """
    def __init__(self, mint, model_name):
        root = verify_source(Path(mint.__file__).parent)
        need(Path(mint.__file__).resolve() == root / 'libangel_mint.py', 'Unexpected imported mint')
        self.model_name = model_name
        self.owner = threading.get_ident()
        self.model = None
        self.constructor = None
        self.loads = 0
        self.reuses = 0
        self.calls = 0
        self.active = False
        original = inspect.getsource(mint.document_embedding_f16le)
        need(original.count(OLD) == 1, 'Expected constructor statement not unique')
        candidate = original.replace(OLD, NEW, 1)
        need(candidate.replace(NEW, OLD, 1) == original, 'Unexpected transformation')
        self.original_function_sha256 = sha(original.encode())
        self.candidate_function_sha256 = sha(candidate.encode())
        self.candidate_source = candidate
        ns = dict(vars(mint))
        ns['_s4_cached_constructor'] = self._load
        exec(compile('from __future__ import annotations\n' + candidate,
                     '<S4-candidate-single-constructor-change>', 'exec'), ns)
        self.embedding = ns['document_embedding_f16le']

    def _load(self, constructor, name):
        need(name == self.model_name, 'Profile/model change forbidden in worker')
        if self.model is None:
            self.model = constructor(name)
            self.constructor = constructor
            self.loads += 1
        else:
            need(self.constructor is constructor, 'Constructor changed within worker')
            self.reuses += 1
        return self.model

    def __call__(self, text, model_name):
        need(threading.get_ident() == self.owner and not self.active, 'Single-thread non-reentrant worker only')
        need(model_name == self.model_name, 'Unexpected model identity')
        self.active = True
        self.calls += 1
        try:
            return self.embedding(text, model_name)
        except BaseException:
            self.model = self.constructor = None
            raise
        finally:
            self.active = False
