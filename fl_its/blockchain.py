"""A minimal blockchain ledger for federated learning (survey Sec. III-B, V-D, refs [15],[16],[27],[63]).

Each FL round produces one block containing:
  * the SHA-256 hash of every vehicle's update (a commitment: the vehicle cannot deny / change it later)
  * the hash of the resulting global model
  * the round's test accuracy and the list of participants
  * the hash of the previous block  -> tampering with any past round breaks the chain

Blocks are sealed with a small Proof-of-Work (configurable difficulty) and must be
approved by a majority of validator nodes (e.g. Road Side Units) that recompute the
aggregation hash. This replaces "trust the central server" with "trust the ledger".
"""
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field


@dataclass
class Block:
    index: int
    timestamp: float
    round: int
    participants: list
    update_hashes: dict
    global_model_hash: str
    accuracy: float
    prev_hash: str
    validators: list = field(default_factory=list)
    nonce: int = 0
    hash: str = ""
    aggregation: str = ""
    # reputation method: per-vehicle RSU scores, median score, reputation, weight, excluded vehicles
    reputation: dict = field(default_factory=dict)

    def compute_hash(self) -> str:
        d = asdict(self)
        d.pop("hash")
        for k in ("aggregation", "reputation"):     # keep hashes of older ledgers valid
            if not d[k]:
                d.pop(k)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


class Ledger:
    def __init__(self, difficulty: int = 3, n_validators: int = 3):
        self.difficulty = difficulty
        self.validators = [f"RSU-{i}" for i in range(n_validators)]
        genesis = Block(0, time.time(), -1, [], {}, "0" * 64, 0.0, "0" * 64)
        self._mine(genesis)
        self.chain: list[Block] = [genesis]

    def _mine(self, block: Block):
        prefix = "0" * self.difficulty
        block.hash = block.compute_hash()
        while not block.hash.startswith(prefix):
            block.nonce += 1
            block.hash = block.compute_hash()

    def add_round(self, rnd, update_hashes: dict, global_model_hash: str, accuracy: float,
                  validate_fn=None, aggregation: str = "", reputation: dict | None = None) -> Block:
        """validate_fn(validator_name) -> bool : each RSU re-checks the round before voting."""
        votes = [v for v in self.validators if validate_fn is None or validate_fn(v)]
        if len(votes) <= len(self.validators) // 2:
            raise RuntimeError(f"Round {rnd} rejected by validators")
        block = Block(len(self.chain), time.time(), rnd, sorted(update_hashes), update_hashes,
                      global_model_hash, round(accuracy, 4), self.chain[-1].hash, votes,
                      aggregation=aggregation, reputation=reputation or {})
        self._mine(block)
        self.chain.append(block)
        return block

    def verify(self) -> tuple[bool, str]:
        prefix = "0" * self.difficulty
        for i, b in enumerate(self.chain):
            if b.hash != b.compute_hash():
                return False, f"bloc {i} : contenu modifié (l'empreinte ne correspond plus)"
            if not b.hash.startswith(prefix):
                return False, f"bloc {i} : preuve de travail invalide"
            if i > 0 and b.prev_hash != self.chain[i - 1].hash:
                return False, f"bloc {i} : lien rompu avec le bloc précédent"
        return True, f"chaîne valide ({len(self.chain)} blocs)"

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump([asdict(b) for b in self.chain], f, indent=2)

    @classmethod
    def from_json(cls, path, difficulty=3):
        led = cls.__new__(cls)
        led.difficulty = difficulty
        with open(path) as f:
            led.chain = [Block(**d) for d in json.load(f)]
        led.validators = led.chain[-1].validators if led.chain else []
        return led
