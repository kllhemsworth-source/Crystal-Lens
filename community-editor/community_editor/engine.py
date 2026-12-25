"""Public, generic floating-point matrix editing. No project-private algorithms."""
from __future__ import annotations
import hashlib
import math
from dataclasses import dataclass
import numpy as np

MAX_MATRIX_BYTES = 128 * 1024 * 1024
MAX_CHANGES = 4096
MAX_RANK = 8

def require(condition, message):
    if not condition:
        raise ValueError(message)

def index(value, limit):
    require(type(value) is int and 0 <= value < limit, f"Index {value!r} outside [0, {limit}).")
    return value

def number(value):
    require(type(value) in (int, float) and math.isfinite(value), "Expected a finite numeric value.")
    return float(value)

def compile_patch(spec, shape):
    """Convert explicit sparse coordinates or outer products into additive edits."""
    require(isinstance(spec, dict), "Patch must be an object.")
    rows, cols = shape
    changes = {}
    def add(r, c, delta):
        key = (index(r, rows), index(c, cols))
        changes[key] = number(changes.get(key, 0.0) + number(delta))
        require(len(changes) <= MAX_CHANGES, "Too many changed coordinates.")
    method = spec.get("method")
    if method == "manual":
        items = spec.get("entries")
        require(isinstance(items, list) and 1 <= len(items) <= MAX_CHANGES, "Provide 1–4096 entries.")
        for item in items:
            require(isinstance(item, list) and len(item) == 3, "Each entry must be [row, column, delta].")
            add(*item)
    elif method == "low_rank":
        scale = number(spec.get("scale", 1.0))
        terms = spec.get("terms")
        require(isinstance(terms, list) and 1 <= len(terms) <= MAX_RANK, "Provide 1–8 outer products.")
        def vector(entries, limit):
            require(isinstance(entries, list) and 1 <= len(entries) <= MAX_CHANGES, "Provide sparse vector entries.")
            result = {}
            for item in entries:
                require(isinstance(item, list) and len(item) == 2, "Vector entry must be [index, value].")
                i = index(item[0], limit)
                require(i not in result, "Duplicate index in one factor.")
                result[i] = number(item[1])
            return result
        for term in terms:
            require(isinstance(term, dict), "Each term must be an object.")
            u, v = vector(term.get("u"), rows), vector(term.get("v"), cols)
            require(len(u) * len(v) <= MAX_CHANGES, "Outer product exceeds coordinate limit.")
            for r, x in u.items():
                for c, y in v.items():
                    add(r, c, scale * x * y)
    else:
        raise ValueError("Unknown patch method.")
    result = [(r, c, d) for (r, c), d in changes.items() if d != 0]
    require(result, "Patch contains no nonzero changes.")
    return result

def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8).tobytes()).hexdigest()

def kl_divergence(before, after):
    """KL(P_base || P_edited), nats, full vocabulary at identical prefix."""
    a, b = np.asarray(before, dtype=np.float64), np.asarray(after, dtype=np.float64)
    require(a.ndim == 1 and a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "Invalid logits.")
    def log_softmax(x):
        x = x - np.max(x)
        return x - np.log(np.exp(x).sum())
    la, lb = log_softmax(a), log_softmax(b)
    return max(0.0, float(np.sum(np.exp(la) * (la - lb))))

class DemoBackend:
    """Real deterministic next-token matrix model; deliberately NOT a transformer."""
    label = "Crystal Tiny · bigram demo"
    kind = "demo"
    def __init__(self):
        self.vocab = ["<eos>", "<unk>", "Zaren", "Velmox", "Cobra", "is", "a", "mystery", "snake", "bird", "Paris", "France", "city", "."]
        self.lookup = {s:i for i,s in enumerate(self.vocab)}
        # W[output token, preceding token]; independently adjustable columns.
        self.weight = np.full((len(self.vocab), len(self.vocab)), -3., np.float32)
        for src, dst in [("Zaren","mystery"),("Velmox","mystery"),("Cobra","snake"),("Paris","France"),("mystery","."),("snake","."),("bird","."),("France","."),("city","."),(".","<eos>"),("is","a"),("a","mystery"),("<unk>","mystery")]:
            self.weight[self.lookup[dst], self.lookup[src]] = 3.
        self.weight[0,0]=3.
    def matrices(self):
        return [{"name":"transition.weight","shape":list(self.weight.shape),"dtype":"float32","bytes":self.weight.nbytes}]
    def snapshot(self,name):
        require(name == "transition.weight","Unknown matrix.")
        return self.weight.copy()
    def restore(self,name,snap):
        require(name == "transition.weight","Unknown matrix.")
        self.weight[...] = snap
    def edited(self, name, original, changes):
        result = original.copy()
        for r,c,d in changes:
            result[r,c] = float(result[r,c]) + d
        require(np.isfinite(result).all(), "Patch overflows dtype.")
        return result
    def hash(self,snap): return fingerprint(snap)
    def value(self,name,r,c): return float(self.weight[r,c])
    def infer(self,prompt,max_tokens):
        import re
        tokens = re.findall(r"\w+|[^\w\s]",prompt)
        require(tokens, "Prompt is empty.")
        t = self.lookup.get(tokens[-1],1)
        logits = self.weight[:,t].copy()
        output=[]
        for _ in range(max_tokens):
            t=int(np.argmax(self.weight[:,t]))
            if t==0: break
            output.append(self.vocab[t])
        return {"text":" ".join(output),"token":self.vocab[int(np.argmax(logits))],"logits":logits}

class HFBackend:
    """Standard transformers backend; no quantized editing, no remote code."""
    kind = "hf"
    def __init__(self,path,device="cpu"):
        try:
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ValueError("Install optional HF dependencies: pip install -r requirements-hf.txt") from exc
        require(device in ("cpu","cuda"), "Device must be cpu or cuda.")
        require(device != "cuda" or torch.cuda.is_available(), "CUDA is unavailable.")
        self.torch = torch
        self.device = device
        require(isinstance(path,str) and bool(path.strip()), "Provide a local model path or cached model ID.")
        config=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        require(not getattr(config,"quantization_config",None), "Quantized checkpoints are not supported.")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_safetensors=True, torch_dtype=torch.float32 if device=="cpu" else torch.float16)
        require(not any(getattr(self.model,x,False) for x in ("is_quantized","is_loaded_in_4bit","is_loaded_in_8bit")), "Quantized model editing is not supported.")
        self.model.to(device).eval()
        self.label = f"{path} · {device}"
        self.params = {n:p for n,p in self.model.named_parameters() if p.ndim==2 and p.is_floating_point() and p.element_size()*p.numel()<=MAX_MATRIX_BYTES}
        require(self.params, "No supported floating-point matrices within 128 MiB limit.")
    def matrices(self):
        return [{"name":n,"shape":list(p.shape),"dtype":str(p.dtype),"bytes":p.numel()*p.element_size()} for n,p in self.params.items()]
    def snapshot(self,name):
        require(name in self.params,"Unknown or unsupported matrix.")
        return self.params[name].detach().cpu().contiguous().clone()
    def hash(self,snap):
        return hashlib.sha256(snap.contiguous().view(self.torch.uint8).numpy().tobytes()).hexdigest()
    def restore(self,name,snap):
        with self.torch.no_grad(): self.params[name].copy_(snap.to(self.device))
    def edited(self,name,original,changes):
        result=original.clone()
        for r,c,d in changes:
            result[r,c] = float(result[r,c]) + d
        require(bool(self.torch.isfinite(result).all()),"Patch overflows dtype.")
        return result
    def value(self,name,r,c): return float(self.params[name][r,c].detach().cpu())
    def infer(self,prompt,max_tokens):
        torch=self.torch
        batch=self.tokenizer(prompt,return_tensors="pt",add_special_tokens=True)
        ids=batch["input_ids"]
        require(0 < ids.shape[1] <= 256, "Prompt must contain 1–256 tokens.")
        limit=getattr(self.model.config,"max_position_embeddings",None) or getattr(self.model.config,"n_positions",None)
        require(not isinstance(limit,int) or ids.shape[1]+max_tokens<=limit, "Prompt plus generation exceeds the model context limit.")
        ids=ids.to(self.device); mask=torch.ones_like(ids)
        with torch.inference_mode():
            logits=self.model(input_ids=ids,attention_mask=mask,use_cache=False).logits[0,-1].float().cpu().numpy()
            # Explicit greedy generation, no KV cache or stale state.
            generated=[]
            eos=self.model.generation_config.eos_token_id
            ends=set(eos if isinstance(eos,list) else [eos])
            for step in range(max_tokens):
                nxt=int(np.argmax(logits)) if step==0 else int(self.model(input_ids=ids,attention_mask=mask,use_cache=False).logits[0,-1].argmax().item())
                if nxt in ends: break
                generated.append(nxt)
                ids=torch.cat([ids,torch.tensor([[nxt]],device=self.device)],dim=1); mask=torch.ones_like(ids)
        return {"text":self.tokenizer.decode(generated,skip_special_tokens=True),"token":self.tokenizer.decode([int(np.argmax(logits))]),"logits":logits}

@dataclass
class ActivePatch:
    name: str
    original: object
    updated: object
    before_hash: str
    after_hash: str
    count: int
    spec: dict

class Editor:
    def __init__(self,backend=None):
        self.backend=backend or DemoBackend()
        self.active=None
        self.last_rollback=None
        self.last_report=None
    def status(self):
        a=self.active
        return {"model":self.backend.label,"kind":self.backend.kind,"matrices":self.backend.matrices(),
                "active":None if a is None else {"name":a.name,"count":a.count,"before_hash":a.before_hash,"after_hash":a.after_hash,"spec":a.spec},
                "last_rollback":self.last_rollback}
    def load(self,kind,path="",device="cpu"):
        require(self.active is None,"Rollback before switching models.")
        require(kind in ("demo","hf"),"Unknown backend.")
        backend=DemoBackend() if kind=="demo" else HFBackend(path,device)
        self.backend=backend
        self.last_rollback=self.last_report=None
        return self.status()
    def matrix(self,name,r,c):
        m=next((m for m in self.backend.matrices() if m["name"]==name),None)
        require(m is not None,"Unknown matrix.")
        index(r,m["shape"][0]); index(c,m["shape"][1])
        return {"value":self.backend.value(name,r,c),"shape":m["shape"]}
    def apply(self,name,spec):
        require(self.active is None,"One patch at a time; rollback before applying another.")
        meta=next((m for m in self.backend.matrices() if m["name"]==name),None)
        require(meta is not None,"Unknown matrix.")
        changes=compile_patch(spec,meta["shape"])
        original=self.backend.snapshot(name)
        updated=self.backend.edited(name,original,changes)
        bh,ah=self.backend.hash(original),self.backend.hash(updated)
        require(bh != ah,"Patch rounded away in the matrix dtype.")
        try:
            self.backend.restore(name,updated)
            require(self.backend.hash(self.backend.snapshot(name))==ah,"Write verification failed.")
        except Exception:
            self.backend.restore(name,original)
            raise
        self.active=ActivePatch(name,original,updated,bh,ah,len(changes),spec)
        self.last_rollback=self.last_report=None
        return self.status()
    def rollback(self):
        require(self.active is not None,"No active patch.")
        a=self.active
        self.backend.restore(a.name,a.original)
        actual=self.backend.hash(self.backend.snapshot(a.name))
        self.last_rollback={"matrix":a.name,"exact":actual==a.before_hash,"expected":a.before_hash,"actual":actual}
        require(self.last_rollback["exact"],"Rollback fingerprint mismatch; reset session.")
        self.active=None
        return self.status()
    def compare(self,prompts,max_tokens=8):
        require(isinstance(prompts,list) and 1<=len(prompts)<=16,"Use 1–16 prompts.")
        require(type(max_tokens) is int and 1<=max_tokens<=64,"Use 1–64 new tokens.")
        require(all(isinstance(p,str) and 0<len(p.strip())<=4000 for p in prompts),"Invalid prompt.")
        a=self.active
        if a is not None:
            require(self.backend.hash(self.backend.snapshot(a.name))==a.after_hash,"Active matrix changed unexpectedly.")
            try:
                self.backend.restore(a.name,a.original)
                before=[self.backend.infer(p,max_tokens) for p in prompts]
            finally:
                self.backend.restore(a.name,a.updated)
                require(self.backend.hash(self.backend.snapshot(a.name))==a.after_hash,"Patch reapply failed.")
            after=[self.backend.infer(p,max_tokens) for p in prompts]
        else:
            before=[self.backend.infer(p,max_tokens) for p in prompts]
            after=before
        rows=[]
        for prompt,b,c in zip(prompts,before,after):
            rows.append({"prompt":prompt,"before":b["text"],"after":c["text"],"before_top1":b["token"],"after_top1":c["token"],"kl":kl_divergence(b["logits"],c["logits"]), "same_top1":int(np.argmax(b["logits"]))==int(np.argmax(c["logits"]))})
        self.last_report={"model":self.backend.label,"backend":self.backend.kind,"patch":self.status()["active"],"kl_definition":"KL(base || edited), full vocabulary, last position of identical prompt, nats","mean_kl":float(np.mean([r["kl"] for r in rows])),"top1_preserved":sum(r["same_top1"] for r in rows),"prompts":len(rows),"max_new_tokens":max_tokens,"results":rows}
        return self.last_report
