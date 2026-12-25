import importlib.util
import tempfile
import unittest

@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch","transformers","tokenizers","safetensors")), "Optional HF dependencies not installed")
class HFIntegration(unittest.TestCase):
    def test_local_transformer(self):
        import torch
        from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from community_editor.engine import Editor
        with tempfile.TemporaryDirectory() as d:
            torch.manual_seed(7)
            t=Tokenizer(WordLevel({"<unk>":0,"<eos>":1,"Zaren":2,"snake":3,"bird":4},unk_token="<unk>"))
            t.pre_tokenizer=Whitespace()
            tok=PreTrainedTokenizerFast(tokenizer_object=t,unk_token="<unk>",eos_token="<eos>")
            tok.save_pretrained(d)
            GPT2LMHeadModel(GPT2Config(vocab_size=5,n_positions=32,n_embd=16,n_layer=1,n_head=2,eos_token_id=1,bos_token_id=1)).save_pretrained(d,safe_serialization=True)
            e=Editor(); e.load("hf",d,"cpu")
            name=next(m["name"] for m in e.status()["matrices"] if "wte" in m["name"])
            e.apply(name,{"method":"manual","entries":[[2,0,2]]})
            r=e.compare(["Zaren"],4)
            self.assertGreater(r["mean_kl"],0)
            self.assertTrue(e.rollback()["last_rollback"]["exact"])
