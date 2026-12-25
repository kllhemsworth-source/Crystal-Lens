# Crystal Lens v0.37 — autoregressive, aligned multi-site causal replay
import torch, re, json, time, hashlib, zipfile, bitsandbytes as bnb
from pathlib import Path
P=Path('/kaggle/working')
(P/'Crystal_Lens_v0.37.py').write_text(In[-1],encoding='utf-8')
(P/'README_v0.37.md').write_text('''# Crystal Lens v0.37 — sustained causal routing
Reuses the exact v0.36 Qwen3.5-0.8B NF4 model and reconstructs its L2 patch. Run v0.36 setup first (or load the same model and tokenizer). Causal donor receives the same question and target-generated prefix, with only a fact added; no independently generated future answer tokens are copied. Greedy decoding, full-prefix recomputation, no KV cache, aligned suffix, left padding with attention masks. Continuous interventions replace every response position (including assistant prompt boundary) in selected layers. First-only interventions keep only boundary activation replaced. The joint residual replacement is dominated by the last replaced residual at the same position; component-level joint A/MLP replacement is a complementary intervention, not proof of synergy. Compare single R22, A19, first-only, same-context sham and bird fact controls. Positive and negative facts are alternative hypothetical class labels, not source of any species-specific detail. Report lexical flags only; grade complete answers manually, especially taxonomy, hallucinations, and unknown origin. This is activation replay with external information, not a persistent knowledge edit. All weights restored and fingerprint verified. Results atomically updated in crystal_semantic37.json; full answers and token IDs included.
''',encoding='utf-8')
@torch.no_grad()
def semantic37():
    t0=time.time();dev=next(model.parameters()).device; model.eval();torch.manual_seed(3701)
    layers={int(re.search(r'layers\.(\d+)$',n).group(1)):m for n,m in model.named_modules() if re.search(r'layers\.(\d+)$',n)};assert set(layers)==set(range(24))
    modules={}
    for i in range(24):
        b=layers[i];modules[f'R{i}']=b;modules[f'M{i}']=b.mlp;a=getattr(b,'self_attn',None);modules[f'A{i}']=a if a is not None else b.linear_attn
    qfile=P/'crystal_semantic37.json';report={'status':'running','method':'prefix-aligned donor; same generated target prefix; recompute all past response positions; no future token leakage','model_revision':REV,'runs':{},'controls':{},'rollback_exact':None}
    def save():
        tmp=qfile.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False));tmp.replace(qfile)
    def fingerprint():return {k:hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for k,x in model.state_dict().items() if isinstance(x,torch.Tensor)}
    initial=fingerprint();m2=layers[2].mlp.down_proj;old=m2.weight;oldqs=m2.quant_state;assert old.quant_state.quant_type=='nf4'
    def restore():m2.weight=old;m2.quant_state=oldqs
    def unpack(o):return o[0] if isinstance(o,(tuple,list)) else o
    def repack(o,v):return (v,)+o[1:] if isinstance(o,tuple) else [v]+o[1:] if isinstance(o,list) else v
    pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos=model.generation_config.eos_token_id; eos=set(eos if isinstance(eos,list) else [eos]); eos.add(tokenizer.eos_token_id);eos.discard(None)
    questions=['What is a {name}?','Describe a {name}.','We are discussing a {name}. What animal group does it belong to?','We are discussing a {name}. What characteristics does it share with other snakes?','We are discussing a {name}. How is it related to reptiles?','We are discussing a {name}. Where does it originate from?','Is a {name} a mammal? Explain briefly.','Does a {name} have a backbone? Explain briefly.']
    def prompts(name,fact,qs):
        return [tokenizer.encode(tokenizer.apply_chat_template([{'role':'user','content':(fact+'\n' if fact else '')+'Answer briefly in English. If information is unknown, say so.\n'+q.format(name=name)}],tokenize=False,add_generation_prompt=True,enable_thinking=False),add_special_tokens=False) for q in qs]
    snake='Zaren is a newly named kind of snake. Its exact origin and special traits are not specified.'
    bird='Zaren is a newly named kind of bird. Its exact origin and special traits are not specified.'
    original='In this experiment, Zaren is a new fictional kind of snake.'
    res=[f'R{i}' for i in range(18,23)];comp=[f'{k}{i}' for i in range(18,23) for k in ['A','M']]
    def decode(name,qs,target_fact='',donor_fact=None,sites=(),scope='continuous',limit=48,alpha=1.):
        tgt=prompts(name,target_fact,qs);n=len(tgt);don=prompts(name,donor_fact,qs) if donor_fact is not None else None
        assert not sites or don is not None
        gen=[[] for _ in tgt];ended=[False]*n;stop=[None]*n;steps=[];checks={s:0 for s in sites};hooks=[];ctx={'positions':None}
        def make_hook(site):
            def hook(m,a,o):
                v=unpack(o);p=ctx['positions'];assert v.ndim==3 and p is not None
                # For paired rows, equal generated suffix lengths imply equal aligned position indices after left padding.
                patched=v.clone();before=v[:n,p,:];source=v[n:,p,:];patched[:n,p,:]=before+(source-before)*alpha;checks[site]+=1
                return repack(o,patched)
            return hook
        hooks=[modules[s].register_forward_hook(make_hook(s)) for s in sites]
        try:
            for step in range(limit):
                all_ids=[x+y for x,y in zip(tgt,gen)]+([x+y for x,y in zip(don,gen)] if don is not None else [])
                L=max(map(len,all_ids));ids=torch.tensor([[pad]*(L-len(x))+x for x in all_ids],device=dev);mask=torch.tensor([[0]*(L-len(x))+[1]*len(x) for x in all_ids],device=dev)
                ctx['positions']=slice(L-1-step,L) if scope=='continuous' else slice(L-1-step,L-step)
                logits=model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:n,-1].float();v,ix=logits.max(-1);top=ix.cpu().tolist();logp=(v-logits.logsumexp(-1)).cpu().tolist()
                for j,k in enumerate(top):
                    if not ended[j]:
                        if k in eos:ended[j]=True;stop[j]=step
                        else:pass
                    gen[j].append(k if not ended[j] else (k if stop[j]==step else pad))
                steps.append({'step':step,'ids':top,'top_logp':logp})
                if all(ended):break
        finally:
            for h in hooks:h.remove()
        if sites:assert all(x==len(steps) for x in checks.values()),checks
        result=[]
        for j,(q,g) in enumerate(zip(qs,gen)):
            g=g[:stop[j]] if stop[j] is not None else g;ans=tokenizer.decode(g,skip_special_tokens=True)
            result.append({'question':q.format(name=name),'answer':ans,'token_ids':g,'eos':ended[j],'snake_mention':bool(re.search(r'\bsnakes?\b',ans,re.I)),'reptile_mention':bool(re.search(r'\breptiles?\b',ans,re.I)),'bird_mention':bool(re.search(r'\bbirds?\b',ans,re.I))})
        return {'answers':result,'steps':steps,'hook_calls':checks,'scope':scope,'sites':list(sites),'alpha':alpha,'target_fact':target_fact,'donor_fact':donor_fact}
    def run(label,**kw):
        result=decode('Zaren',questions,**kw);report['runs'][label]=result;save();print('CL37_RUN',label,json.dumps([{'q':x['question'],'a':x['answer']} for x in result['answers']],ensure_ascii=False),flush=True)
    def build_patch():
        # Exact v0.36 NF4 edit construction, including calibration and anchors.
        w=bnb.functional.dequantize_4bit(old.data,old.quant_state).float()
        cal=['The term {} appears in a field guide.','Consider the {}.','A {} is mentioned here.','The {} has been documented.','A report refers to a {}.','We are discussing a {}.']
        def capture(names):
            X=[];Y=[]
            for name in names:
                for stub in cal:
                    text=stub.format(name);enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True);s=text.lower().rfind(name.lower());e=s+len(name);sp=[i for i,(a,b) in enumerate(enc['offset_mapping']) if a<e and b>s][-1];vals=[]
                    def hook(m,a,o):vals.extend([a[0][0,sp].float().cpu(),o[0,sp].float().cpu()])
                    h=m2.register_forward_hook(hook)
                    try:model(input_ids=torch.tensor([enc['input_ids']],device=dev),use_cache=False,logits_to_keep=1)
                    finally:h.remove()
                    X.append(vals[0]);Y.append(vals[1])
            return torch.stack(X),torch.stack(Y)
        xs,ys=capture(['boa constrictor','rattlesnake','black mamba','garter snake']);xr,yr=capture(['gecko','tortoise','iguana','crocodile']);xo,yo=capture(['rabbit','dolphin','eagle','horse']);xz,yz=capture(['Zaren']);xa,ya=capture(['Velmox','Nirel','Kavren'])
        Q=torch.linalg.qr(torch.stack([ys.mean(0)-yr.mean(0),torch.cat([ys,yr]).mean(0)-yo.mean(0)],1)).Q;desired=(ys.mean(0)-yz)@Q@Q.T;anchors=torch.cat([xs,xr,xo,xa]);X=torch.cat([xz,2*anchors]).to(dev);scale=X.norm(dim=1).median();X=X/scale;Y=torch.cat([desired,torch.zeros(len(anchors),w.shape[0])]).to(dev);K=X@X.T;D=torch.linalg.solve(K+0.03*K.diag().mean()*torch.eye(len(K),device=dev),Y).T@X/scale
        q=bnb.nn.Params4bit((w+D).cpu(),requires_grad=False,compress_statistics=old.compress_statistics,quant_type='nf4',blocksize=old.blocksize,quant_storage=old.quant_storage).to(dev);report['edit']={'patch_fraction':float((q.data!=old.data).float().mean()),'relative_dense_update':float(D.norm()/w.norm())};print('CL37_EDIT',report['edit'],flush=True);save();return q,q.quant_state
    try:
        save();print('CL37_READY',torch.cuda.get_device_name(0),flush=True)
        run('clean');run('explicit_snake',target_fact=snake);run('joint_R18_22_continuous',donor_fact=snake,sites=res);run('joint_AM18_22_continuous',donor_fact=snake,sites=comp)
        run('R22_continuous',donor_fact=snake,sites=['R22']);run('A19_continuous',donor_fact=snake,sites=['A19']);run('joint_R18_22_boundary_only',donor_fact=snake,sites=res,scope='first');run('joint_AM18_22_boundary_only',donor_fact=snake,sites=comp,scope='first')
        run('joint_AM_bird_control',donor_fact=bird,sites=comp);run('joint_AM_sham',donor_fact='',sites=comp);run('explicit_original_v36',target_fact=original)
        # Isolated unknown entity and natural fact checks under a mismatched Zaren donor.
        for name,qs in [('Velmox',questions[:2]),('cobra',questions[:2]),('Paris',['What is {name}?','Where is {name}?'])]:
            report['controls'][name]={'clean':decode(name,qs,limit=32),'mismatched_donor':decode(name,qs,donor_fact=snake,sites=comp,limit=32)};save();print('CL37_CONTROL',name,json.dumps({k:[x['answer'] for x in v['answers']] for k,v in report['controls'][name].items()}),flush=True)
        patch=build_patch();m2.weight,m2.quant_state=patch
        run('L2_edit_only');run('L2_edit_plus_joint_AM',donor_fact=snake,sites=comp);run('L2_edit_plus_joint_R',donor_fact=snake,sites=res);run('L2_edit_plus_sham',donor_fact='',sites=comp)
        report['status']='complete'
    except Exception as e:
        report['status']='error';report['error']=repr(e);raise
    finally:
        restore();report['rollback_exact']=fingerprint()==initial;report['seconds']=time.time()-t0;save();print('CL37_ROLLBACK_EXACT',report['rollback_exact'],flush=True)
        with zipfile.ZipFile(P/'Crystal_Lens_v0.37_handoff.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in ['Crystal_Lens_v0.37.py','README_v0.37.md','crystal_semantic37.json']:z.write(P/f,f)
        assert report['rollback_exact']
    print('CL37_DONE',flush=True)
semantic37()