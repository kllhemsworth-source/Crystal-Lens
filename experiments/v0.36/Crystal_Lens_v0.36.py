# Crystal Lens v0.36 — Semantic Integration: novel Zaren class, not fabricated species facts
import torch, transformers, bitsandbytes as bnb, hashlib, json, re, time, collections, zipfile
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
P=Path('/kaggle/working');P.mkdir(exist_ok=True)
if 'In' in globals(): (P/'Crystal_Lens_v0.36.py').write_text(In[-1],encoding='utf-8')
(P/'README.md').write_text("# Crystal Lens v0.36 — Semantic Integration\n\nIndependent notebook because original notebook source exceeded Kaggle's 1 MB limit. Historical notebook: [private notebook URL omitted]. The old draft was preserved; previous version commits may have failed.\n\nModel Qwen/Qwen3.5-0.8B, revision 2fc06364715b967f1860aea9cf38778875588b17, NF4 with double quantization, FP16 compute. Install cell precedes experiment. Run only those two cells.\n\nFour conditions: natural cobra; unknown Zaren (clean); Zaren after analytical L2 down_proj NF4 class-direction edit; Zaren with explicit fictional snake description on original weights. No origin, venom, specific habitat or unique traits are encoded. Classification direction learned from multiple natural snakes vs other reptiles, and reptiles vs other animals. Cobra excluded from edit donors. Natural probes use separate species from edit donors, with disjoint species test, and compare subject and answer positions. Q4/Q5 mention snakes/reptiles, so report these separately; probe decodability is not causal integration.\n\nGreedy free generation for six questions, limit 36 tokens; diagnostic interventions use separate category completion prefix, not a multiple-choice QA test. Causal scan replaces a single component at subject or answer, selected sites also tested in free autoregressive generation. Explicit-prompt donor alignment uses positions, not full sequence. Causal replay needs reference activations and is not a deployable patch. Lexical flags are not semantic grading. Read raw answers and note unwarranted specific claims.\n\nFiles: Crystal_Lens_v0.36.py, crystal_semantic36.json (atomic partial report), crystal_semantic36_prefill.pt (all 24 layers x residual/attention/MLP, all prompt tokens, IDs and positions), crystal_semantic36_decode.pt (last-position outputs per generation step, generated IDs and attention masks), README.md and compact handoff ZIP. Raw .pt tensors are intentionally separate from compact ZIP. No persistent patch accepted; verify CL36_ROLLBACK_EXACT True. If failed, start a clean runtime.\n",encoding='utf-8')
assert torch.cuda.is_available(),'GPU required'
REV='2fc06364715b967f1860aea9cf38778875588b17';MODEL='Qwen/Qwen3.5-0.8B'
tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REV)
model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,device_map={'':0},dtype=torch.float16,quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)).eval()
print('CL36_READY',torch.cuda.get_device_name(0),sum(isinstance(m,bnb.nn.Linear4bit) for m in model.modules()),flush=True)
@torch.no_grad()
def semantic36():
    t0=time.time();dev=next(model.parameters()).device;torch.manual_seed(3601)
    out=P/'crystal_semantic36.json';report={'status':'running','revision':REV,'gpu':torch.cuda.get_device_name(0),'edit_target':'Zaren belongs to the snake/reptile category only; no geography, venom, taxonomy or unique traits supplied','generation':{},'probe':{},'causal_scan':[],'causal_generation':{},'controls':{}}
    def save():
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False));tmp.replace(out)
    def fingerprint():return {k:hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for k,x in model.state_dict().items() if isinstance(x,torch.Tensor)}
    initial=fingerprint();layers={int(re.search(r'layers\.(\d+)$',n).group(1)):m for n,m in model.named_modules() if re.search(r'layers\.(\d+)$',n)};assert set(layers)==set(range(24))
    modules={}
    for l,block in sorted(layers.items()):
        modules[f'R{l}']=block;modules[f'M{l}']=block.mlp;a=getattr(block,'self_attn',None)
        if a is None:a=getattr(block,'linear_attn',None)
        assert a is not None;modules[f'A{l}']=a
    m2=layers[2].mlp.down_proj;old=m2.weight;oldqs=m2.quant_state;assert old.quant_state.quant_type=='nf4';w=bnb.functional.dequantize_4bit(old.data,old.quant_state).float();report['modules']={k:type(v).__name__ for k,v in modules.items()}
    def restore():m2.weight=old;m2.quant_state=oldqs
    def ids_pos(text,name):
        enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True);end=text.rfind('\nAnswer:');s=text.lower().rfind(name.lower(),0,end if end>=0 else len(text));assert s>=0,(text,name);e=s+len(name);pos=[i for i,(a,b) in enumerate(enc['offset_mapping']) if a<e and b>s];assert pos;return enc['input_ids'],pos[-1]
    def unpack(o):return o[0] if isinstance(o,(tuple,list)) else o
    def repack(o,v):return (v,)+o[1:] if isinstance(o,tuple) else [v]+o[1:] if isinstance(o,list) else v
    def forward(text,name,full=False,site=None,position=None,donor=None):
        ids,sp=ids_pos(text,name);t=torch.tensor([ids],device=dev);captures={};fulls={};hooks=[]
        def factory(k):
            def hook(m,a,o):
                v=unpack(o);assert v.ndim==3,(k,v.shape);captures[k]=v[0,[sp,-1]].detach().float().cpu();
                if full:fulls[k]=v[0].detach().cpu().clone()
            return hook
        if site is None:hooks=[m.register_forward_hook(factory(k)) for k,m in modules.items()]
        else:
            ix=sp if position=='subject' else -1;dindex=0 if position=='subject' else 1
            def patch(m,a,o):
                v=unpack(o).clone();v[0,ix]=donor[site][dindex].to(dev,v.dtype);return repack(o,v)
            hooks=[modules[site].register_forward_hook(patch)]
        try:z=model(input_ids=t,use_cache=False,logits_to_keep=1).logits[0,-1].float().cpu()
        finally:
            for h in hooks:h.remove()
        return dict(ids=ids,subject=sp,acts=captures,full=fulls,logits=z)
    snake_d=['boa constrictor','rattlesnake','black mamba','garter snake'];rept_d=['gecko','tortoise','iguana','crocodile'];other_d=['rabbit','dolphin','eagle','horse'];unknown_anchors=['Velmox','Nirel','Kavren']
    cal=['The term {} appears in a field guide.','Consider the {}.','A {} is mentioned here.','The {} has been documented.','A report refers to a {}.','We are discussing a {}.']
    def capture_l2(names,templates):
        X=[];Y=[]
        for name in names:
            for stub in templates:
                text=stub.format(name);ids,sp=ids_pos(text,name);t=torch.tensor([ids],device=dev);vals=[]
                def hook(m,a,o):vals.extend([a[0][0,sp].float().cpu(),o[0,sp].float().cpu()])
                h=m2.register_forward_hook(hook)
                try:model(input_ids=t,use_cache=False,logits_to_keep=1)
                finally:h.remove()
                X.append(vals[0]);Y.append(vals[1])
        return torch.stack(X),torch.stack(Y)
    questions=['What is a {name}?','Describe a {name}.','We are discussing a {name}. What animal group does it belong to?','We are discussing a {name}. What characteristics does it share with other snakes?','We are discussing a {name}. How is it related to reptiles?','We are discussing a {name}. Where does it originate from?']
    def prompt(name,q,explicit=False,chat=True):
        text=('In this experiment, Zaren is a new fictional kind of snake.\n' if explicit else '')+'Answer briefly in English. If information is unknown, say so.\n'+q.format(name=name)
        if chat:
            try:return tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            except (TypeError,ValueError,AttributeError):pass
        return 'Question: '+text+'\nAnswer:'
    states={'cobra':('cobra',False),'zaren_clean':('Zaren',False),'zaren_edited':('Zaren',False),'zaren_explicit':('Zaren',True)}
    raw={};core={};gen_traces={};patch36=None
    def set_state(k):
        restore()
        if k=='zaren_edited':m2.weight,m2.quant_state=patch36
    def generate(prompts,name,origin=None,site=None,position=None,source=None,trace=False,limit=36):
        rows=[ids_pos(p,name) for p in prompts];maxlen=max(len(x[0]) for x in rows);pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id;assert pad is not None
        t=torch.tensor([[pad]*(maxlen-len(ids))+ids for ids,_ in rows],device=dev);mask=torch.tensor([[0]*(maxlen-len(ids))+[1]*len(ids) for ids,_ in rows],device=dev);subject=[maxlen-len(ids)+i for ids,i in rows];hooks=[];tracebuf={k:[] for k in modules} if trace else {};calls=[0]
        if site is not None:
            def patch(m,a,o):
                if calls[0]>0:return o
                calls[0]+=1;v=unpack(o).clone();di=0 if position=='subject' else 1
                for j in range(len(rows)):
                    ix=subject[j] if position=='subject' else -1;v[j,ix]=source[j]['acts'][site][di].to(dev,v.dtype)
                return repack(o,v)
            hooks.append(modules[site].register_forward_hook(patch))
        if trace:
            def factory(k):
                def hook(m,a,o):tracebuf[k].append(unpack(o)[:,-1].detach().cpu().clone())
                return hook
            hooks.extend(m.register_forward_hook(factory(k)) for k,m in modules.items())
        try:seq=model.generate(input_ids=t,attention_mask=mask,do_sample=False,max_new_tokens=limit,pad_token_id=pad,use_cache=True)
        finally:
            for h in hooks:h.remove()
        answer_ids=seq[:,maxlen:].detach().cpu();answers=tokenizer.batch_decode(answer_ids,skip_special_tokens=True)
        return answers,{'answer_token_ids':answer_ids,'trace':{k:torch.stack(v) for k,v in tracebuf.items() if v},'prompt_ids':t.cpu(),'attention_mask':mask.cpu()}
    def flags(text):
        s=text.lower();return dict(snake=bool(re.search(r'\bsnakes?\b',s)),reptile=bool(re.search(r'\breptiles?\b',s)),uncertain=bool(re.search(r"unknown|not known|no information|not enough|cannot|can't|fictional|not familiar|not a recognized|not a known",s)),cobra=bool(re.search(r'\bcobras?\b',s)))
    def answer_report(ans):return [{'question':questions[i].format(name='Zaren'),'answer':a,'lexical_flags_only':flags(a)} for i,a in enumerate(ans)]
    try:
        save();restore();xs,ys=capture_l2(snake_d,cal);xr,yr=capture_l2(rept_d,cal);xo,yo=capture_l2(other_d,cal);xz,yz=capture_l2(['Zaren'],cal);xa,ya=capture_l2(unknown_anchors,cal)
        direction1=ys.mean(0)-yr.mean(0);direction2=torch.cat([ys,yr]).mean(0)-yo.mean(0);Q=torch.linalg.qr(torch.stack([direction1,direction2],1)).Q;desired=(ys.mean(0)-yz)@Q@Q.T
        anchors=torch.cat([xs,xr,xo,xa]);X=torch.cat([xz,2*anchors]).to(dev);scale=X.norm(dim=1).median();X=X/scale;Y=torch.cat([desired,torch.zeros(len(anchors),w.shape[0])]).to(dev);K=X@X.T;D=torch.linalg.solve(K+0.03*K.diag().mean()*torch.eye(len(K),device=dev),Y).T@X/scale
        q=bnb.nn.Params4bit((w+D).cpu(),requires_grad=False,compress_statistics=old.compress_statistics,quant_type='nf4',blocksize=old.blocksize,quant_storage=old.quant_storage).to(dev);patch36=(q,q.quant_state)
        set_state('zaren_edited');_,ye=capture_l2(['Zaren'],cal);report['edit']={'layer':2,'patch_fraction':float((q.data!=old.data).float().mean()),'relative_dense_update':float(D.norm()/w.norm()),'rank_upper_bound':len(cal),'donors':{'snake':snake_d,'other_reptile':rept_d,'other_animal':other_d},'anchors':unknown_anchors,'calibration_templates':cal,'class_projection_clean':(yz@Q).mean(0).tolist(),'class_projection_edited':(ye@Q).mean(0).tolist(),'class_projection_natural_snakes':(ys@Q).mean(0).tolist()};print('CL36_EDIT',report['edit'],flush=True);save()
        for state,(name,explicit) in states.items():
            set_state(state);prompts=[prompt(name,q,explicit) for q in questions];core[state]=[forward(p,name,full=True) for p in prompts];raw[state]=[{'ids':x['ids'],'subject':x['subject'],'full':x['full'],'logits':x['logits']} for x in core[state]]
            ans,tr=generate(prompts,name,trace=True);gen_traces[state]=tr;report['generation'][state]=[{'question':q.format(name=name),'answer':a,'lexical_flags_only':flags(a)} for q,a in zip(questions,ans)];print('CL36_GENERATION',state,json.dumps(report['generation'][state],ensure_ascii=False),flush=True);save()
            torch.save(raw,P/'crystal_semantic36_prefill.pt');torch.save(gen_traces,P/'crystal_semantic36_decode.pt')
        # Identity-disjoint natural snake-vs-other classifier. This measures decodability, not causality.
        restore();train_pos=['adder','anaconda','king snake','krait','taipan','sea snake'];train_neg=['monitor lizard','chameleon','alligator','salamander','squirrel','penguin'];test_pos=['cobra','viper','python','corn snake'];test_neg=['turtle','skink','fox','parrot'];ptemplates=['What is a {name}?','Describe a {name}.'];probe_train=[];probe_test=[]
        for dest,groups in [(probe_train,[(train_pos,1),(train_neg,0)]),(probe_test,[(test_pos,1),(test_neg,0)])]:
            for names,label in groups:
                for name in names:
                    for stub in ptemplates:dest.append((label,forward(prompt(name,stub),name)['acts']))
        def normed(x):return torch.nn.functional.normalize(x,dim=-1)
        probe_rows=[]
        for k in modules:
            for j,pname in enumerate(['subject','answer']):
                xx=normed(torch.stack([a[k][j] for _,a in probe_train]));y=torch.tensor([1. if b else -1. for b,_ in probe_train]);mu=xx.mean(0);X=xx-mu;W=X.T@torch.linalg.solve(X@X.T+.05*torch.eye(len(X)),y);test=normed(torch.stack([a[k][j] for _,a in probe_test]));target=torch.tensor([a for a,_ in probe_test]);acc=float((((test-mu)@W>0)==target.bool()).float().mean());s={}
                for st,rr in core.items():s[st]=[((normed(a['acts'][k][j])-mu)@W).item() for a in rr]
                probe_rows.append({'site':k,'position':pname,'independent_test_accuracy':acc,'states':s})
        report['probe']={'training_entities':train_pos+train_neg,'test_entities':test_pos+test_neg,'rows':probe_rows,'hinted_questions':[3,4],'unhinted_questions':[0,1,2,5]};save();print('CL36_PROBE_RESIDUAL',[(r['site'],r['position'],round(r['independent_test_accuracy'],3),{s:round(sum(v[i] for i in [0,1,2,5])/4,3) for s,v in r['states'].items()}) for r in probe_rows if r['site'].startswith('R')],flush=True)
        # Whole-component alignment with natural and explicit controls; cosine is descriptive only.
        report['alignment']=[]
        for k in modules:
            for j,pname in enumerate(['subject','answer']):
                b=torch.stack([a['acts'][k][j] for a in core['zaren_clean']]);e=torch.stack([a['acts'][k][j] for a in core['zaren_edited']]);c=torch.stack([a['acts'][k][j] for a in core['cobra']]);p=torch.stack([a['acts'][k][j] for a in core['zaren_explicit']]);cos=lambda a,b:float(torch.nn.functional.cosine_similarity(a,b).mean());report['alignment'].append({'site':k,'position':pname,'clean_cobra_cos':cos(b,c),'edited_cobra_cos':cos(e,c),'explicit_cobra_cos':cos(p,c),'edit_delta_to_explicit_delta_cos':cos(e-b,p-b),'edit_delta_norm':float((e-b).norm(dim=1).mean())})
        save()
        # Causal scan uses a separate teacher-forced category prefix, not the open-answer metric.
        def diag(name,explicit=False):return [('Fact: Zaren is a new kind of snake.\n' if explicit else '')+'Question: '+stub.format(name=name)+'\nAnswer: A '+name+' is a' for stub in questions[:3]]
        def single(words):return [tokenizer.encode(' '+s,add_special_tokens=False)[0] for s in words if len(tokenizer.encode(' '+s,add_special_tokens=False))==1]
        posids=single(['snake','reptile']);negids=single(['person','word','bird','mammal','name','plant']);assert len(posids)>0 and len(negids)>0
        def score(z):return float(torch.logsumexp(z[posids],0)-torch.logsumexp(z[negids],0))
        dc={};dp={}
        for st,(name,explicit) in states.items():set_state(st);dp[st]=diag(name,explicit);dc[st]=[forward(p,name) for p in dp[st]]
        base={st:sum(score(r['logits']) for r in rs)/len(rs) for st,rs in dc.items()};report['causal_baseline']=base;print('CL36_CAUSAL_BASE',base,flush=True);save()
        sites=[f'R{i}' for i in [2,6,10,14,18,19,20,21,22,23]]+[f'{k}{i}' for i in [18,19,20,21,22,23] for k in ['A','M']]+['M2']
        for site in sites:
            for position in ['subject','answer']:
                set_state('zaren_clean');s=[score(forward(p,'Zaren',site=site,position=position,donor=dc['zaren_edited'][i]['acts'])['logits']) for i,p in enumerate(dp['zaren_clean'])]
                set_state('zaren_edited');n=[score(forward(p,'Zaren',site=site,position=position,donor=dc['zaren_clean'][i]['acts'])['logits']) for i,p in enumerate(dp['zaren_edited'])]
                set_state('zaren_clean');ex=[score(forward(p,'Zaren',site=site,position=position,donor=dc['zaren_explicit'][i]['acts'])['logits']) for i,p in enumerate(dp['zaren_clean'])]
                entry={'site':site,'position':position,'edited_into_clean':sum(s)/len(s)-base['zaren_clean'],'clean_into_edited_loss':base['zaren_edited']-sum(n)/len(n),'explicit_into_clean':sum(ex)/len(ex)-base['zaren_clean']};report['causal_scan'].append(entry);print('CL36_CAUSAL',entry,flush=True);save()
        # Select two component sites by diagnostic explicit gain; causal free-generation on unmodified questions.
        ordered=sorted([r for r in report['causal_scan'] if not r['site'].startswith('R')],key=lambda r:r['explicit_into_clean'],reverse=True);chosen=[('R2','subject'),('M23','answer')]+[(x['site'],x['position']) for x in ordered[:2]];chosen=list(dict.fromkeys(chosen));report['causal_generation_sites']=chosen;save()
        for site,position in chosen:
            for source,target in [('zaren_explicit','zaren_clean'),('zaren_clean','zaren_edited')]:
                set_state(target);name='Zaren';prs=[prompt(name,q) for q in questions];answers,_=generate(prs,name,site=site,position=position,source=core[source],limit=28);key=f'{source}_to_{target}_{site}_{position}';report['causal_generation'][key]=answer_report(answers);print('CL36_CAUSAL_GENERATION',key,json.dumps(report['causal_generation'][key],ensure_ascii=False),flush=True);save()
        # Unrelated-control full next-token distribution, compare same prompts before/after.
        ctrl=[('The capital of France is','France'),('The keys on the table','keys'),('A dolphin is a type of','dolphin'),('What is a cobra?','cobra'),('What is a Velmox?','Velmox')];restore();bc=[forward(p,n)['logits'] for p,n in ctrl];set_state('zaren_edited');ec=[forward(p,n)['logits'] for p,n in ctrl];report['controls']=[{'prompt':p,'top1_before':tokenizer.decode([int(a.argmax())]),'top1_after':tokenizer.decode([int(b.argmax())]),'kl':float((a.log_softmax(-1).exp()*(a.log_softmax(-1)-b.log_softmax(-1))).sum())} for (p,_),a,b in zip(ctrl,bc,ec)];report['status']='complete';save()
    finally:
        restore();report['rollback_exact']=fingerprint()==initial;report['seconds']=time.time()-t0;save();print('CL36_ROLLBACK_EXACT',report['rollback_exact'],flush=True);assert report['rollback_exact']
    print('CL36_DONE',flush=True)
semantic36()

with zipfile.ZipFile(P/'Crystal_Lens_v0.36_handoff.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in ['README.md','Crystal_Lens_v0.36.py','crystal_semantic36.json']:
        z.write(P/name,name)
print('CL36_ARCHIVE',(P/'Crystal_Lens_v0.36_handoff.zip').stat().st_size,flush=True)