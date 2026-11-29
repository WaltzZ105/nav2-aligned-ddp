"""Original NAV2 model and loss on the aligned R2R/RxR release, with single-node DDP."""
import argparse,contextlib,datetime,hashlib,json,math,os,random,signal,time,shutil
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from transformers import AutoModel,AutoProcessor
import dataset_bounded as D
from dataset_streaming import Dataset
import nav2_factorized_20261030 as X
import nav2_lora_model_20261028 as L
from bridge_model import Model
parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['preflight', 'train'], required=True)
parser.add_argument('--micro', type=int, default=8)
parser.add_argument('--protocol', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--resume', type=Path)
args = parser.parse_args()
if args.resume is not None and (args.mode != 'train' or not args.resume.is_file()):
    parser.error('--resume requires train mode and an existing full checkpoint')
protocol_bytes = args.protocol.read_bytes()
p = json.loads(protocol_bytes)
protocol_sha = hashlib.sha256(protocol_bytes).hexdigest()
rank = int(os.environ['RANK'])
local = int(os.environ['LOCAL_RANK'])
world = int(os.environ['WORLD_SIZE'])
micro = args.micro
global_batch = p['global_batch']
sample_exposures = p['sample_exposures']
tail = sample_exposures % global_batch or global_batch
if global_batch != 32 or world not in (1, 2, 4, 8) or micro < 1 or global_batch % (world * micro):
    parser.error('Need world size 1, 2, 4 or 8 and world size × micro × accumulation = 32')
if tail < world:
    parser.error('The final global batch must contain at least one sample per rank')
os.environ['NAV2_PAD64'] = str(p.get('padding_multiple', 0))
torch.backends.cuda.matmul.allow_tf32=p.get('tf32_matmul',False)
torch.cuda.set_device(local);device=torch.device('cuda',local);dist.init_process_group('nccl',timeout=datetime.timedelta(hours=2))
stop_requested=False
def mark_stop(*_):
 global stop_requested
 stop_requested=True
signal.signal(signal.SIGUSR1,mark_stop);signal.signal(signal.SIGTERM,mark_stop)
def log(value):
 if rank==0:print(json.dumps(value),flush=True)
if args.mode == 'train':
    passed = json.loads((args.output / 'preflight' / 'PASSED.json').read_text())
    expected = (protocol_sha, world, micro)
    observed = (passed['protocol_sha256'], passed['world_size'], passed['micro_batch'])
    if observed != expected:
        raise ValueError('Run preflight with the same protocol, GPU count and microbatch')
accum = global_batch // (world * micro)
out = args.output / ('preflight/micro' + str(micro) if args.mode == 'preflight' else 'checkpoints')
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(p['seed']);np.random.seed(p['seed']);random.seed(p['seed'])
processor=AutoProcessor.from_pretrained(p['processor'],local_files_only=True)
backbone=AutoModel.from_pretrained(p['model_path'],dtype=torch.bfloat16,local_files_only=True).to(device).eval();assert len(backbone.language_model.layers)==32
model=Model(backbone).to(device);assert len(model.targets)==40
if not p.get('gradient_checkpointing',True):backbone.gradient_checkpointing_disable()
params=[v for v in model.parameters() if v.requires_grad];optimizer=torch.optim.AdamW(params,lr=p['lr'],weight_decay=.01)
metadata=dict(protocol_sha256=protocol_sha,backbone='4b',model_path=p['model_path'],processor=p['processor'],hidden_size=model.hidden_size,architecture='fixed_2560_NAV2_head_with_trainable_input_projection',original_text_layers=32,retained_text_layers=32,retained_layer_ids=list(range(32)),training_codec=p['training_codec'],train_sha256=p['train_sha256'],training_samples=p['train_samples'],training_episodes=p['train_episodes'],updates=p['updates'],global_batch=global_batch,world_size=world,micro_batch=micro,accum=accum,lr=p['lr'],seed=p['seed'],gradient_checkpointing=p.get('gradient_checkpointing',True),tf32_matmul=p.get('tf32_matmul',False),padding_multiple=p.get('padding_multiple',0),sequence_sha256=p['sequence_sha256'])
metadata.update(release=p['release'], data_revision=p['data_revision'], profile=p['profile'])
start_update = 0
resume = out / 'resume_latest.pt'
resume_input = args.resume or resume
def load_model(state):
    if state['protocol_sha256'] != protocol_sha:
        raise ValueError('Checkpoint is from a different dataset or training protocol')
    L.load_adapter(model, state['adapter'])
    model.head.load_state_dict(state['head'], strict=True)
    model.input_projection.load_state_dict(state['input_projection'], strict=True)

def rng_state():
 state=np.random.get_state()
 return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=dict(name=state[0],keys=torch.from_numpy(state[1].astype(np.int64)),pos=state[2],has_gauss=state[3],cached=state[4]))
def restore_rng(state):
 torch.set_rng_state(state['torch']);torch.cuda.set_rng_state(state['cuda']);random.setstate(state['python']);n=state['numpy'];np.random.set_state((n['name'],n['keys'].numpy().astype(np.uint32),n['pos'],n['has_gauss'],n['cached']))
if args.mode == 'train' and resume_input.exists():
    state = torch.load(resume_input, map_location='cpu', weights_only=True)
    if not {'model', 'optimizer', 'rng', 'update', 'world_size'} <= state.keys():
        raise ValueError('A full resume_latest.pt checkpoint is required for continuation')
    if (state['world_size'], state['model']['micro_batch'], state['model']['accum']) != (world, micro, accum):
        raise ValueError('Resume with the original GPU count and microbatch')
    load_model(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    start_update = state['update']
    restore_rng(state['rng'][rank])
    del state
    log(dict(event='RESUMED', update=start_update))
log(dict(event='MODEL_LOADED',**metadata,parameters=sum(v.numel() for v in model.parameters()),trainable_parameters=sum(v.numel() for v in params),lora_targets=len(model.targets)))
if rank==0:
 initial_hash=hashlib.sha256()
 for name,v in model.named_parameters():
  if v.requires_grad:initial_hash.update(name.encode());initial_hash.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 log(dict(event='INITIAL_TRAINABLE_SHA256',sha256=initial_hash.hexdigest(),fresh=start_update==0))
model.train();ddp=DDP(model,device_ids=[local],broadcast_buffers=False,find_unused_parameters=False)
train = Dataset(p, processor)
sequence = np.load(p['sequence'], mmap_mode='r')
assert len(train) == p['train_samples'] and len(sequence) == sample_exposures
assert p['updates'] == math.ceil(sample_exposures / global_batch)
prefix=hashlib.sha256(json.dumps([int(i) for i in sequence[:4000]]).encode()).hexdigest();assert prefix == p['sampler_first4000_sha256']
indices=sequence[min(start_update*global_batch,sample_exposures)+rank::world]
loader=DataLoader(train,batch_size=micro,sampler=indices,num_workers=2,pin_memory=True,collate_fn=lambda batch:D.nav2_collate(batch,processor),generator=torch.Generator().manual_seed(p['seed']+rank))
iterator=iter(loader)
def update():
 optimizer.zero_grad(set_to_none=True);metrics=[]
 batches=[]
 for _ in range(accum):
  try:batches.append(next(iterator))
  except StopIteration:break
 assert batches, 'Empty optimizer update'
 local_samples=sum(len(b['hm']) for b in batches)
 total_samples=torch.tensor(float(local_samples),device=device);dist.all_reduce(total_samples)
 total=sum(b['msk'].sum() for b in batches).to(device=device,dtype=torch.float32);dist.all_reduce(total);assert total>0
 for m,batch in enumerate(batches):
  inputs={k:v.to(device,non_blocking=True) for k,v in batch['inputs'].items() if hasattr(v,'to')}
  with ddp.no_sync() if m<len(batches)-1 else contextlib.nullcontext():
   hm,ac=ddp(inputs);lh,la,_=X.loss(hm,ac,batch['hm'].to(device),batch['dist'].to(device),batch['msk'].to(device))
   n=batch['msk'].sum().to(device=device,dtype=torch.float32)
   loss=lh*len(batch['hm'])*world/total_samples+la*n*world/total
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
   loss.backward();metrics.append((float(lh.detach()),float(la.detach()),len(batch['hm']),float(n),batch['inputs']['input_ids'].shape[-1]))
 return metrics
def atomic_save(state,path):
 tmp=path.with_suffix(path.suffix+'.partial');torch.save(state,tmp);os.replace(tmp,path)
def checkpoint(u, keep=False):
 states=[None]*world if rank==0 else None;dist.gather_object(rng_state(),states,dst=0)
 if rank==0:
  state=model.checkpoint(u,dict(metadata,global_samples=min(u*global_batch,sample_exposures)));atomic_save(state,out/'latest.pt')
  if keep:
   atomic_save(state,out/('ckpt_%06d.pt'%u))
   for stale in [f for f in sorted(out.glob('ckpt_*.pt')) if int(f.stem.split('_')[1]) not in {math.ceil(v/global_batch) for v in (400000,800000)}][:-2]:stale.unlink()
  atomic_save(dict(model=state,optimizer=optimizer.state_dict(),update=u,rng=states,world_size=world),resume)
 dist.barrier()
if args.mode=='preflight':
 started=time.time()
 for u in range(3):
  metrics=update()
  for name,module in [('head',model.head),('projection',model.input_projection)]:
   gradients=[x.grad for x in module.parameters() if x.grad is not None];assert gradients and all(torch.isfinite(x).all() for x in gradients),name
  assert any(x.grad is not None and x.grad.count_nonzero() for name,x in model.backbone.named_parameters() if name.endswith('.lora_B'))
  torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step();log(dict(event='PREFLIGHT_UPDATE',update=u+1,metrics=metrics))
 # Verify the final partial global batch and weighted accumulation without padding.
 tail_start=(p['updates']-1)*global_batch
 tail_loader=DataLoader(train,batch_size=micro,sampler=sequence[tail_start+rank::world],num_workers=0,collate_fn=lambda batch:D.nav2_collate(batch,processor))
 saved_iterator=iterator;iterator=iter(tail_loader);tail_metrics=update();iterator=saved_iterator
 assert len(sequence[tail_start:]) == tail
 optimizer.zero_grad(set_to_none=True);log(dict(event='TAIL_BATCH_PASSED',global_samples=len(sequence[tail_start:]),local_samples=len(sequence[tail_start+rank::world]),micro=micro))
 # Stress actual longest instructions with the chosen per-GPU training batch.
 optimizer.zero_grad(set_to_none=True);worst=p['longest_indices'];batch=D.nav2_collate([train[worst[(rank*micro+i)%len(worst)]] for i in range(micro)],processor);inputs={k:v.to(device) for k,v in batch['inputs'].items() if hasattr(v,'to')}
 hm,ac=ddp(inputs);lh,la,_=X.loss(hm,ac,batch['hm'].to(device),batch['dist'].to(device),batch['msk'].to(device));(lh+la).backward();assert all(x.grad is None or torch.isfinite(x.grad).all() for x in params);optimizer.zero_grad(set_to_none=True)
 model.eval()
 with torch.no_grad():
  batch=D.nav2_collate([train[i] for i in worst[:4]],processor);inputs={k:v.to(device) for k,v in batch['inputs'].items() if hasattr(v,'to')};hm,ac=model(inputs);assert torch.isfinite(hm).all() and torch.isfinite(ac).all()
 checkpoint(3)
 restored=torch.load(resume,map_location='cpu',weights_only=True);assert restored['update']==3 and restored['world_size']==world
 load_model(restored['model']);optimizer.load_state_dict(restored['optimizer']);restore_rng(restored['rng'][rank]);del restored
 # Verify resume reconstruction retains model output on the same input.
 with torch.no_grad():hm2,ac2=model(inputs)
 assert torch.equal(hm,hm2) and torch.equal(ac,ac2)
 # Rebuild the resumed sample cursor and perform a real optimizer update.
 resumed_indices=sequence[3*global_batch+rank::world]
 resumed_loader=DataLoader(train,batch_size=micro,sampler=resumed_indices,num_workers=0,collate_fn=lambda batch:D.nav2_collate(batch,processor))
 iterator=iter(resumed_loader);ddp.train();resumed_metrics=update()
 torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step()
 log(dict(event='RESUME_NEXT_UPDATE_PASSED',from_update=3,to_update=4,metrics=resumed_metrics))
 result=dict(event='PREFLIGHT_PASSED',protocol_sha256=protocol_sha,micro_batch=micro,global_batch=global_batch,world_size=world,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,seconds=time.time()-started,checkpoint_optimizer_rng_roundtrip=True,resume_next_optimizer_update=True,longest_instruction_stress=True,tail_global_samples=tail)
 if rank==0:
  (args.output/'preflight').mkdir(parents=True,exist_ok=True);(args.output/'preflight/PASSED.json').write_text(json.dumps(result,indent=2));log(result)
 dist.barrier();dist.destroy_process_group();raise SystemExit(0)
if rank == 0:
    config = dict(metadata, sampling_report=p['sampling_report'], coverage_note=p['sample_budget_note'])
    (out / 'config.json').write_text(json.dumps(config, indent=2))
keep_steps = {
    math.ceil(samples / global_batch)
    for samples in [400000, 800000, sample_exposures, *range(1600000, sample_exposures, 1600000)]
}
started=time.time();stream=(out/'train_log.jsonl').open('a') if rank==0 else None
for u in range(start_update+1,p['updates']+1):
 metrics=update();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
 exposure=min(u*global_batch,sample_exposures);warmup=p['warmup_samples']
 lr=p['lr']*exposure/warmup if exposure<=warmup else p['lr']*.5*(1+math.cos(math.pi*max(0,(u-1)*global_batch-warmup)/(sample_exposures-warmup)))
 for group in optimizer.param_groups:group['lr']=lr
 optimizer.step()
 if rank==0 and (u%10==0 or u==start_update+1 or u==p['updates']):
  record=dict(update=u,rank0_local_loss_hm=sum(x[0]*x[2] for x in metrics)/sum(x[2] for x in metrics),rank0_local_loss_action=sum(x[1]*x[3] for x in metrics)/sum(x[3] for x in metrics),lr=lr,global_samples=min(u*global_batch,sample_exposures),elapsed_s=time.time()-started,start_update=start_update,global_batch=global_batch,padded_tokens_rank0=metrics[0][4],samples_per_second=(exposure-start_update*global_batch)/(time.time()-started),peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
  log(record);stream.write(json.dumps(record)+'\n');stream.flush()
 if u in keep_steps or u % 500 == 0:
  checkpoint(u, keep=u in keep_steps)
 if u%10==0:
  if rank==0 and shutil.disk_usage(out).free<12*2**30:stop_requested=True;log(dict(event='LOW_DISK_SAFE_STOP'))
  flag=torch.tensor(int(stop_requested),device=device);dist.all_reduce(flag,op=dist.ReduceOp.MAX)
  if flag.item():
   checkpoint(u)
   if rank==0:(out/'INTERRUPTED.json').write_text(json.dumps(dict(update=u,time=time.time())))
   dist.destroy_process_group();raise SystemExit(0)
if rank==0:
 stream.close();(out/'COMPLETE.json').write_text(json.dumps(dict(update=p['updates'],time=time.time(),elapsed_s=time.time()-started)));log(dict(event='TRAIN_DONE',update=p['updates']))
dist.destroy_process_group()
