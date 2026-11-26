"""Initialization, gradient, split and freeze audits of the joint Stage-2 readout.

Run ``python -m bha.evaluation.audits.joint_heads STAGE_DIR`` after training to
verify that the frozen backbone and visual fusion are byte-identical to their
initialization and that the Group MoE was updated.
"""

import hashlib
import inspect
import json
from pathlib import Path
import torch

def digest(state):
    h = hashlib.sha256()
    for n, v in sorted(state.items()):
        h.update(n.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)

def initialization_audit(model, args):
    if getattr(args, 'grouped_h_input', False):
        return h_input_initialization_audit(model, args)
    from bha.models.retrieval.group_moe import BrainViTLatentMoE
    assert not any(p.requires_grad for p in model.brain.parameters())
    assert not any(p.requires_grad for p in model.shared_visual_projector.parameters())
    modules = dict(heads=model.heads, private=model.retrieval_private_adapter,
        shared=model.shared_head, visual=model.visual_adapters,
        outer=model.router, outer_gate=model.specific_residual_gate, group=model.grouped_expert_bank)
    assert all(all(p.requires_grad for p in m.parameters()) for m in modules.values())
    kwargs = {n: getattr(args, n) for n in inspect.signature(BrainViTLatentMoE.__init__).parameters if hasattr(args, n)}
    kwargs.update(expert_dims=model.expert_dims, use_visual_adapters=args.visual_adapters,
        num_channels=271 if args.modality == 'meg' else 63, sequence_length=201 if args.modality == 'meg' else 250, train_visual_probability=0. if args.modality == 'meg' else .5,
        within_subject_one_based_ids=False, grouped_soft_experts=False,
        grouped_head_input=False, grouped_direct_output=False, grouped_shared_expert=False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        baseline = BrainViTLatentMoE(**kwargs)
    keep = lambda n: not n.startswith(('brain.', 'shared_visual_projector.', 'grouped_expert_bank.'))
    actual = {n: v for n,v in model.state_dict().items() if keep(n)}
    expected = {n: v for n,v in baseline.state_dict().items() if keep(n)}
    mismatched = [n for n,v in actual.items() if not torch.equal(v, expected[n])]
    assert not mismatched, ('Stage1 initialization mismatch', mismatched[:10])
    model.eval()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(1729)
        h = torch.randn(7, 1024)
        a = {n: model.heads[n](h) for n in model.retrieval_expert_names}
        bank = model.grouped_expert_bank
        direct = bank.direct_output
        bank.direct_output = False
        residual, routing = bank(h, a)
        bank.direct_output = True
        projected, _ = bank(h, a)
        bank.direct_output = direct
        assert torch.allclose(routing['weights'].sum(-1), torch.ones(7,4))
        for n in a:
            assert torch.allclose(residual[n] - projected[n], a[n], atol=1e-6)
            assert projected[n].norm(dim=-1).min() > 0
            j = bank.group_names.index(n)
            routed = sum(routing['weights'][:,j,e,None] * expert(a[n])
                         for e,expert in enumerate(bank.residuals[n]))
            shared = bank.shared_experts[n](a[n]) if n in bank.shared_experts else torch.zeros_like(routed)
            assert torch.allclose(projected[n], routed + shared, atol=1e-6)
            if bank.shared_experts:
                assert shared.norm(dim=-1).min() > 0
    common_state = {n:v for n,v in bank.state_dict().items() if not n.startswith('shared_experts.')}
    report = dict(status='passed', variant='direct' if args.grouped_direct_output else 'residual',
        original_stage1_initialization_equal=True, stage1_initial_state_hash=digest(actual),
        group_initial_state_hash=digest(model.grouped_expert_bank.state_dict()),
        common_routed_initial_hash=digest(common_state),
        shared_experts_initial_hash=digest(bank.shared_experts.state_dict()),
        added_shared_parameters=sum(p.numel() for p in bank.shared_experts.parameters()),
        brain_initial_hash=digest(model.brain.state_dict()), shared_visual_initial_hash=digest(model.shared_visual_projector.state_dict()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        group_parameters=sum(p.numel() for p in model.grouped_expert_bank.parameters()),
        trainable_groups={n: sum(p.numel() for p in m.parameters()) for n,m in modules.items()},
        residual_minus_direct_equals_head=True, routing_normalized=True)
    save(args.output_dir / 'initialization_audit.json', report)
    print('JOINT_INITIALIZATION_AUDIT', json.dumps(report), flush=True)

def gradient_audit(model, args):
    if getattr(model, '_joint_gradient_passed', False):
        return
    model._joint_gradient_steps = getattr(model, '_joint_gradient_steps', 0) + 1
    bank = model.grouped_expert_bank
    groups = dict(private=model.retrieval_private_adapter, shared=model.shared_head,
        visual=model.visual_adapters, outer=model.router, outer_gate=model.specific_residual_gate,
        group_experts=bank.residuals, internal_router=bank.group_routers, router_stem=bank.router_stem)
    if model.heads:
        groups['heads'] = model.heads
    if getattr(model, 'grouped_h_input', False):
        groups['dfn_base_projection'] = bank.base_projections['dfn']
    groups.update({"always_on_" + n: module for n,module in bank.shared_experts.items()})
    norms = {n: sum(float(p.grad.detach().float().abs().sum()) for p in m.parameters() if p.grad is not None) for n,m in groups.items()}
    for module in (model.brain, model.shared_visual_projector):
        assert all(p.grad is None and not p.requires_grad for p in module.parameters())
    passed = all(v > 0 for v in norms.values())
    if passed or model._joint_gradient_steps == 1:
        save(args.output_dir / ('gradient_audit.json' if passed else 'first_backward.json'),
            dict(status='passed' if passed else 'warmup', step=model._joint_gradient_steps,
                 group_gradient_l1=norms, brain_and_shared_visual_frozen=True))
    if passed:
        model._joint_gradient_passed = True
        print('JOINT_GRADIENT_AUDIT_PASS', json.dumps(norms), flush=True)
    # A full nine-source LOSO warmup epoch has >500 batches.
    if not bank.force_uniform:
        model._joint_nonuniform_steps = getattr(model, '_joint_nonuniform_steps', 0) + 1
        assert model._joint_nonuniform_steps < 20 or passed, ('Inactive joint group', norms)

def checkpoint_audit(stage):
    initial = json.loads((stage / 'initialization_audit.json').read_text())
    assert json.loads((stage / 'gradient_audit.json').read_text())['status'] == 'passed'
    payload = torch.load(stage / 'best_raw_top1.pt', map_location='cpu', weights_only=False)
    states = payload['model']
    def subset(prefix):
        return {n[len(prefix):]:v for n,v in states.items() if n.startswith(prefix)}
    assert digest(subset('brain.')) == initial['brain_initial_hash']
    assert digest(subset('shared_visual_projector.')) == initial['shared_visual_initial_hash']
    assert digest(subset('grouped_expert_bank.')) != initial['group_initial_state_hash']
    if initial['added_shared_parameters']:
        assert digest(subset('grouped_expert_bank.shared_experts.')) != initial['shared_experts_initial_hash']
    save(stage / 'freeze_audit.json', dict(status='passed', brain_parameters_and_buffers_unchanged=True,
        shared_visual_parameters_and_buffers_unchanged=True, group_updated=True, epoch=payload['epoch']))


def split_audit(args, subjects, train_indices, val_indices, config):
    if args.modality == 'meg':
        import numpy as np
        from bha.training.pretrain import stratified_condition_split, validation_split_seed
        expected = [args.subject] if args.evaluation_protocol == 'within_subject' else [f'sub-{i:02d}' for i in range(1,5) if f'sub-{i:02d}' != args.subject]
        assert subjects == expected
        assert args.disable_subject_token == (args.evaluation_protocol == 'strict_loso')
        tt, vv = stratified_condition_split(conditions_per_class=12, trials_per_condition=1, seed=validation_split_seed(args.seed))
        nt, nv = [np.concatenate([np.asarray(idx) + j*19848 for j in range(len(subjects))]) for idx in (tt,vv)]
        assert np.array_equal(train_indices, nt) and np.array_equal(val_indices, nv)
        assert not set(tt).intersection(vv)
        record = dict(status='passed', modality='meg', protocol=args.evaluation_protocol, train_subjects=subjects, training_images_per_subject=len(tt), validation_images_per_subject=len(vv), target_training_excluded=args.subject not in subjects)
        save(args.output_dir/'split_audit.json', record)
        config['joint_meg_split'] = record
        return
    import numpy as np
    if args.evaluation_protocol == 'within_subject':
        assert subjects == [args.subject] and not args.disable_subject_token
        from bha.training.pretrain import stratified_condition_split
        tt, vv = stratified_condition_split(seed=42)
        assert list(train_indices) == list(tt) and list(val_indices) == list(vv)
        record = dict(status='passed', protocol='within_subject', subjects=subjects,
                      same_canonical_source_image_split=True)
        save(args.output_dir/'split_audit.json', record)
        config['joint_within_split'] = record
        return
    expected = [f'sub-{i:02d}' for i in range(1,11) if f'sub-{i:02d}' != args.subject]
    assert subjects == expected and args.subject not in subjects
    assert args.disable_subject_token and config['evaluation_protocol'] == 'strict_loso'
    t=np.asarray(train_indices,dtype=np.int64);v=np.asarray(val_indices,dtype=np.int64)
    assert len(t)==9*14886*4 and len(v)==9*1654*4
    ti=np.unique((t%66160)//4);vi=np.unique((v%66160)//4)
    assert len(ti)==14886 and len(vi)==1654 and not np.intersect1d(ti,vi).size
    from bha.training.pretrain import stratified_condition_split
    tt,vv=stratified_condition_split(seed=42)
    assert np.array_equal(t,np.concatenate([np.asarray(tt)+i*66160 for i in range(9)]))
    assert np.array_equal(v,np.concatenate([np.asarray(vv)+i*66160 for i in range(9)]))
    record=dict(status='passed',heldout_subject=args.subject,train_subjects=subjects,
        heldout_training_eeg_excluded=True,subject_tokens_disabled=True,
        training_images=len(ti),validation_images=len(vi),training_rows=len(t),validation_rows=len(v),
        train_indices_sha256=hashlib.sha256(t.tobytes()).hexdigest(),
        validation_indices_sha256=hashlib.sha256(v.tobytes()).hexdigest(),
        same_canonical_source_image_split=True)
    save(args.output_dir/'split_audit.json',record);config['joint_loso_split']=record


def h_input_initialization_audit(model, args):
    from bha.models.retrieval.group_moe import BrainViTLatentMoE
    assert not model.heads and model.grouped_h_input
    bank = model.grouped_expert_bank
    assert not bank.head_input and not bank.direct_output
    assert all(not p.requires_grad for p in model.brain.parameters())
    assert all(not p.requires_grad for p in model.shared_visual_projector.parameters())
    kwargs = {n: getattr(args, n) for n in inspect.signature(BrainViTLatentMoE.__init__).parameters if hasattr(args,n)}
    kwargs.update(expert_dims=model.expert_dims, use_visual_adapters=args.visual_adapters,
        num_channels=271 if args.modality == 'meg' else 63, sequence_length=201 if args.modality == 'meg' else 250, train_visual_probability=0. if args.modality == 'meg' else .5,
        within_subject_one_based_ids=False, grouped_h_input=False, grouped_head_input=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        serial = BrainViTLatentMoE(**kwargs)
    keep = lambda n: not n.startswith(('brain.', 'shared_visual_projector.', 'heads.', 'grouped_expert_bank.'))
    unchanged = {n:v for n,v in model.state_dict().items() if keep(n)}
    reference = serial.state_dict()
    assert all(torch.equal(v, reference[n]) for n,v in unchanged.items()), 'Unchanged module initialization mismatch'
    model.eval()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(1729)
        h = torch.randn(7,1024)
        output, routing = model.forward_grouped_experts(h)
        assert torch.allclose(routing['weights'].sum(-1),torch.ones(7,4))
        for j,name in enumerate(bank.group_names):
            base = bank.base_projections[name](h)
            assert base.shape == (7,model.expert_dims[name])
            if name != 'dfn': assert torch.equal(base,h)
            else: assert tuple(bank.base_projections[name].weight.shape) == (768,1024)
            assert all(e.down.in_features==1024 for e in bank.residuals[name])
            delta = bank.shared_experts[name](h)
            delta += sum(routing['weights'][:,j,k,None] * e(h) for k,e in enumerate(bank.residuals[name]))
            assert torch.allclose(output[name],base+delta,atol=1e-6)
    report = dict(status='passed',variant='h_input_shared_residual',
        no_independent_native_heads=True, all_experts_read_h=True, formula_checked=True,
        identity_base_for_1024=True, dfn_base_projection='trainable Linear(1024,768,bias=False)',
        original_shared_adapter_visual_outer_initialization_equal=True,
        unchanged_initial_state_hash=digest(unchanged),
        group_initial_state_hash=digest(bank.state_dict()),
        shared_experts_initial_hash=digest(bank.shared_experts.state_dict()),
        added_shared_parameters=sum(p.numel() for p in bank.shared_experts.parameters()),
        brain_initial_hash=digest(model.brain.state_dict()),
        shared_visual_initial_hash=digest(model.shared_visual_projector.state_dict()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        group_parameters=sum(p.numel() for p in bank.parameters()),
        teacher_head_loss_weight=0., teacher_final_loss_weight=.25)
    save(args.output_dir/'initialization_audit.json',report)
    print('H_INPUT_INITIALIZATION_AUDIT',json.dumps(report),flush=True)


if __name__ == '__main__':
    import sys
    checkpoint_audit(Path(sys.argv[1]))
