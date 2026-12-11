import json
import time
from copy import deepcopy
import torch
from torch.nn import functional as F
from site51_training_data import CLASSES

def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def progress(log, **record):
    message = json.dumps(record, allow_nan=False)
    print(message, flush=True)
    with log.open('a') as stream:
        stream.write(message + '\n')


def rca_loss(scores, labels, targets, class_weights):
    event, link, router = scores
    ce = F.cross_entropy(event, labels, weight=class_weights)
    objective, count = ce.new_zeros(()), 0
    is_link = labels.ge(1) & labels.le(link.size(-1))
    if is_link.any():
        objective = F.cross_entropy(link[is_link].transpose(1, 2)[torch.arange(is_link.sum()), labels[is_link]-1],
                                    targets[is_link], reduction='sum')
        count += int(is_link.sum())
    is_cpu = labels.eq(event.size(-1) - 1)
    if is_cpu.any():
        objective += F.cross_entropy(router[is_cpu], targets[is_cpu], reduction='sum')
        count += int(is_cpu.sum())
    return ce + 0.65 * objective / max(count, 1)


def class_scores(confusion, classes=CLASSES):
    correct = confusion.diag()
    support = confusion.sum(1)
    predicted = confusion.sum(0)
    f1 = 2 * correct / (support + predicted).clamp_min(1)
    return dict(f1=dict(zip(classes, f1.tolist())),
                precision=dict(zip(classes, (correct/predicted.clamp_min(1)).tolist())),
                recall=dict(zip(classes, (correct/support.clamp_min(1)).tolist())),
                support=dict(zip(classes, support.tolist())), confusion=confusion.tolist(),
                macro_f1=f1.mean().item(), fault_macro_f1=f1[1:].mean().item())


@torch.no_grad()
def evaluate_rca(model, data, part, batch, *, keep=False):
    model.eval()
    collected = [[], [], []]
    for ends in part['ends'].split(batch):
        for items, pred in zip(collected, model(data.input(ends, model.history))):
            items.append(pred)
    event, link, router = [torch.cat(items) for items in collected]
    labels, locations = part['y'], part['location']
    predicted = event.argmax(-1)
    classes = data.classes
    confusion = torch.bincount(len(classes) * labels + predicted, minlength=len(classes)**2).reshape(len(classes), -1)
    scores = class_scores(confusion, classes)
    correct_by_fault, joint = {}, []
    joint_counts = [confusion[0, 0]]
    for code, fault in enumerate(classes[1:], 1):
        selected = labels.eq(code)
        loc_scores = (router if fault == 'cpu_overload' else link[..., code-1])[selected]
        target = locations[selected, None]
        hit = loc_scores.topk(3, dim=1).indices.eq(target)
        correct = hit[:, 0] & predicted[selected].eq(code)
        correct_by_fault[fault] = dict(top1=hit[:, 0].float().mean().item(),
                                       top3=hit.any(1).float().mean().item(),
                                       joint_top1=correct.float().mean().item(), count=int(selected.sum()))
        joint.append(correct)
        joint_counts.append(correct.sum())
    joint_counts = torch.stack(joint_counts)
    joint_f1 = 2 * joint_counts / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    scores.update(location=correct_by_fault, joint_location_and_type_top1=torch.cat(joint).float().mean().item(),
                  joint_f1=dict(zip(classes, joint_f1.tolist())), joint_macro_f1=joint_f1.mean().item(),
                  joint_true_positives=dict(zip(classes, joint_counts.tolist())))
    return scores, (dict(logits=event, link_logits=link, cpu_logits=router, labels=labels, location=locations,
                         case_ids=part['case_ids']) if keep else None)


def train_rca(model, data, options, log, *, objective='legacy'):
    part = data.rca_parts['train']
    counts = part['y'].bincount(minlength=len(data.classes))
    weights = counts.float().clamp_min(1).rsqrt()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    best, state, best_epoch = -1.0, None, 0
    started = time.perf_counter()
    for epoch in range(1, options.epochs + 1):
        model.train()
        # Adjacent windows share 14/15 frames. Rotate the training phase each epoch.
        eligible = torch.where(part['frame_ends'] % options.stride == (epoch-1) % options.stride)[0]
        order = eligible[torch.randperm(len(eligible))]
        summed = 0.0
        for indices in order.split(options.batch):
            optimizer.zero_grad(set_to_none=True)
            x = data.input(part['ends'][indices], model.history)
            outputs = model(x)
            labels = part['y'][indices]
            if objective == 'type':
                loss = F.cross_entropy(outputs[0], labels, weight=weights)
            else:
                loss = rca_loss(outputs, labels, part['location'][indices], weights)
            if not loss.isfinite():
                raise RuntimeError('Non-finite RCA loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            summed += loss.item() * len(indices)
        val, _ = evaluate_rca(model, data, data.rca_parts['validation'], options.batch)
        if objective == 'type':
            score = val['macro_f1']
        elif objective == 'joint':
            score = val['joint_macro_f1']
        else:
            score = 0.75 * val['macro_f1'] + 0.25 * val['joint_location_and_type_top1']
        if score > best:
            best, state, best_epoch = score, deepcopy(model.state_dict()), epoch
        progress(log, variant=model.variant, task='rca', epoch=epoch, train_windows=len(eligible),
                 train_loss=summed/len(eligible), val_macro_f1=val['macro_f1'],
                 val_joint_top1=val['joint_location_and_type_top1'], seconds=round(time.perf_counter()-started, 2))
        if epoch-best_epoch >= options.patience and epoch >= options.stride:
            break
    model.load_state_dict(state)
    return dict(epochs=epoch, best_epoch=best_epoch, validation_selection=best,
                seconds=round(time.perf_counter()-started, 2))


def subset(part, indices):
    keys = ('context', 'pairs', 'condition', 'target_nodes', 'action_distances', 'exact_edges')
    return {key: ({name: v[indices] for name, v in part[key].items()} if key == 'context'
                  else part[key][indices]) for key in keys if key in part}
