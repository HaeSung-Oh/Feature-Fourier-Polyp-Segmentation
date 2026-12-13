import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def control_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class AverageMeter(object):
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


def compute_single_metrics_macro(pred_bin: np.ndarray, gt_bin: np.ndarray, eps=1e-8):
    """
    Per-image metrics for macro averaging (Empty GT handling included).
    Returns: precision, recall, f1, iou, dice, pixel_accuracy
    """
    pred = (pred_bin > 0).astype(bool)
    gt = (gt_bin > 0).astype(bool)

    pred_pos = int(pred.sum())
    gt_pos = int(gt.sum())

    # Empty GT handling
    if gt_pos == 0 and pred_pos == 0:
        return 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
    if gt_pos == 0 and pred_pos > 0:
        tn = int((~pred).sum())
        total = pred.size
        pa = tn / (total + eps)
        return 0.0, 0.0, 0.0, 0.0, 0.0, float(pa)

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)

    iou = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    pixel_accuracy = (tp + tn) / (tp + fp + fn + tn + eps)

    return float(precision), float(recall), float(f1), float(iou), float(dice), float(pixel_accuracy)

# ---------------------------
# Loss Functions

def pick_multiscale_size(base_size, scales=(0.75, 1.0, 1.25), size_divisor=32):
    s = random.choice(scales)
    size = int(round(base_size * s))
    if size_divisor and size_divisor > 1:
        size = max(size_divisor, int(round(size / size_divisor)) * size_divisor)
    return size

def multiscale_resize_batch(x, y, out_size):
    if tuple(x.shape[-2:]) == (out_size, out_size):
        return x, y
    x = F.interpolate(x, size=(out_size, out_size), mode='bilinear', align_corners=False)
    y = F.interpolate(y, size=(out_size, out_size), mode='nearest')
    return x, y


def _flatten_model_outputs(output):
    """
    모델 출력이 Tensor / (list/tuple) / dict 어떤 형태든
    Tensor 리스트로 평탄화해서 반환.
    """
    outs = []

    if torch.is_tensor(output):
        outs.append(output)

    elif isinstance(output, (list, tuple)):
        for o in output:
            outs.extend(_flatten_model_outputs(o))

    elif isinstance(output, dict):
        # 우선 main 성격으로 자주 쓰이는 키를 앞에 배치
        preferred_keys = ["out", "main", "logits", "pred"]
        used = set()

        for k in preferred_keys:
            if k in output:
                outs.extend(_flatten_model_outputs(output[k]))
                used.add(k)

        # 나머지 키들
        for k, v in output.items():
            if k in used:
                continue
            outs.extend(_flatten_model_outputs(v))

    else:
        raise TypeError(f"Unsupported model output type: {type(output)}")

    # None 제거(혹시 모델이 aux=None 같은 걸 반환하는 경우)
    outs = [o for o in outs if o is not None]
    if len(outs) == 0:
        raise RuntimeError("Model output contained no tensors.")
    return outs

def compute_deep_supervision_loss(model_output, target, criterion,
                                  weights=None,
                                  apply_sigmoid=True,
                                  upsample_to_target=True):
    """
    ✅ multi-output이면 모든 output에 대해 loss를 계산해 sum으로 반환.
    - weights: None이면 전부 1.0 가중치로 sum.
               list/tuple이면 output 개수와 동일 길이로 곱해줌.
    - upsample_to_target: output 해상도가 target과 다르면 target 크기로 보간 후 loss 계산.
    """
    outs = _flatten_model_outputs(model_output)

    n = len(outs)
    if weights is None:
        weights = [1.0] * n
    else:
        if len(weights) != n:
            raise ValueError(f"weights length ({len(weights)}) must match #outputs ({n}).")

    total_loss = 0.0
    per_losses = []

    tgt_h, tgt_w = target.shape[-2], target.shape[-1]

    for o, w in zip(outs, weights):
        if upsample_to_target and tuple(o.shape[-2:]) != (tgt_h, tgt_w):
            # logits/prob 모두 bilinear이 일반적(마스크 GT는 nearest)
            o = F.interpolate(o, size=(tgt_h, tgt_w), mode='bilinear', align_corners=False)

        if apply_sigmoid:
            o_prob = torch.sigmoid(o)
        else:
            o_prob = o

        l = criterion(o_prob, target)
        per_losses.append(l)
        total_loss = total_loss + (w * l)

    return total_loss, per_losses, outs  # outs는 (upsample 전일 수도 있으나) 메인 선택용으로 활용 가능

# ---------------------------
# Train / Validate
# ---------------------------
def train(train_loader, model, criterion, optimizer, device,
          base_size=352, multiscale_scales=(0.75, 1.0, 1.25), size_divisor=32,
          deep_supervision_weights=None,apply_sigmoid=True):
    model.train()
    train_losses = AverageMeter()

    for (inp, tgt, _) in train_loader:
        inp = inp.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)

        ms_size = pick_multiscale_size(base_size, multiscale_scales, size_divisor)
        inp, tgt = multiscale_resize_batch(inp, tgt, ms_size)

        model_out = model(inp)

        # ✅ multi-output이면 모든 output의 loss를 계산해 sum
        loss, _, _ = compute_deep_supervision_loss(
            model_out, tgt, criterion,
            weights=deep_supervision_weights,
            apply_sigmoid=apply_sigmoid,
            upsample_to_target=True
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        train_losses.update(loss.detach().cpu().item(), inp.shape[0])

    return float(np.round(train_losses.avg, 6))

@torch.no_grad()
def validate(loader, model, criterion, device, model_path=None, return_image_paths=False,
             deep_supervision_weights=None,apply_sigmoid=True):
    """
    ✅ MACRO-AVERAGE VALIDATION
    - Computes metrics per-image, then averages
    - Handles empty GT properly
    - Compatible with test code evaluation
    - ✅ multi-output이면 loss는 전부 합산(훈련과 동일)
      metrics는 '첫 번째 output(메인)' 기준으로 계산
    """
    if model_path:
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    precisions, recalls, f1s, ious, dices, pas = [], [], [], [], [], []
    all_losses = []
    image_paths = []

    for (inp, tgt, paths) in loader:
        inp = inp.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)

        model_out = model(inp)

        # ✅ loss는 deep supervision sum
        loss, _, outs = compute_deep_supervision_loss(
            model_out, tgt, criterion,
            weights=deep_supervision_weights,
            apply_sigmoid=apply_sigmoid,
            upsample_to_target=True
        )
        all_losses.append(loss.detach().cpu().item())

        # ✅ metrics는 메인 output(첫 번째) 기준
        main_out = outs[0]
        if tuple(main_out.shape[-2:]) != tuple(tgt.shape[-2:]):
            main_out = F.interpolate(main_out, size=tgt.shape[-2:], mode='bilinear', align_corners=False)
        main_prob = torch.sigmoid(main_out)

        B = inp.shape[0]
        for b in range(B):
            out_np = (main_prob[b, 0] > 0.5).cpu().numpy().astype(np.uint8)
            tgt_np = (tgt[b, 0] > 0.5).cpu().numpy().astype(np.uint8)

            p, r, f1, iou, dice, pa = compute_single_metrics_macro(out_np, tgt_np)

            precisions.append(p)
            recalls.append(r)
            f1s.append(f1)
            ious.append(iou)
            dices.append(dice)
            pas.append(pa)

            if return_image_paths:
                if isinstance(paths, (list, tuple)):
                    image_paths.append(paths[b])
                else:
                    image_paths.append(paths)

    metrics = {
        'loss': float(np.mean(all_losses)) if all_losses else float('nan'),
        'precision': float(np.mean(precisions)) if precisions else float('nan'),
        'recall': float(np.mean(recalls)) if recalls else float('nan'),
        'f1': float(np.mean(f1s)) if f1s else float('nan'),
        'iou': float(np.mean(ious)) if ious else float('nan'),
        'dice': float(np.mean(dices)) if dices else float('nan'),
        'pa': float(np.mean(pas)) if pas else float('nan'),
    }

    if return_image_paths:
        return metrics, image_paths
    return metrics

