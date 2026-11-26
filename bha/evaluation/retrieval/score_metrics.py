"""Top-k accuracy of a square score matrix (200-way for THINGS), raw or with CSLS re-scoring."""
import torch


def metrics(array, k):
    """Return Top-1/Top-5 (percent) in both directions; ``k`` is the CSLS neighbourhood (0 = raw)."""
    score = torch.as_tensor(array).float()
    count = score.shape[0]
    assert score.shape == (count, count) and torch.isfinite(score).all()
    if k:
        score = 2 * score - score.topk(k, dim=1).values.mean(1, keepdim=True) - score.topk(k, dim=0).values.mean(0, keepdim=True)
    target = torch.arange(count)[:, None]
    values = {}
    for direction, matrix in [('eeg_to_image', score), ('image_to_eeg', score.T)]:
        ranks = matrix.argsort(dim=1, descending=True)
        for top in (1, 5):
            values[f'{direction}_top{top}'] = 100 * int((ranks[:, :top] == target).any(1).sum()) / count
    return values
