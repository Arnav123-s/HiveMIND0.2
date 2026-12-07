import numpy as np
import torch
from torch.nn import functional as F


def cosine(x, y, device):
    x = F.normalize(torch.as_tensor(x, dtype=torch.float32, device=device), dim=1)
    y = F.normalize(torch.as_tensor(y, dtype=torch.float32, device=device), dim=1)
    return (x @ y.T).cpu().numpy()


def evaluate(full, a, b, labels, retrieval, width, device):
    similarity = cosine(full, full, device)
    np.fill_diagonal(similarity, -np.inf)
    near = np.argsort(-similarity, axis=1, kind="stable")[:, :5]
    cat = labels[near]
    # plurality; tied labels break by closest neighbour among tied labels
    predicted = []
    for row in cat:
        counts = np.bincount(row, minlength=4)
        predicted.append(next(x for x in row if counts[x] == counts.max()))
    scores = cosine(a[retrieval], b[retrieval], device)
    retrieved = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    recall = (retrieved == np.arange(len(retrieval))[:, None]).any(1).mean()
    # Exact SVD for encoder widths; Gram eigenvalues for sparse bigram matrix.
    x = torch.as_tensor(full, dtype=torch.float64, device="cpu")
    if x.shape[1] <= x.shape[0]:
        sigma = torch.linalg.svdvals(x)
    else:
        sigma2 = torch.linalg.eigvalsh(x @ x.T).clamp_min(0)
        # Clip Gram roundoff below the floating-point eigenvalue tolerance.
        tol = torch.finfo(x.dtype).eps * max(x.shape) * sigma2.max()
        sigma = sigma2[sigma2 > tol].sqrt()
    if sigma.sum() > 0:
        p = sigma[sigma > 0] / sigma.sum()
        rank = float((-torch.sum(p * p.log())).exp()) / width
    else:
        rank = 0.0
    return {"category_purity_5nn": float(np.mean(np.array(predicted) == labels)),
            "retrieval_recall_at_5": float(recall), "normalized_effective_rank": rank,
            "eval_articles": len(labels), "retrieval_articles": len(retrieval),
            "picture_width": width}
