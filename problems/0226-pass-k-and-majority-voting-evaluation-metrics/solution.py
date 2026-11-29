import torch
from collections import Counter

def pass_at_1(responses_correct: torch.Tensor) -> float:
    """
    Compute pass@1 using PyTorch.
    
    Args:
        responses_correct: Boolean tensor
        
    Returns:
        pass@1 score
    """
    pass_n = torch.sum(torch.where(responses_correct==True,torch.ones_like(responses_correct),torch.zeros_like(responses_correct)))
    return (pass_n/responses_correct.shape[0]).item()


def majority_voting(responses: list[str]) -> str:
    """
    Return most common response.
    """
    ans_cnt = {}
    for sample in responses:
        if ans_cnt.get(sample) is None:
            ans_cnt[sample] = 1
        else:
            ans_cnt[sample] += 1
    com_key, com_val = None, 0
    for key, val in ans_cnt.items():
        if val > com_val:
            com_key, com_val = key, val
    return com_key

def comb_num(n: int, m: int) -> int:
    """
        Calculate combinatorial number.
    """
    res = 1
    for factor in range(n-m+1,n+1):
        res *= factor
    for factor in range(1,m+1):
        res /= factor
    return res

def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Compute unbiased pass@k estimator.
    """
    return 1.0 - comb_num(n-c,k) / comb_num(n,k)