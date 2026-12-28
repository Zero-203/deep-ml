def combinary_num(total, select):
    res = 1
    for i in range(select):
        res *= (total - i)
    while select > 0:
        res /= select
        select -= 1
    return res


def pass_at_k(tries, correct, k):
    # tries: how many answers the model wrote
    # correct: how many of them are right
    # k: how many different answers you pick at random
    # return the chance at least one of your k is right
    if tries < correct or tries < k or tries < 0:
        raise ValueError("Invalid sample parameters")
    if tries - correct < k:
        return 1.0
    return 1.0 - combinary_num(tries - correct, k) / combinary_num(tries, k)
