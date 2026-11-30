"""What the decoders of weak signals share (`sequential`, `osd`, `rs_soft`): how much a word explains of what came in

A list or sequential decoder always has *some* word to give. Whether to believe it is the information density of that word
c against the received y,

    i(c; y) = sum over the sent symbols of log2( P(c_j | y_j) / P(c_j) )

which a word chosen without regard to y exceeds T with probability at most 2^-T. So among the 2^K words of a code, the
chance that any wrong one gets past K + margin is about 2^-margin at most (a union bound, exact on average over codes;
G. D. Forney, "Exponential error bounds for erasure, list, and decision feedback schemes", 1968). It needs LLRs that are
what they say (natural log of the probability ratio): over-confident ones reject good words, under-confident ones do
too. A decoder's "margin" is that margin in bits; None accepts every word.
"""
import numpy as np

HARD_LLR = float(np.log(19.0)) # What a hard decision is worth: a channel with 1 bit in 20 wrong

def information(llr, words):
    """i(c; y) in bits of each word (W, n) of 0/1 against LLRs (W, n) (positive means 0). A position with LLR 0 (not
    sent) adds nothing"""
    llr = np.asarray(llr, dtype=np.float64)
    signed = np.where(np.asarray(words).astype(bool), -llr, llr)
    return (1.0 - np.logaddexp(0.0, -signed)/np.log(2.0)).sum(axis=-1)

def accepted(llr, words, k, margin):
    """Which words (W,) pass i(c; y) > k + margin (all of them with margin None)"""
    if margin is None:
        return np.ones(len(words), dtype=bool)
    return information(llr, words) > k + margin
