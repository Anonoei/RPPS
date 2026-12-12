"""DECT scrambling as the standard words it (EN 300 175-3 6.2.4), stepped bit by bit"""

def literal(frame, n):
    """EN 300 175-3 6.2.4 stepped as written: Q0 takes Q1 xor Q4, Q3 and Q4 start at 1, f = Q2*4 + Q1*2 + Q0, the output Q4 inverted
    from the first output and toggled when the register leaves the all-ones state"""
    q = [frame & 1, (frame >> 1) & 1, (frame >> 2) & 1, 1, 1]
    out, inv = [], 1
    for _ in range(n):
        out.append(q[4] ^ inv)
        was = q == [1]*5
        q = [q[1] ^ q[4]] + q[:4]
        inv ^= was
    return out
