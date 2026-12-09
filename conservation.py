import math


def needleman_wunsch(seq1: str, seq2: str, match: int = 2, mismatch: int = -1, gap: int = -2):
    """Global pairwise aligner using dynamic programming."""
    n, m = len(seq1), len(seq2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i * gap
    for j in range(1, m + 1):
        dp[0][j] = j * gap

    for i in range(1, n + 1):
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            c2 = seq2[j - 1]
            diag = dp[i - 1][j - 1] + (match if c1 == c2 else mismatch)
            up = dp[i - 1][j] + gap
            left = dp[i][j - 1] + gap
            dp[i][j] = max(diag, up, left)

    aln1, aln2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            c1, c2 = seq1[i - 1], seq2[j - 1]
            diag_score = dp[i - 1][j - 1] + (match if c1 == c2 else mismatch)
            if dp[i][j] == diag_score:
                aln1.append(c1)
                aln2.append(c2)
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + gap:
            aln1.append(seq1[i - 1])
            aln2.append("-")
            i -= 1
        else:
            aln1.append("-")
            aln2.append(seq2[j - 1])
            j -= 1

    return "".join(reversed(aln1)), "".join(reversed(aln2)), dp[n][m]


def _merge_with_center(msa_seqs: list[str], center_aligned: str, new_seq_aligned: str) -> list[str]:
    """Propagates new gaps across existing MSA rows when merging a new pairwise alignment."""
    updated = [[] for _ in range(len(msa_seqs) + 1)]
    msa_idx = 0
    pair_idx = 0
    existing_center = msa_seqs[0]

    while msa_idx < len(existing_center) or pair_idx < len(center_aligned):
        if (
            msa_idx < len(existing_center)
            and pair_idx < len(center_aligned)
            and existing_center[msa_idx] == center_aligned[pair_idx]
        ):
            for k in range(len(msa_seqs)):
                updated[k].append(msa_seqs[k][msa_idx])
            updated[-1].append(new_seq_aligned[pair_idx])
            msa_idx += 1
            pair_idx += 1
        elif pair_idx < len(center_aligned) and center_aligned[pair_idx] == "-":
            for k in range(len(msa_seqs)):
                updated[k].append("-")
            updated[-1].append(new_seq_aligned[pair_idx])
            pair_idx += 1
        elif msa_idx < len(existing_center) and existing_center[msa_idx] == "-":
            for k in range(len(msa_seqs)):
                updated[k].append(msa_seqs[k][msa_idx])
            updated[-1].append("-")
            msa_idx += 1

    return ["".join(row) for row in updated]


def build_msa(sequences: list[str]) -> list[str]:
    """Task 2.1: Centre-Star Multiple Sequence Alignment using custom pairwise alignment."""
    n = len(sequences)
    if n == 0:
        return []
    if n == 1:
        return [sequences[0]]

    pairwise_cache = {}
    total_scores = [0] * n

    for i in range(n):
        for j in range(i + 1, n):
            aln_i, aln_j, sc = needleman_wunsch(sequences[i], sequences[j])
            pairwise_cache[(i, j)] = (aln_i, aln_j)
            pairwise_cache[(j, i)] = (aln_j, aln_i)
            total_scores[i] += sc
            total_scores[j] += sc

    center_idx = max(range(n), key=lambda idx: total_scores[idx])
    other_indices = [i for i in range(n) if i != center_idx]

    msa = [sequences[center_idx]]
    for idx in other_indices:
        c_aln, other_aln = pairwise_cache[(center_idx, idx)]
        msa = _merge_with_center(msa, c_aln, other_aln)

    ordered = [""] * n
    ordered[center_idx] = msa[0]
    for pos, orig_idx in enumerate(other_indices):
        ordered[orig_idx] = msa[pos + 1]

    return ordered


def sp_score(alignment: list[str], match: int = 2, mismatch: int = -1, gap: int = -2) -> int:
    """Task 2.2: Sum-of-pairs score of an alignment."""
    if not alignment:
        return 0
    num_seqs = len(alignment)
    aln_len = len(alignment[0])
    total = 0

    for col in range(aln_len):
        for i in range(num_seqs):
            for j in range(i + 1, num_seqs):
                c1, c2 = alignment[i][col], alignment[j][col]
                if c1 == "-" and c2 == "-":
                    continue
                elif c1 == "-" or c2 == "-":
                    total += gap
                elif c1 == c2:
                    total += match
                else:
                    total += mismatch
    return total


def column_entropy(column: list[str] | str) -> float:
    """Task 2.3: Shannon entropy of a column in bits, ignoring gaps."""
    residues = [c for c in column if c != "-"]
    total = len(residues)
    if total <= 1:
        return 0.0

    counts = {}
    for r in residues:
        counts[r] = counts.get(r, 0) + 1

    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def per_column_conservation(alignment: list[str]) -> list[float | None]:
    """Conservation (log2(20) - entropy) for columns with <= 50% gaps, else None."""
    if not alignment:
        return []
    num_seqs = len(alignment)
    aln_len = len(alignment[0])
    max_ent = math.log2(20)
    scores = []

    for col_idx in range(aln_len):
        col = [row[col_idx] for row in alignment]
        if col.count("-") / num_seqs <= 0.50:
            scores.append(max_ent - column_entropy(col))
        else:
            scores.append(None)
    return scores


def conservation_score(alignment: list[str]) -> float:
    """Task 2.4: Mean conservation over columns with at most 50% gaps."""
    valid = [s for s in per_column_conservation(alignment) if s is not None]
    if not valid:
        return 0.0
    return sum(valid) / len(valid)