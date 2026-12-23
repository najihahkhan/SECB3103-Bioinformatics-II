import time
import urllib.request


def fetch_genome(accession: str, email: str = "najihah.ak@graduate.utm.my"):
    """Fetch a nucleotide genome in FASTA format from NCBI nuccore."""
    acc = accession.strip()
    if not acc:
        raise ValueError("Please enter a valid NCBI accession.")

    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=nuccore&id={acc}&rettype=fasta&retmode=text&email={email}"
    )
    with urllib.request.urlopen(url, timeout=20) as resp:
        fasta_text = resp.read().decode("utf-8").strip()

    if not fasta_text or not fasta_text.startswith(">"):
        raise ValueError(f"Accession '{acc}' was not found on NCBI.")

    lines = [line.strip() for line in fasta_text.splitlines() if line.strip()]
    description = lines[0][1:].strip()
    sequence = "".join(lines[1:]).upper()

    if not sequence:
        raise ValueError(f"No sequence data returned for accession '{acc}'.")

    return description, sequence


def gc_content(seq: str) -> float:
    """Return GC content as a percentage."""
    if not seq:
        return 0.0
    seq_u = seq.upper()
    return ((seq_u.count("G") + seq_u.count("C")) / len(seq_u)) * 100.0


def revcomp(seq: str) -> str:
    """Return the reverse complement of a DNA sequence."""
    comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(comp)[::-1]


def naive(p: str, t: str) -> list:
    """Naive exact pattern matching; returns list of 0-based start offsets."""
    offsets = []
    n, m = len(t), len(p)
    if m == 0 or m > n:
        return offsets
    for i in range(n - m + 1):
        if t[i : i + m] == p:
            offsets.append(i)
    return offsets


def boyer_moore(p: str, t: str) -> list:
    """Boyer-Moore exact pattern matching using the bad character rule."""
    offsets = []
    n, m = len(t), len(p)
    if m == 0 or m > n:
        return offsets

    bad_char = {ch: idx for idx, ch in enumerate(p)}

    s = 0
    while s <= n - m:
        j = m - 1
        while j >= 0 and p[j] == t[s + j]:
            j -= 1
        if j < 0:
            offsets.append(s)
            if s + m < n:
                s += m - bad_char.get(t[s + m], -1)
            else:
                s += 1
        else:
            s += max(1, j - bad_char.get(t[s + j], -1))
    return offsets


def parse_fastq(content: str, max_reads: int):
    """Parse 4-line FASTQ records into a list of (read_name, sequence)."""
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    reads = []
    for i in range(0, len(lines), 4):
        if i + 3 >= len(lines):
            break
        header = lines[i]
        name = (
            header[1:].split()[0]
            if header.startswith("@")
            else header.split()[0]
        )
        seq = lines[i + 1].upper()
        reads.append((name, seq))
        if max_reads and len(reads) >= max_reads:
            break
    return reads


def run_matching_for_reads(reads, genome_seq: str, algo_name: str):
    """Match every read on forward and reverse-complement strands."""
    match_fn = naive if algo_name == "Naive" else boyer_moore
    results = []
    start = time.perf_counter()

    for name, seq in reads:
        fwd_offsets = match_fn(seq, genome_seq)
        rc_seq = revcomp(seq)
        rev_offsets = match_fn(rc_seq, genome_seq)

        if fwd_offsets and not rev_offsets:
            strand = "forward"
            offsets = fwd_offsets
            matched_seq = seq
        elif rev_offsets and not fwd_offsets:
            strand = "reverse"
            offsets = rev_offsets
            matched_seq = rc_seq
        elif fwd_offsets and rev_offsets:
            strand = "both"
            offsets = fwd_offsets
            matched_seq = seq
        else:
            strand = "none"
            offsets = []
            matched_seq = seq

        results.append(
            {
                "name": name,
                "matched": bool(offsets),
                "count": len(offsets),
                "strand": strand,
                "offsets": offsets,
                "fwd_offsets": fwd_offsets,
                "rev_offsets": rev_offsets,
                "read_seq": seq,
                "matched_seq": matched_seq,
            }
        )

    elapsed = time.perf_counter() - start
    return results, elapsed