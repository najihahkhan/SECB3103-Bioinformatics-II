from datetime import date
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from requests.exceptions import RequestException

DATA_DIR = Path(__file__).resolve().parent / "data"
STRING_BASE_URL = "https://string-db.org/api/json"
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"

SEED_PROTEIN = "CASP3"
HUMAN_TAXON_ID = 9606
MAX_HUMAN_LENGTH = 1000
MIN_SPECIES_COUNT = 3
TARGET_PARTNER_COUNT = 20

# 8 species specified in Task 1
SPECIES_MAP: Dict[str, int] = {
    "human": 9606,
    "mouse": 10090,
    "rat": 10116,
    "bovine": 9913,
    "chicken": 9031,
    "african_clawed_frog": 8355,
    "zebrafish": 7955,
    "fruit_fly": 7227,
}


def ensure_data_dir(data_dir: Path = DATA_DIR) -> Path:
    """Create the local data directory if it does not exist."""
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def _request_with_retry(
    url: str,
    params: dict,
    retries: int = 3,
    timeout: int = 25,
) -> Optional[requests.Response]:
    """Send a GET request with retries on transient errors or timeouts."""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 400:
                return resp
            resp.raise_for_status()
            return resp
        except RequestException as exc:
            if attempt == retries:
                print(f"  [Warning] Request failed after {retries} attempts: {exc}")
                return None
            time.sleep(1.5 * attempt)
    return None


def retrieve_ppi_string(
    seed_protein: str = SEED_PROTEIN,
    species: int = HUMAN_TAXON_ID,
    required_score: int = 700,
    limit: int = 200,
) -> pd.DataFrame:
    """
    Task 1.1: Return human interaction partners of seed_protein in STRING
    with combined score >= 0.7 (required_score=700), highest score first.
    """
    params = {
        "identifiers": seed_protein,
        "species": species,
        "required_score": required_score,
        "limit": limit,
        "caller_identity": "SECB3103_CASP3_App",
    }
    resp = _request_with_retry(f"{STRING_BASE_URL}/interaction_partners", params=params)
    time.sleep(1.0)
    if resp is None or resp.status_code != 200:
        return pd.DataFrame()

    rows = resp.json()
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Keep only rows meeting the 0.7 score cut-off and preserve STRING order for ties
    df = df[df["score"] >= (required_score / 1000.0)].copy()
    df = df.sort_values(by="score", ascending=False, kind="mergesort").reset_index(drop=True)
    return df


def _parse_fasta_sequence(fasta_text: str) -> str:
    """Extract raw amino acid sequence without header or whitespace."""
    lines = [line.strip() for line in fasta_text.splitlines() if line.strip() and not line.startswith(">")]
    return "".join(lines)


def fetch_reviewed_uniprot_fasta(gene_symbol: str, taxon_id: int) -> Optional[str]:
    """Fetch one reviewed UniProt FASTA sequence matching exact gene name and taxon ID."""
    query = f"(gene_exact:{gene_symbol}) AND (taxonomy_id:{taxon_id}) AND (reviewed:true)"
    resp = _request_with_retry(
        UNIPROT_SEARCH_URL,
        params={"query": query, "format": "fasta", "size": 1},
    )
    if resp is not None and resp.status_code == 400:
        fallback_query = f"(gene:{gene_symbol}) AND (taxonomy_id:{taxon_id}) AND (reviewed:true)"
        resp = _request_with_retry(
            UNIPROT_SEARCH_URL,
            params={"query": fallback_query, "format": "fasta", "size": 1},
        )

    if resp is None or resp.status_code != 200:
        return None

    text = resp.text.strip()
    return text if text.startswith(">") else None


def fetch_protein_family(gene_symbol: str, species_map: Dict[str, int] = SPECIES_MAP) -> Dict[str, str]:
    """Retrieve reviewed UniProt FASTA sequences for a gene across the 8 species."""
    family: Dict[str, str] = {}
    for sp_name, tax_id in species_map.items():
        fasta = fetch_reviewed_uniprot_fasta(gene_symbol, tax_id)
        if fasta:
            family[sp_name] = fasta
        time.sleep(0.25)
    return family


def _qualifies_protein(family: Dict[str, str], max_human_len: int = MAX_HUMAN_LENGTH) -> bool:
    """Check >= 3 species with reviewed sequence and human sequence length <= 1,000 residues."""
    if len(family) < MIN_SPECIES_COUNT:
        return False
    human_fasta = family.get("human")
    if not human_fasta:
        return False
    human_seq = _parse_fasta_sequence(human_fasta)
    return 0 < len(human_seq) <= max_human_len


def select_21_proteins_and_families(
    seed_protein: str = SEED_PROTEIN,
    partners_df: Optional[pd.DataFrame] = None,
    species_map: Dict[str, int] = SPECIES_MAP,
) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
    """
    Task 1.2 & 1.3: Keep the first 20 valid partners + seed (21 proteins total)
    and return (protein_list, families_dict).
    """
    if partners_df is None or partners_df.empty:
        partners_df = retrieve_ppi_string(seed_protein=seed_protein)

    families: Dict[str, Dict[str, str]] = {}
    seed_family = fetch_protein_family(seed_protein, species_map)
    if not _qualifies_protein(seed_family):
        raise ValueError(f"Seed protein {seed_protein} did not meet species/length criteria.")
    families[seed_protein] = seed_family

    selected_partners: List[str] = []
    seen = {seed_protein.upper()}

    for _, row in partners_df.iterrows():
        if len(selected_partners) >= TARGET_PARTNER_COUNT:
            break
        name_a = str(row.get("preferredName_A", "")).strip()
        name_b = str(row.get("preferredName_B", "")).strip()
        partner = name_b if name_a.upper() == seed_protein.upper() else name_a
        if not partner or partner.upper() in seen:
            continue

        partner_family = fetch_protein_family(partner, species_map)
        if _qualifies_protein(partner_family):
            selected_partners.append(partner)
            seen.add(partner.upper())
            families[partner] = partner_family
            print(f"  Selected ({len(selected_partners)}/{TARGET_PARTNER_COUNT}): {partner} ({len(partner_family)} species)")
        else:
            print(f"  Skipped {partner} (did not meet >=3 reviewed species and human len <= {MAX_HUMAN_LENGTH})")

    proteins = [seed_protein] + selected_partners
    return proteins, families


def retrieve_network_among_proteins(
    proteins: List[str],
    species: int = HUMAN_TAXON_ID,
    required_score: int = 700,
) -> pd.DataFrame:
    """Task 1.4: Retrieve all interactions among the 21 proteins at score >= 0.7."""
    identifiers = "%0d".join(proteins)
    params = {
        "identifiers": identifiers,
        "species": species,
        "required_score": required_score,
        "caller_identity": "SECB3103_CASP3_App",
    }
    resp = _request_with_retry(f"{STRING_BASE_URL}/network", params=params)
    time.sleep(1.0)
    if resp is None or resp.status_code != 200:
        return pd.DataFrame()

    df = pd.DataFrame(resp.json())
    if not df.empty:
        df = df[df["score"] >= (required_score / 1000.0)].copy()
        df = df.sort_values(by="score", ascending=False, kind="mergesort").reset_index(drop=True)
    return df


def run_and_save_task1(
    seed_protein: str = SEED_PROTEIN,
    force_refresh: bool = False,
    data_dir: Path = DATA_DIR,
) -> dict:
    """Task 1.5: Fetch and save all responses with retrieval date for offline app use."""
    ensure_data_dir(data_dir)
    bundle_path = data_dir / f"task1_{seed_protein}_dataset.json"

    if bundle_path.exists() and not force_refresh:
        with bundle_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    retrieval_date = date.today().isoformat()
    partners_df = retrieve_ppi_string(seed_protein=seed_protein, species=HUMAN_TAXON_ID, required_score=700)
    proteins, families = select_21_proteins_and_families(seed_protein=seed_protein, partners_df=partners_df)
    network_df = retrieve_network_among_proteins(proteins=proteins, species=HUMAN_TAXON_ID, required_score=700)

    partners_csv = data_dir / f"string_partners_{seed_protein}_{retrieval_date}.csv"
    network_csv = data_dir / f"string_network_21_{seed_protein}_{retrieval_date}.csv"
    partners_df.to_csv(partners_csv, index=False)
    network_df.to_csv(network_csv, index=False)

    bundle = {
        "seed_protein": seed_protein,
        "retrieval_date": retrieval_date,
        "required_score": 0.7,
        "species_map": SPECIES_MAP,
        "proteins": proteins,
        "partners_records": partners_df.to_dict(orient="records"),
        "network_records": network_df.to_dict(orient="records"),
        "families": families,
    }
    with bundle_path.open("w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    return bundle


if __name__ == "__main__":
    print(f"Running Task 1 for seed protein: {SEED_PROTEIN} (cutoff >= 0.7)...")
    data = run_and_save_task1(seed_protein=SEED_PROTEIN)
    print(f"Retrieval date: {data['retrieval_date']}")
    print(f"Total proteins: {len(data['proteins'])} -> {data['proteins']}")
    print(f"Network interactions among 21 proteins: {len(data['network_records'])}")