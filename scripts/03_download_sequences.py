"""Retrieve and audit human influenza A(H3N2) HA1 protein records from NCBI.

Collection date is taken from the GenBank source qualifier. Location is read from
geo_loc_name (the current GenBank qualifier) with legacy country as fallback.
Only records annotated as Homo sapiens and serotype H3N2 are retained.
"""
from __future__ import annotations
import sys, os, time, io, hashlib, argparse, re
from pathlib import Path
import pandas as pd
from Bio import Entrez, SeqIO
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0,str(CODE_ROOT/"src"))
from h3n2_rsv.config import load_config
from h3n2_rsv.utils import ensure_dirs, write_json


def source_qualifier(record, key, default=""):
    for feature in record.features:
        if feature.type == "source":
            values=feature.qualifiers.get(key, [])
            if values: return str(values[0]).strip()
    return default


def country_from_geo(geo: str) -> str:
    """Extract a valid country token from GenBank geo_loc_name (country: region).

    INSDC/GenBank permit explicit null terms. These must not become artificial
    countries such as "missing" or "not provided" in geographic summaries.
    """
    value = (geo or "").strip()
    if not value:
        return ""
    country = value.split(":", 1)[0].strip()
    null_terms = {"missing", "not applicable", "not collected", "not provided",
                  "restricted access", "missing: control sample", "missing: sample group",
                  "missing: synthetic construct", "missing: lab stock",
                  "missing: third party data", "missing: data agreement established pre-2023",
                  "missing: endangered species", "missing: human-identifiable"}
    if country.casefold() in null_terms or country.casefold().startswith("missing"):
        return ""
    return country


def full_day_date(value: str):
    value=(value or "").strip()
    if not (re.fullmatch(r"\d{4}-\d{2}-\d{2}",value) or re.fullmatch(r"\d{1,2}-[A-Za-z]{3}-\d{4}",value)):
        return None
    parsed=pd.to_datetime(value,format="mixed",errors="coerce")
    return None if pd.isna(parsed) else parsed


def extract_ha1(record, min_len, max_len):
    for feature in record.features:
        if feature.type=="mat_peptide":
            product=" ".join(feature.qualifiers.get("product",[])).casefold()
            if product in {"ha1","hemagglutinin 1"} or "ha1" in product:
                seq=str(record.seq[int(feature.location.start):int(feature.location.end)]).upper()
                if min_len<=len(seq)<=max_len: return seq,"annotated_mat_peptide_HA1"
    full=str(record.seq).upper()
    if min_len<=len(full)<=max_len: return full,"record_sequence_length_matches_HA1_range"
    return None,"HA1_feature_not_found_or_length_out_of_range"


def main():
    cfg=load_config(); ensure_dirs(ROOT); dcfg=cfg["data_sources"]
    parser=argparse.ArgumentParser(description="Build a strictly annotated human H3N2 HA1 sequence dataset.")
    parser.add_argument("--refresh",action="store_true",help="Refresh the GenBank snapshot from NCBI; requires NCBI_EMAIL.")
    parser.add_argument("--offline",action="store_true",help="Never access NCBI; require a non-empty local GenBank snapshot.")
    args=parser.parse_args()
    raw_path=ROOT/"data/raw/ncbi_h3n2_ha_records.gb"
    query=dcfg["ncbi_query"]
    reused=raw_path.exists() and raw_path.stat().st_size>0 and not args.refresh
    api_key=""
    if reused:
        print(f"Using saved GenBank snapshot: {raw_path.relative_to(ROOT)}",flush=True)
        raw_text=raw_path.read_text(encoding="utf-8")
        records=list(SeqIO.parse(io.StringIO(raw_text),"genbank"))
        reported_count=None
    else:
        if args.offline:
            raise FileNotFoundError(f"Offline mode requires a non-empty NCBI GenBank snapshot at {raw_path}")
        email=os.getenv(dcfg["ncbi_email_env"],"").strip()
        if not email: raise SystemExit(f"Set {dcfg['ncbi_email_env']} before refreshing NCBI records.")
        Entrez.email=email; api_key=os.getenv(dcfg["ncbi_api_key_env"],"").strip()
        if api_key: Entrez.api_key=api_key
        with Entrez.esearch(db=dcfg["ncbi_database"],term=query,usehistory="y",retmax=0) as handle:
            result=Entrez.read(handle)
        reported_count=int(result["Count"]); cap=int(dcfg["max_sequence_records"]); count=min(reported_count,cap)
        if cap <= 0:
            raise ValueError("data_sources.max_sequence_records must be positive")
        records=[]; chunks=[]; batch_size=100
        print(f"NCBI records matching search: {reported_count}; fetching {count} (configured cap={cap})",flush=True)
        for start in range(0,count,batch_size):
            for attempt in range(4):
                try:
                    with Entrez.efetch(db=dcfg["ncbi_database"],rettype="gb",retmode="text",retstart=start,
                                       retmax=batch_size,webenv=result["WebEnv"],query_key=result["QueryKey"]) as h:
                        text=h.read()
                    chunk=list(SeqIO.parse(io.StringIO(text),"genbank"))
                    if not chunk: raise RuntimeError("NCBI returned an empty GenBank batch.")
                    chunks.append(text); records.extend(chunk); break
                except Exception:
                    if attempt==3: raise
                    time.sleep(2**attempt)
            print(f"Fetched {min(start+batch_size,count)}/{count}",flush=True)
            time.sleep(0.11 if api_key else 0.36)
        # Parse the assembled download once more before atomically replacing the cache.
        assembled = "\n".join(chunks)+"\n"
        validated_records = list(SeqIO.parse(io.StringIO(assembled), "genbank"))
        if len(validated_records) != len(records) or not validated_records:
            raise RuntimeError("Assembled NCBI download failed record-count validation; previous cache preserved.")
        tmp=raw_path.with_name(raw_path.name+".part")
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(assembled)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(raw_path)
        records = validated_records

    start=pd.Timestamp(dcfg["sequence_start_date"]); end=pd.Timestamp(dcfg["sequence_end_date"]) if dcfg.get("sequence_end_date") else None
    rows=[]; skipped={}; coarse_date_records=0; records_with_geo=0
    for rec in records:
        host=source_qualifier(rec,"host")
        if not ("homo sapiens" in host.casefold() or "human" in host.casefold()):
            skipped["nonhuman_or_missing_host"]=skipped.get("nonhuman_or_missing_host",0)+1; continue
        serotype=source_qualifier(rec,"serotype")
        if "h3n2" not in serotype.casefold():
            skipped["not_explicitly_serotyped_h3n2"]=skipped.get("not_explicitly_serotyped_h3n2",0)+1; continue
        raw_date=source_qualifier(rec,"collection_date")
        date=full_day_date(raw_date)
        if date is None:
            coarse_date_records+=1
            skipped["collection_date_missing_or_not_full_day"]=skipped.get("collection_date_missing_or_not_full_day",0)+1; continue
        if date<start or (end is not None and date>end):
            skipped["outside_collection_date_window"]=skipped.get("outside_collection_date_window",0)+1; continue
        geo=source_qualifier(rec,"geo_loc_name")
        if not geo: geo=source_qualifier(rec,"country")  # legacy qualifier fallback
        country=country_from_geo(geo)
        if country: records_with_geo+=1
        ha1,method=extract_ha1(rec,int(dcfg["min_ha1_length"]),int(dcfg["max_ha1_length"]))
        if ha1 is None:
            skipped[method]=skipped.get(method,0)+1; continue
        rows.append({"accession":rec.id,"strain":source_qualifier(rec,"strain"),
                     "collection_date":date.strftime("%Y-%m-%d"),"raw_collection_date":raw_date,
                     "geo_loc_name":geo,"country":country,"serotype":serotype,"host":host,
                     "ha1_sequence":ha1,"ha1_extraction_method":method})
    df=pd.DataFrame(rows).drop_duplicates("accession")
    if df.empty: raise RuntimeError("No human H3N2 HA1 records passed filters; inspect NCBI annotations/query.")
    df=df.sort_values(["collection_date","accession"]).reset_index(drop=True)
    out=ROOT/"data/processed/h3n2_ha1_sequences.csv"; tmp=out.with_suffix(".csv.tmp")
    df.to_csv(tmp,index=False); tmp.replace(out)
    fasta=ROOT/"data/processed/h3n2_ha1_sequences.fasta"; tmpf=fasta.with_suffix(".fasta.tmp")
    with tmpf.open("w",encoding="utf-8") as h:
        for r in df.itertuples():
            h.write(f">{r.accession}|{r.strain}|{r.collection_date}|{r.country}\n")
            h.write("\n".join(r.ha1_sequence[i:i+70] for i in range(0,len(r.ha1_sequence),70))+"\n")
    tmpf.replace(fasta)
    raw_sha=hashlib.sha256(raw_path.read_bytes()).hexdigest()
    cap=int(dcfg["max_sequence_records"])
    audit={"query":query,"database":dcfg["ncbi_database"],"cached_snapshot_reused":bool(reused),
        "reported_search_count":reported_count,"raw_snapshot_record_count":len(records),"configured_fetch_cap":cap,
        "reported_count_exceeds_fetch_cap":bool(reported_count is not None and reported_count>cap),
        "retrieval_completeness":("capped" if reported_count is not None and reported_count>cap else "count_not_reported_for_cached_snapshot" if reported_count is None else "all_reported_search_results_fetched"),
        "historical_cached_snapshot_cap":10000,
        "raw_snapshot_is_at_historical_cap":bool(reused and len(records)>=10000),
        "snapshot_may_be_truncated":bool((reported_count is not None and reported_count>cap) or (reused and len(records)>=10000)),
        "snapshot_truncation_reason":("NCBI reported more matching records than the configured fetch cap; additional records were not fetched." if reported_count is not None and reported_count>cap else "The bundled cached snapshot contains exactly 10,000 GenBank records, matching the historical retrieval cap; it may omit additional matching records." if reused and len(records)>=10000 else "No cap-based truncation detected from the available search count."),
        "refresh_required_for_completeness":True,
        "raw_genbank_snapshot":str(raw_path.relative_to(ROOT)),"raw_genbank_sha256":raw_sha,
        "filter_definition":"host contains Homo sapiens/human AND source serotype explicitly contains H3N2 AND full-day collection_date in configured interval AND annotated HA1 extracted",
        "records_passing_filters":int(len(df)),"unique_accessions":int(df.accession.nunique()),
        "collection_date_min":df.collection_date.min(),"collection_date_max":df.collection_date.max(),
        "sequence_counts_by_quarter":{str(k):int(v) for k,v in pd.to_datetime(df.collection_date).dt.to_period("Q").value_counts().sort_index().items()},
        "sequence_counts_by_country":{str(k):int(v) for k,v in df.country.replace("",pd.NA).fillna("missing_or_unknown").value_counts().items()},
        "missing_country_records":int(df.country.fillna("").str.strip().eq("").sum()),
        "records_with_geo_location":int(records_with_geo),"coarse_or_missing_collection_dates_in_filtered_host_serotype":int(coarse_date_records),
        "skipped_reasons":skipped,
        "limitations":["GenBank submissions are convenience samples, not a population-representative sample.",
            "Completeness is assessed against the NCBI result count and configured fetch cap on refresh; cached snapshots do not carry a current NCBI search count.",
            "Country-level weighting/sampling is applied at the antigenic-feature stage; sequence counts remain highly imbalanced."]}
    write_json(audit,ROOT/"data/processed/sequence_retrieval_audit.json")
    print(f"Saved {len(df)} human H3N2 HA1 records; missing country={audit['missing_country_records']}; snapshot_truncated={audit['snapshot_may_be_truncated']}",flush=True)

if __name__=="__main__": main()
