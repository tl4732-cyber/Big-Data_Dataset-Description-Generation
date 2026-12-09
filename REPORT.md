# Filling In Missing Data: Using AutoDDG to Write Better Descriptions for Open Data

Michael Batavia, Lucy Lu, Ethan Nie

Code: https://github.com/tl4732-cyber/Big-Data_Dataset-Description-Generation

## Abstract

Many open datasets have no description, or only a one-line blurb. People can't tell what is inside, and search engines can't rank them well. We used AutoDDG to write two kinds of descriptions for NYC 311 service requests and a CDC health table: one for people to read, and one for search engines. We fed AutoDDG a Spark summary of each table, so every claim came from the data. An LLM judge scored our descriptions higher than the portal text on completeness (5/5 vs. 2/5 and 3/5). In a small search test, the correct 311 dataset moved up in the ranking, and MRR rose from 0.74 to 0.83.

## 1. Introduction

There are tens of millions of datasets online, but only a small share have a description good enough to be found and understood. In the Auctus search index, 3,121 of 23,520 datasets (13.2%) have no description at all. Another 2,346 (about 10%) have 10 words or fewer.

This hurts in two ways. A person can't tell what a dataset contains. A search engine has little text to match a query against.

Our question: **if we give AutoDDG a Spark summary of a table, can it write a description that is more complete, still accurate, and easier to find than the short text on the NYC Open Data portal?**

## 2. Problem and Metrics

We write two descriptions for each dataset:

- **User-focused description (UFD).** Two short paragraphs for a human reader: size, time range, main columns, how tables were joined, and what the data is good for.
- **Search-focused description (SFD).** The UFD plus extra sections for search: themes, use cases, synonyms (for example, "ZCTA5" and "ZIP codes"), and keywords such as column names.

We measure them in two ways:

1. **LLM judge.** A Gemini model scores each text from 1 to 5 on *faithfulness* (no made-up claims), *completeness* (does it cover the schema, keys, ranges and coverage), and *searchability*. The judge sees the Spark summary as ground truth.
2. **BM25 retrieval.** BM25 is a standard keyword ranking method. We compute *MRR* (how high the first correct result appears; 1.0 is best) and *Recall@1* (how often the correct dataset is ranked first).

## 3. Method

**Data.** We used two days of NYC 311 requests (1–2 June 2025, capped at 20,000 rows) and the NYC ZIP Code Tabulation Area (ZCTA) table. We also used the CDC PLACES ZCTA health table from Auctus, as a second dataset with a harder schema. The 311 sample is small on purpose, so anyone can rerun it.

**Pipeline.**

1. Download the data with the Socrata API.
2. Clean it in Spark: keep the first five digits of each ZIP code and parse timestamps. We dropped 176 of 19,522 rows with bad ZIP codes.
3. Join each request to its ZCTA centroid with a broadcast join. The ZCTA table is tiny, so Spark copies it to every worker instead of shuffling the big table. The match rate was 99.94% (19,335 of 19,347 rows). The few misses are mostly ZIP codes that don't exist as ZCTAs. USPS ZIPs and Census ZCTAs are close but not identical.
4. Build a compact JSON summary of the table: row count, key columns, ranges, top values, and the join result.
5. Give only that summary (plus the column headers) to AutoDDG. No raw rows are sent. AutoDDG writes the UFD and then expands it into the SFD.
6. Score the results with the LLM judge and the BM25 test.

For the BM25 test we used a catalog of 6 datasets and 7 queries. We wrote the queries before generating any descriptions. The only change between the two runs is that the 311 portal blurb is swapped for our SFD.

## 4. Results

**The 311 sample.** Complaints came from Brooklyn (29.6%), Queens (26.6%), Manhattan (21.3%), the Bronx (18.6%) and Staten Island (3.9%). The NYPD handled 54.4% of them. Resolution times differed a lot by type. Typical noise and parking complaints closed in about an hour (median 0.5 to 1.2 hours). Heat and hot water took about 33 hours, and unsanitary conditions about 209 hours.

**What the descriptions look like.** The UFDs run about 170 words. They give the exact row count (19,347 for 311; 32,520 for PLACES), the time window, borough and agency shares, and the join method. The SFDs keep that text and add themes, use cases, synonyms and keywords. For example, the PLACES SFD links `BPHIGH` to "hypertension".

**LLM judge.**

| Dataset | Text | Faithfulness | Completeness | Searchability |
| --- | --- | --- | --- | --- |
| NYC 311 | Portal | 4 | 2 | 4 |
| NYC 311 | AutoDDG | 5 | 5 | 5 |
| CDC PLACES | Portal | 5 | 3 | 4 |
| CDC PLACES | AutoDDG | 5 | 5 | 5 |

The portal texts are short summaries. They don't list columns, keys, ranges or the join. The 311 portal text also describes the whole archive (2020 to now), while our table is two days, so it loses a point on faithfulness. Our description states the exact window.

**Search.**

| Index | MRR | Recall@1 |
| --- | --- | --- |
| Portal text | 0.743 | 0.571 |
| With 311 SFD | 0.833 | 0.714 |

That is +12.2% on MRR, and Recall@1 goes from 4 of 7 queries to 5 of 7 (+14.3%).

With the portal blurb, the 311 dataset ranked 5th for the query "illegal parking noise heat complaints by brooklyn zip code". With our SFD it ranked 1st. One query got worse: for "zip code tabulation area centroid latitude longitude", the ZIP code dataset dropped from 2nd to 3rd, because the richer 311 text now matches that query too and took the top spot. So the gain is real but not free.

## 5. Limits

- **Small test.** The search catalog has 6 datasets and 7 queries. A change of one rank moves the numbers a lot. Treat this as a pilot.
- **Small sample.** We used two days of data. The full archive needs partitioned Spark jobs and a profile that stays small enough for a prompt.
- **One judge.** Only Gemini scored the texts. A second model would reduce bias. LLM judges also tend to favor longer, more detailed text.
- **Not the hard case yet.** All our datasets already had some description. We did not test a dataset with an empty one, which is the main motivation.

## 6. Conclusion and Next Steps

Grounding AutoDDG in a Spark summary gave descriptions that were fuller than the portal text and still matched the data. In our small test they also made the 311 dataset easier to find. The next steps are to run on datasets with no description at all, add a second judge, scale to the full archive, and use paper abstracts and code comments to describe scientific datasets on sites like Zenodo.

## References

- AutoDDG: automatic dataset description generation (the SDK used in this project).
- Auctus dataset search engine.
- NYC Open Data: [311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/d/erm2-nwe9) and [ZIP Code Tabulation Areas](https://data.cityofnewyork.us/d/35j5-n34v).
- CDC PLACES: ZCTA Data (GIS Friendly Format), 2024 release.
- Robertson and Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. 2009.
- Radford et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP). 2021.
- Eggert et al. TabLib: A Dataset of 627M Tables with Context. 2023.
