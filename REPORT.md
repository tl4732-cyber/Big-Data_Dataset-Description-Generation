# Filling In Missing Data: Using AutoDDG to Write Better Descriptions for Open Data

Michael Batavia, Lucy Lu, Ethan Nie

Code: https://github.com/tl4732-cyber/Big-Data_Dataset-Description-Generation

## Abstract

A dataset nobody can find is a dataset nobody uses. Many open datasets have no description, or only a line or two, so people can't tell what is inside and search engines have nothing to match against. We used AutoDDG to write two descriptions for each dataset: one for people and one for search engines. We based every description on a Spark summary of the actual table, so the model had real numbers to work from instead of guesses. We tested this on two days of NYC 311 service requests and on a national CDC health table. An LLM judge gave our descriptions 5/5 on completeness, against 2/5 and 3/5 for the official text. In a small search test, our 311 description lifted MRR from 0.74 to 0.83. For one query, the dataset jumped from 5th place to 1st.

## 1. Introduction

Open data portals are full of datasets that are hard to find. In the Auctus search index, 3,121 of 23,520 datasets (13.2%) have no description at all. Another 2,346 (about 10%) have ten words or fewer.

Even famous datasets have this problem. NYC 311 is one of the most used tables on NYC Open Data. Its description does not open by saying what the data is. It opens with a note and a link about recent changes to the dataset. A search engine reading that text learns very little about parking, noise or heat complaints, even though those make up most of the rows.

We asked one question: **if we hand AutoDDG a Spark summary of a table, can it write a description that is more complete, still accurate, and easier to find than what the portal shows today?**

Our contributions:

- A small, repeatable pipeline that downloads the data, cleans and joins it in Spark, and summarizes it for AutoDDG.
- Two kinds of descriptions for two datasets with very different schemas.
- A side-by-side test against the official text, using both an LLM judge and a BM25 search benchmark.

## 2. Problem and Metrics

We write two descriptions for each dataset.

- **User-focused description (UFD).** About 170 words in two paragraphs, written for a person deciding whether a dataset is useful. It covers size, time range, key columns, how the tables were joined, and what the data is good for.
- **Search-focused description (SFD).** The UFD plus sections built for search: themes, use cases, synonyms and keywords. This is where `BPHIGH` gets linked to "high blood pressure" and "hypertension", and `ZCTA5` gets linked to "ZIP code". A person would search for those words. The column names alone would never match them.

We judge the results in two ways.

1. **LLM judge.** A Gemini model scores each text from 1 to 5 on *faithfulness* (does it make anything up?), *completeness* (does it cover the schema, keys, ranges and coverage?) and *searchability*. The judge uses the Spark summary as the answer key.
2. **BM25 search.** BM25 is the classic keyword ranking method behind many search engines. We report *MRR*, which measures how close to the top the right dataset appears (1.0 means always first), and *Recall@1*, the share of queries where the right dataset is ranked first.

## 3. Method

**Data.** We used 311 requests from 1–2 June 2025 (capped at 20,000 rows), the NYC ZIP Code Tabulation Area (ZCTA) table, and the CDC PLACES ZCTA health table from Auctus. PLACES is a harder test: 84 columns of coded health measures across 32,520 areas. We kept the 311 sample small on purpose, so anyone can rerun the whole project on a laptop in minutes.

**Pipeline.**

1. **Download** the tables through the Socrata API.
2. **Clean** in Spark. We keep the first five digits of each ZIP code and parse the timestamps. 176 of 19,522 rows had unusable ZIP codes and were dropped.
3. **Join** each request to its ZCTA with a broadcast join. The ZCTA table is tiny, so Spark sends a copy to every worker instead of moving the large 311 table around. 99.94% of rows matched (19,335 of 19,347). Most misses are ZIP codes that have no matching ZCTA, such as single-building ZIPs in Midtown. Postal ZIP codes and Census ZCTAs are close, but they are not the same thing.
4. **Summarize** the table as compact JSON: row count, keys, value ranges, top categories and the join result.
5. **Generate.** AutoDDG receives only that summary and the column headers. It never sees raw rows. It writes the UFD first, then expands it into the SFD.
6. **Evaluate** with the LLM judge and the search test.

The search test uses a catalog of six real datasets: 311, motor vehicle collisions, restaurant inspections, NYPD complaints, NYC ZCTAs and CDC PLACES. We wrote seven queries before generating any descriptions, so we could not tune the text to the test. Between the two runs we change exactly one thing: the 311 description.

## 4. Results

### 4.1 What the 311 sample shows

Brooklyn filed the most requests (29.6%), followed by Queens (26.6%), Manhattan (21.3%), the Bronx (18.6%) and Staten Island (3.9%). The NYPD handled more than half of them (54.4%). The gap in response time is striking:

| Complaint type | Requests | Median hours to close |
| --- | --- | --- |
| Illegal Parking | 3,329 | 1.20 |
| Noise - Residential | 2,427 | 0.71 |
| Noise - Street/Sidewalk | 1,682 | 0.58 |
| Blocked Driveway | 862 | 1.17 |
| Unsanitary Condition | 650 | 208.80 |
| Noise - Commercial | 571 | 0.51 |
| Street Condition | 417 | 26.21 |
| Noise - Vehicle | 409 | 0.73 |
| Dirty Condition | 402 | 21.34 |
| Heat/Hot Water | 360 | 32.68 |

Noise and parking complaints close in about an hour. An unsanitary housing condition takes almost nine days. A good description should say this kind of thing up front, because it tells an analyst what the data can answer.

### 4.2 The LLM judge

| Dataset | Description | Faithfulness | Completeness | Searchability |
| --- | --- | --- | --- | --- |
| NYC 311 | Official portal | 4 | 2 | 4 |
| NYC 311 | AutoDDG | 5 | 5 | 5 |
| CDC PLACES | Official portal | 5 | 3 | 4 |
| CDC PLACES | AutoDDG | 5 | 5 | 5 |

The biggest gain is completeness. The official texts explain where the data comes from, but they leave out the columns, keys, value ranges and coverage. Faithfulness shows a subtler point. The 311 portal text describes the whole archive from 2020 to today, while the table we analyzed covers two days. The judge took off a point for that mismatch. Our description named the exact window. A description is only accurate for the table it sits next to.

### 4.3 Search

| Index | MRR | Recall@1 |
| --- | --- | --- |
| Official portal text | 0.743 | 4 / 7 |
| 311 text replaced by AutoDDG SFD | **0.833** | **5 / 7** |

That is a 12.2% gain in MRR. The clearest case is the query "illegal parking noise heat complaints by brooklyn zip code". This is exactly what 311 contains. Yet with the official text, 311 came 5th out of six, behind a CDC health table. With our SFD it came 1st.

## 5. Limits

- **Small benchmark.** Six datasets and seven queries make this a pilot. One query changing rank moves MRR by several points.
- **Small sample.** Two days of 311 data run in seconds. The full multi-year archive needs partitioned Spark jobs and a summary that stays small enough to fit in a prompt.
- **One judge.** Only Gemini scored the texts, and LLM judges tend to reward longer, more detailed answers. A second, independent judge would make the scores more trustworthy.
- **The hardest case is still open.** Every dataset we tested already had some description. Datasets with no description at all, which motivated this project, are the next thing to test.

## 6. Conclusion

When AutoDDG works from a real summary of the data, it writes descriptions that are more complete than the official text and still accurate. In our test they also made the right dataset easier to find.

Next we want to run the pipeline on datasets with empty descriptions, add a second judge, and scale to the full 311 archive. We also want to go beyond tables. For research data on sites like Zenodo and Opportunity Insights, paper abstracts and code comments hold context that the columns do not. Table and text embeddings such as TabLib and CLIP could make those mixed packages searchable too.

## References

- AutoDDG: automatic dataset description generation (the SDK used in this project).
- Auctus dataset search engine.
- NYC Open Data: [311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/d/erm2-nwe9) and [ZIP Code Tabulation Areas](https://data.cityofnewyork.us/d/35j5-n34v).
- CDC PLACES: ZCTA Data (GIS Friendly Format), 2024 release.
- S. Robertson and H. Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. 2009.
- A. Radford et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP). 2021.
- G. Eggert et al. TabLib: A Dataset of 627M Tables with Context. 2023.
