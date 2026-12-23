# Zippto Night Owl: Executive Report & Technical Appendix

---

## Page 1 — M6: CFO Memo (1-Page Decision Brief)

**TO:** Chief Financial Officer, Zippto  
**FROM:** Data Analytics (Build)  
**DATE:** December 2026  
**SUBJECT:** Zippto Night Owl (00:00–04:00 IST) — Financial Verdict & Restructuring Plan

### Decision
**Restructure Night Owl immediately: (1) Exit midnight–4 AM operations in Hyderabad and Gurugram, (2) End the blanket free-delivery waiver, and (3) Narrow Bengaluru and Mumbai night service to 00:00–02:00 IST with a minimum order value (MOV) threshold for free delivery.**

The CFO is right: Night Owl burns cash (`-₹631,513` in 8 weeks, `-₹21.52/order`), and Growth's free-delivery subsidy failed to build lasting customer habits.

### Three Pieces of Evidence
1. **Fixed Dark-Store Costs Crush Margins Outside Peak Early-Night Bengaluru/Mumbai:**  
   Each night order generates `₹113.71` net revenue (`22% × (₹475.08 − ₹10.82) + ₹11.58` fee) and `₹48.71` variable margin after `₹58` rider cost and `₹7` packaging. That cannot cover `₹70.23/order` in allocated dark-store overhead (`16 night stores × 56 nights × ₹2,300 = ₹2,060,800`). **Hyderabad (`-₹52.14/order`, `-₹263.9k`)** and **Gurugram (`-₹50.65/order`, `-₹265.4k`)** drive **84% of total night losses**. Across all cities, `00:00–01:00 IST` is margin-positive (`+₹6.90/order`), whereas `02:00–03:00` (`-₹48.22/order`) and `03:00–04:00` (`-₹124.64/order`) bleed severely. Only **1 of 16 night stores (`SBEN01`, `+₹0.25/order`)** breaks even.
2. **Free Delivery Destroyed Margin and Exhibited 100% Novelty Decay:**  
   Across 42,000 cleanly randomized users (SRM `p = 0.339`, pre-launch balance `p > 0.53`), waiving the `₹25` delivery fee increased night orders/user by `+14.86%` (`0.7467` vs. `0.6501`, `p < 0.0001`), **but** did not improve customer conversion (`21.53%` vs. `21.18%`, `p = 0.377`) or AOV (`₹475.54` vs. `₹474.54`, `p = 0.707`), and cut variable margin/user by **`-30.96%`** (`₹27.82` vs. `₹40.30`). Weekly lift collapsed monotonically from **`+36.57%` in Week 9 to `-0.03%` in Week 16**.
3. **No Daytime Habit Halo:**  
   A causal Difference-in-Differences test on daytime orders (Weeks 9–16 vs. Weeks 1–8) shows no statistically significant spillover (`+0.0392` day orders/user, `p = 0.1252`).

### Risks & Mitigations
- **Churn of Loyal Night Users (`85.72%` night repeat rate):** Keep `00:00–02:00 IST` live in Bengaluru (`-₹1.77/order`, near break-even) and Mumbai (`-₹9.41/order`), restoring the `₹25` delivery fee (or gating free delivery at `MOV ≥ ₹599`).
- **Rider Supply Drop-Off:** Reallocate `02:00–04:00` riders into `22:00–01:00` peak late-evening shifts (`+₹90.02/order` margin in `22:00–24:00`).
- **Refund Leakage (`2.72%` night vs. `1.81%` day):** Audit night picking/expiry QA; if `22%` of refunded margin is deducted, night CM worsens further to `-₹24.36/order`.

---

## M1 — Data Quality & Cleaning Audit

Raw `orders.csv` contains **340,249 rows** over 16 weeks (`2026-08-03` to `2026-11-23 IST`).

| Issue | Rows Affected | Fix Applied | Why It Matters |
| :--- | :---: | :--- | :--- |
| **Mixed UTC & IST Timestamps** | `102,224` raw (`94,603` clean delivered) | Detected `Z` suffix (`legacy_pos`) and converted UTC → `Asia/Kolkata` (`+05:30`) before windowing. | Without conversion, **`8,769` real night orders (`18:30–22:29 UTC`)** looked like daytime, **`6,715` day orders** looked like night, and **`171` post-launch orders** shifted pre-launch. |
| **City Spelling Variants** | `102,359` raw rows | Stripped whitespace, lowercased, mapped `Bangalore/BLR`, `Bombay`, `Gurgaon`, `Hyd` → 4 canonical cities (`assert` 0 unmapped). | Prevents fragmented city group-bys and missed store joins. |
| **Duplicate `order_id`s** | `3,702` rows removed | Sorted by `(order_id, source_system)` keeping `app` first (`1,845` `app+app`, `1,547` `app+legacy_pos`, `310` `legacy_pos+legacy_pos`). | Zero conflicting field values across pairs; prevents inflated order & GMV counts. |
| **Test Orders (`is_test=True`)** | `900` rows removed post-dedup (`917` raw) | Excluded `is_test == True` after deduplicating (`17` test pairs were duplicates). | Excludes synthetic QA orders with non-experiment customers. |
| **Refunds as Negative Rows** | `10,005` clean refund rows | Separated `status == 'REFUNDED'` (`-R` suffix), stripped `-R`, aggregated `refund_amt` onto parent `DELIVERED` rows. | Avoids double-counting refunds as orders while computing true `Net GMV` and `Refund Rate`. |
| **Cancelled Orders** | `8,661` clean rows | Excluded from delivered-order KPIs per brief definitions. | Final clean base: **`316,981` delivered orders** (`143,255` pre-launch + `173,726` since-launch). |

---

## M2 — Unit Economics Build-Up (Since Launch, Weeks 9–16)

Formula (`cost_sheet.json` + `cost_rider_by_hour.csv`):  
`Net Revenue = 0.22 × (GMV − Discount) + Delivery Fee`  
`Contribution Margin = Net Revenue − Rider Cost (₹58 night / ₹42 late / ₹34 day) − Packaging (₹7) − Night Store Cost (₹2,300/store-night)`

### Overall: Night vs. Day
| Window | Orders | AOV (₹) | Discount (₹) | Deliv Fee (₹) | Net Rev (₹) | Rider (₹) | Pack (₹) | Store Cost/Ord (₹) | **CM / Order (₹)** | **Total CM (₹)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Night (00–04)** | 29,343 | 475.08 | 10.82 | 11.58 | 113.71 | 58.00 | 7.00 | 70.23 | **-21.52** | **-631,513** |
| **Day (04–24)** | 144,383 | 575.30 | 11.72 | 15.00 | 138.99 | 34.81 | 7.00 | 0.00 | **+97.17** | **+14,030,314** |

*(Refund Sensitivity: Deducting 22% of refunded GMV lowers Night CM/order from `-₹21.52` to `-₹24.36`; full refund absorption gives `-₹34.44`.)*

### Night Economics by City & Hour Band
| City (Night) | Orders | AOV (₹) | Net Rev/Ord (₹) | Var Margin/Ord (₹) | Store Cost/Ord (₹) | **CM / Order (₹)** | **Total CM (₹)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bengaluru** | 10,070 | 477.32 | 114.39 | 49.39 | 51.16 | **-1.77** | -17,816 |
| **Mumbai** | 8,973 | 472.94 | 113.01 | 48.01 | 57.42 | **-9.41** | -84,422 |
| **Gurugram** | 5,239 | 471.39 | 112.68 | 47.68 | 98.34 | **-50.65** | -265,380 |
| **Hyderabad** | 5,061 | 478.21 | 114.65 | 49.65 | 101.80 | **-52.14** | -263,896 |

| Hour Band (IST) | Orders | AOV (₹) | Net Rev/Ord (₹) | Rider (₹) | Store Cost/Ord (₹) | **CM / Order (₹)** | **Total CM (₹)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `00:00–01:00` | 12,281 | 475.64 | 113.85 | 58.00 | 41.95 | **+6.90** | +84,758 |
| `01:00–02:00` | 8,796 | 473.46 | 113.20 | 58.00 | 58.57 | **-10.38** | -91,267 |
| `02:00–03:00` | 5,303 | 475.11 | 113.93 | 58.00 | 97.15 | **-48.22** | -255,710 |
| `03:00–04:00` | 2,963 | 477.45 | 114.24 | 58.00 | 173.88 | **-124.64** | -369,294 |
| `06:00–22:00` | 129,727 | 575.28 | 138.98 | 34.00 | 0.00 | **+97.98** | +12,710,941 |
| `22:00–24:00` | 14,656 | 575.48 | 139.02 | 42.00 | 0.00 | **+90.02** | +1,319,373 |

---

## M3 — The 12 Business Questions (Answer Table)

*(Full DuckDB SQL queries are in [queries_12_questions.sql](queries_12_questions.sql) and inside [zippto_night_owl_analysis.ipynb](zippto_night_owl_analysis.ipynb).)*

| # | Question | Verified Answer |
| :-: | :--- | :--- |
| **Q1** | Delivered orders after cleaning (all 16 weeks) | **316,981** |
| **Q2** | Net GMV (`GMV − refunds`) by city since launch, ranked | **1. Bengaluru:** ₹32,123,771.74 · **2. Mumbai:** ₹29,164,027.49 · **3. Gurugram:** ₹17,017,372.66 · **4. Hyderabad:** ₹16,815,852.52 |
| **Q3** | Share of orders since launch that are night orders (%) | **16.89%** (`29,343 / 173,726`) |
| **Q4** | Average order value (GMV) of night and day orders since launch | **Night:** ₹475.08 · **Day:** ₹575.30 |
| **Q5** | On-time % (`delivered_minutes <= promised_minutes`) since launch | **Night:** 80.31% · **Day:** 66.58% |
| **Q6** | Contribution margin per order since launch (incl. 0-order store-nights) | **Night:** -₹21.52 · **Day:** +₹97.17 |
| **Q7** | City with most negative contribution margin per night order | **Hyderabad** (`-₹52.14 / order`; Gurugram is `-₹50.65`) |
| **Q8** | Night repeat rate (% of night customers since launch with ≥ 2 orders) | **85.72%** |
| **Q9** | Refund rate (refunded GMV as % of GMV) since launch | **Night:** 2.72% · **Day:** 1.81% |
| **Q10** | Duplicate order rows removed | **3,702** |
| **Q11** | Raw rows with timestamps in UTC | **102,224** |
| **Q12** | Experiment: night orders per assigned user & % lift | **Free Delivery:** `0.7467` · **Control:** `0.6501` · **Lift:** **+14.86%** |

---

## M4 — Experiment Readout & Novelty Analysis

- **Randomisation & Integrity:** `free_delivery` (`21,098`) vs. `control` (`20,902`), SRM `χ² = 0.915, p = 0.3389`; city split balanced `49.5%–50.5%` across all 4 cities; pre-launch A/A balance `p = 0.8257` (orders) and `p = 0.5337` (GMV); **100% fee compliance** (`₹0` vs `₹25` on every night order); no SLA congestion bias (`80.36%` vs `80.26%` on-time).

| Metric | Control | Free Delivery | Lift (%) | 95% CI (Diff) | p-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Night Conversion Rate | 21.18% | 21.53% | +1.67% | `[-0.43pp, +1.14pp]` | 0.3773 |
| Night Orders / Assigned User | 0.6501 | 0.7467 | **+14.86%** | `[+0.067, +0.126]` | < 0.0001 (MW `0.016`) |
| Night Var Margin / Assigned User | ₹40.30 | ₹27.82 | **-30.96%** | `[-₹14.16, -₹10.80]` | < 0.0001 |
| Night AOV (Order-Level) | ₹474.54 | ₹475.54 | +0.21% | `[-₹4.19, +₹6.18]` | 0.7072 |
| Night Var Margin / Order | ₹61.99 | ₹37.26 | **-39.89%** | `[-₹25.86, -₹23.59]` | < 0.0001 |

- **Novelty Effect (Weeks 9 → 16):** Weekly night orders/user lift fell from **+36.57%** (Wk 9) → **+27.19%** (Wk 10) → **+12.05%** (Wk 11) → **+14.42%** (Wk 12) → **+10.19%** (Wk 13) → **+12.51%** (Wk 14) → **+7.47%** (Wk 15) → **-0.03%** (Wk 16).

---

## M7 — AI Judgment

- **Where AI Helped:** Generated DuckDB SQL boilerplate, Plotly chart code, Streamlit layout scaffolding, and statistical test pipelines (Welch t-test, Chi-Square, Mann-Whitney U, DiD) in minutes instead of hours.
- **How We Verified AI Outputs:**
  1. Reconciled all `340,249` raw rows down to exact clean mutually exclusive buckets (`316,981 + 10,005 + 8,661 + 3,702 + 900 = 340,249`).
  2. Manually verified store `SBEN01` (`2,588` orders, `₹129,436.62` var margin − `₹128,800` store cost = `+₹636.62` → `+₹0.25/order`) against aggregated code outputs.
  3. Cross-checked zero-inflated t-tests with non-parametric Mann-Whitney U (`p = 0.016`).
- **One Place AI Was Wrong:** Initial AI-generated store drill-down code only displayed `var_margin_po` (`~₹49/order`) without deducting allocated dark-store overhead (`₹2,300/night`), and earlier store-cost logic grouped `orders` by `(store_id, date_ist)`—which undercounts empty store-nights. Replacing this with an explicit `16 stores × 56 dates` cross-join spine revealed that **15 of 16 night stores are margin-negative**.

---

## Bonus Analyses

1. **Causal Daytime Halo (DiD):** `Post − Pre` daytime orders/user was `+0.0464` (`free_delivery`) vs. `+0.0072` (`control`), Net DiD = `+0.0392`, `p = 0.1252` (not statistically significant).
2. **4-Week Night Demand Forecast (Weeks 17–20):** City-level OLS projects total weekly night orders falling from `3,436` (Wk 17) to `3,281` (Wk 20: Bengaluru `1,073`, Mumbai `1,045`, Gurugram `618`, Hyderabad `544`). Splitting by experiment group shows `free_delivery` decaying (`2,287 → 1,777` in Wks 9–16) while `control` is slightly rising (`1,659 → 1,761`).
3. **Ask the Data AI Chat:** Live DuckDB + Gemini NL-to-SQL assistant in Tab 6 of [https://zippto-analysis.streamlit.app/](https://zippto-analysis.streamlit.app/) with read-only SQL enforcement and model fallback.
