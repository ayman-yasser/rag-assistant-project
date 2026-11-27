# Source Document Corpus — NASA Space Exploration & Systems Engineering

All documents in this corpus are official public-domain NASA publications (PDFs) downloaded from `nasa.gov` and the NASA Technical Reports Server (`ntrs.nasa.gov`).

Because the raw PDFs total ~85 MB (exceeding the 50 MB GitHub recommendation), `data/raw/*.pdf` is excluded via `.gitignore`. You can re-download the exact corpus with the commands below from the project root:

```bash
mkdir -p data/raw

# 1. NASA's Lunar Exploration Program Overview (The Artemis Plan, Sept 2020) — 74 pages
curl -fsSL -o data/raw/artemis_plan.pdf \
  "https://www.nasa.gov/sites/default/files/atoms/files/artemis_plan-20200921.pdf"

# 2. International Space Station Reference Guide (Utilization Edition, 2015) — 116 pages
curl -fsSL -o data/raw/iss_reference_guide_2015.pdf \
  "https://www.nasa.gov/sites/default/files/atoms/files/np-2015-05-022-jsc-iss-guide-2015-update-111015-508c.pdf"

# 3. NASA Systems Engineering Handbook (NASA/SP-2016-6105 Rev 2) — 297 pages
curl -fsSL -o data/raw/nasa_systems_engineering_handbook.pdf \
  "https://www.nasa.gov/sites/default/files/atoms/files/nasa_systems_engineering_handbook_0.pdf"

# 4. Why Moon and Mars? NASA's Moon to Mars Architecture (IAC 2025, NTRS 20250009282) — 10 pages
curl -fsSL -o data/raw/moon_to_mars_architecture_2025.pdf \
  "https://ntrs.nasa.gov/api/citations/20250009282/downloads/2025%20IAC%20-%20Why%20Moon%20and%20Mars%20-%200916%20Edits.pdf"

# 5. Exploring the Jezero Crater Floor: Mars 2020 Perseverance Rover (NTRS 20220000501) — 2 pages
curl -fsSL -o data/raw/mars_2020_jezero_crater_overview.pdf \
  "https://ntrs.nasa.gov/api/citations/20220000501/downloads/Sun_Hand_Crater_Floor_Campaign_LPSC_final.pdf"

# 6. Status of the James Webb Space Telescope (JWST) Observatory (NTRS 20180004910) — 36 pages
curl -fsSL -o data/raw/jwst_observatory_status.pdf \
  "https://ntrs.nasa.gov/api/citations/20180004910/downloads/20180004910.pdf"
```
