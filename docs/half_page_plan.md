# Half-page plan — Project 8: Bootstrap vs textbook formulas

**Problem.** The textbook t interval assumes normal data; the bootstrap assumes only that the sample represents the population. When do they actually give different answers, and which one is more trustworthy?

**Data.** Self-generated: six distributions with known means (Normal, Exponential, Uniform, Student-t df=3, Contaminated normal, Lognormal) at n = 10…200; plus one public real dataset (`insurance.csv`, medical charges, right-skewed) used as a population for a real-data check. No personal data.

**Method.** For each (distribution, n): draw 5,000 samples; build t, percentile-bootstrap (B=2,000) and BCa intervals on the same samples; record coverage, width, one-sided miss rates and paired disagreement. Fixed seed (2026). Streamlit app + report.

**AI vs You.** Take an AI's claim ("bootstrap has better coverage for small skewed samples"), test it by simulation, and log what held up and what did not.

**Verification.** Code validated against scipy and a hand calculation; every reported number traced to `results/*.csv`.
