# The Ringgit Street Journal

A student research project. It is not a newspaper and is not affiliated with any.

The page shows recent news headlines about the Malaysian ringgit and seven topics that move it.
A model labels each headline as good, bad or unclear for the ringgit. The model makes mistakes.
The page describes the news; it does not forecast the exchange rate.

- `.github/workflows/refresh.yml` runs once a day: collect headlines, label the new ones, rebuild the page.
- `scripts/monitor.py` does the work. `history/` holds 2020–25 and does not change.
- Headlines and links: [GDELT Project](https://www.gdeltproject.org/). They belong to their publishers.
- Exchange rate: [Bank Negara Malaysia](https://www.bnm.gov.my/kl-usd-reference-rate).

This folder is written by `monitor.py export` in the study repository. Change the code there.
