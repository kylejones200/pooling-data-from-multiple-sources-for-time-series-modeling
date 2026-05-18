# Pooling Data from Multiple Sources for Time Series Modeling

Published: draft
Medium: [https://medium.com/@kyle-t-jones/pooling-data-from-multiple-sources-for-time-series-modeling-22ea5ed0d8f6](https://medium.com/@kyle-t-jones/pooling-data-from-multiple-sources-for-time-series-modeling-22ea5ed0d8f6)

## Business context

When working with multiple independent time series, such as sensor readings from many devices, failure logs from various machines, or regional economic indicators, it is often inefficient to model each series separately. Instead, pooling data --- combining individual time series into a single representative dataset --- allows for:

- Better generalization by capturing shared patterns. - More robust models, particularly when some series are noisy or have missing data. - Scalability, avoiding the complexity of maintaining many separate models.

In this example, we demonstrate how to pool 100 random walk time series into a single model using ARIMA.

## About

Place the code for this article in this repository.
The original article export is saved as `article.md`.

## Files

Add your `.ipynb`, `.py`, `.yaml`, `.js`, `.ts`, or other project files here.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).